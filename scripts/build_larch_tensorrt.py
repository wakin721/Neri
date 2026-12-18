"""Build an app-local Larch engine with the Detect feature map used by ReID.

Use a separate builder environment with Ultralytics 8.4.244, TensorRT 10.16.1.11
(CUDA 13), ONNX 1.23.2 and the same PyTorch CUDA version as the target machine.
Build offline on the deployment GPU. This command never modifies the Neri installation.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import tempfile


ULTRALYTICS_VERSION = "8.4.244"
TENSORRT_VERSION = "10.16.1.11"
ONNX_VERSION = "1.23.2"
CUDA_MAJOR = "13"
LARCH_SHA256 = "029b81bcbe58f22b8e86a8d47232b925409ad7b8122f4f48617a7b9d3fe2f273"


def _set_offline_environment() -> None:
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"


def preflight(weights: Path) -> dict:
    """Check local build inputs without downloading or modifying packages."""
    _set_offline_environment()
    issues: list[str] = []
    versions: dict[str, str | None] = {}
    weights = Path(weights)
    if not weights.is_file():
        issues.append(f"Larch weights not found: {weights}")
    elif hashlib.sha256(weights.read_bytes()).hexdigest() != LARCH_SHA256:
        issues.append("This profile is only for md_v1000.0.0-larch.pt (SHA-256 mismatch).")

    torch = None
    requirements = (
        ("onnx", ONNX_VERSION),
        ("torch", None),
        ("ultralytics", ULTRALYTICS_VERSION),
        ("tensorrt", TENSORRT_VERSION),
    )
    for module_name, expected_version in requirements:
        try:
            module = importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - preflight reports import failures
            versions[module_name] = None
            issues.append(f"{module_name} is unavailable: {type(exc).__name__}: {exc}")
            continue
        version = str(getattr(module, "__version__", "") or "")
        versions[module_name] = version or None
        if expected_version is not None and version != expected_version:
            issues.append(
                f"{module_name}=={expected_version} is required; found {version or 'unknown'}."
            )
        if module_name == "torch":
            torch = module

    if torch is not None:
        cuda_version = str(getattr(getattr(torch, "version", None), "cuda", "") or "")
        if not cuda_version.startswith(f"{CUDA_MAJOR}."):
            issues.append(
                f"PyTorch CUDA {CUDA_MAJOR}.x is required; found {cuda_version or 'CPU-only'}."
            )
        if not bool(torch.cuda.is_available()):
            issues.append("Build requires a compatible CUDA GPU on the target machine.")
    return {
        "ok": not issues,
        "issues": issues,
        "versions": versions,
    }


def build(weights: Path, output: Path) -> None:
    weights = Path(weights)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Output directory already exists: {output}")
    report = preflight(weights)
    if not report["ok"]:
        raise RuntimeError("Larch TensorRT preflight failed: " + "; ".join(report["issues"]))
    output.mkdir(parents=True, exist_ok=False)
    import onnx
    import torch
    import ultralytics
    import tensorrt as trt

    with tempfile.TemporaryDirectory(dir=output) as tmp:
        local = Path(tmp) / "larch.pt"
        shutil.copyfile(weights, local)
        detector = ultralytics.YOLO(str(local))
        onnx_path = detector.export(
            format="onnx", device="cpu", imgsz=640, dynamic=True, embed=1,
            opset=17, batch=1, simplify=False, nms=False, verbose=False,
        )
        onnx.checker.check_model(str(onnx_path))
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)
        network = builder.create_network(0)
        parser = trt.OnnxParser(network, logger)
        if not parser.parse_from_file(str(onnx_path)):
            raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
        if (network.num_inputs != 1 or network.num_outputs != 2
                or network.get_input(0).name != "images"
                or [network.get_output(i).name for i in range(2)] != ["output0", "output1"]):
            raise RuntimeError("Expected Larch detections followed by the finest Detect feature map.")
        config = builder.create_builder_config()
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 2 * 1024**3)
        config.set_flag(trt.BuilderFlag.FP16)
        config.clear_flag(trt.BuilderFlag.TF32)
        config.profiling_verbosity = trt.ProfilingVerbosity.DETAILED
        config.builder_optimization_level = 3
        network.get_input(0).dtype = trt.float16
        for i in range(2):
            network.get_output(i).dtype = trt.float16
        profile = builder.create_optimization_profile()
        profile.set_shape("images", (1, 3, 32, 32), (8, 3, 384, 640), (8, 3, 640, 640))
        if config.add_optimization_profile(profile) < 0:
            raise RuntimeError("Invalid TensorRT shape profile.")
        plan = builder.build_serialized_network(network, config)
        if not plan:
            raise RuntimeError("TensorRT engine build failed.")
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(plan)
        if engine is None or any(engine.get_tensor_dtype(name) != trt.float16
                                 for name in ("images", "output0", "output1")):
            raise RuntimeError("The engine failed FP16 input/output verification.")

        # Ultralytics expects a little-endian header length followed by JSON.
        header = json.dumps(dict(
            task="detect", names=detector.names, stride=32, channels=3, batch=8, imgsz=[640, 640],
            end2end=False, version=ultralytics.__version__, head="Detect",
            args=dict(embed=1, quantize=16, dynamic=True, nms=False, batch=8),
        )).encode()
        path = output / "larch-fp16.engine"
        with path.open("xb") as handle:
            handle.write(len(header).to_bytes(4, "little", signed=True))
            handle.write(header)
            handle.write(plan)
        info = dict(
            engine=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            weights=LARCH_SHA256, gpu=torch.cuda.get_device_name(0),
            cc=list(torch.cuda.get_device_capability(0)), trt=trt.__version__,
            cuda=torch.version.cuda, ultralytics=ultralytics.__version__, imgsz=640,
            max_batch=8, enabled=True,
        )
        (output / "engine-info.json").write_text(json.dumps(info, indent=2), encoding="utf8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--check",
        action="store_true",
        help="Check local build dependencies and weights without building",
    )
    cli.add_argument("weights", type=Path)
    cli.add_argument(
        "output",
        type=Path,
        nargs="?",
        help="New directory for the engine and its compatibility profile",
    )
    args = cli.parse_args()
    if args.check:
        report = preflight(args.weights.resolve())
        print(json.dumps(report, ensure_ascii=False))
        raise SystemExit(0 if report["ok"] else 2)
    if args.output is None:
        cli.error("output is required unless --check is used")
    build(args.weights.resolve(), args.output.resolve())
