"""Build an app-local Larch engine with the Detect feature map used by ReID.

Use a separate builder environment with Ultralytics 8.4.244, TensorRT 10.16.1.11
(CUDA 13), ONNX 1.23.2 and the same PyTorch CUDA version as the target machine.
Build offline on the deployment GPU. This command never modifies the Neri installation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile


LARCH_SHA256 = "029b81bcbe58f22b8e86a8d47232b925409ad7b8122f4f48617a7b9d3fe2f273"


def build(weights: Path, output: Path) -> None:
    os.environ["YOLO_AUTOINSTALL"] = "false"
    os.environ["YOLO_OFFLINE"] = "true"
    import onnx
    import torch
    import ultralytics
    import tensorrt as trt

    if ultralytics.__version__ != "8.4.244" or trt.__version__ != "10.16.1.11":
        raise RuntimeError("Use Ultralytics 8.4.244 and TensorRT 10.16.1.11.")
    if not torch.cuda.is_available():
        raise RuntimeError("Build on the target CUDA GPU.")
    if hashlib.sha256(weights.read_bytes()).hexdigest() != LARCH_SHA256:
        raise ValueError("This profile is only for md_v1000.0.0-larch.pt.")
    output.mkdir(parents=True, exist_ok=False)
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
    cli.add_argument("weights", type=Path)
    cli.add_argument("output", type=Path, help="New directory for the engine and its compatibility profile")
    args = cli.parse_args()
    build(args.weights.resolve(), args.output.resolve())
