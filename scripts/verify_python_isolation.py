"""Verify bundled Python isolation and CUDA-free acceleration bootstrap."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

REQUIRED_ACCELERATION_FILES = (
    "scripts/build_larch_tensorrt.py",
    "scripts/build_dinov3_tensorrt.py",
    "system/dinov3/tensorrt_encoder.py",
    "system/backend/tensorrt_setup.py",
)
FORBIDDEN_ACCELERATION_BUNDLES = ("toolkit/video_trt", "toolkit/dinov3_trt")


def verify_lite_dependencies(application_root):
    root = Path(application_root).resolve(strict=True)
    toolkit = root / "toolkit"
    library = toolkit / "Lib"
    if (library / "ensurepip").exists():
        raise RuntimeError("Unexpected pip bootstrap files in the Lite toolkit: Lib/ensurepip")
    cache = next((path for path in library.rglob("__pycache__") if path.is_dir()), None)
    if cache is not None:
        raise RuntimeError(f"Unexpected bytecode cache in the Lite toolkit: {cache.relative_to(toolkit)}")
    for required in ("python.exe", "python313.dll", "DLLs/_asyncio.pyd", "Lib/os.py"):
        if not (toolkit / required).is_file():
            raise RuntimeError(f"Incomplete Python runtime: missing toolkit/{required}")
    for path in toolkit.iterdir():
        if path.suffix.lower() in {".pyd", "._pth"} or path.name.lower() in {"python313.zip", "pyvenv.cfg"}:
            raise RuntimeError(f"Unexpected embedded Python file in the Lite toolkit: {path.name}")
    probe = '''import importlib.util
from pathlib import Path
import sys

root = Path(sys.argv[1])
assert Path(sys.base_prefix).resolve() == (root / "toolkit").resolve()
expected = (root / "toolkit/DLLs/_asyncio.pyd").resolve()
assert Path(importlib.util.find_spec("_asyncio").origin).resolve() == expected
# Importing the application alone does not exercise Windows' event loop.
import asyncio
asyncio.run(asyncio.sleep(0))
for name in ("torch", "torchvision", "torchaudio", "ultralytics", "tensorrt", "pytest", "httpx"):
    if importlib.util.find_spec(name) is not None:
        raise RuntimeError(f"Unexpected package in the Lite toolkit: {name}")

sys.path.insert(0, str(root))
from ai_edge_litert.interpreter import Interpreter
import av, cv2, lap, lightgbm, openpyxl, pandas, PIL, pip, pypinyin
import numpy as np
from scipy.sparse.linalg import svds
from sklearn.cluster import HDBSCAN
from fastapi import FastAPI
from uvicorn.importer import import_from_string

# Exercise both native paths: an old flat _propack binary may shadow
# the bundled SciPy package after an in-place upgrade.
values = svds(np.diag([1., 2., 4., 8.]), k=1, solver="propack",
              return_singular_vectors=False, rng=1)
assert np.allclose(values, [8.]), values
points = np.r_[0:6, 100:106].reshape(-1, 1)
labels = HDBSCAN(min_cluster_size=3, copy=True).fit_predict(points)
assert len(set(labels) - {-1}) == 2, labels
assert isinstance(import_from_string("system.backend.main:app"), FastAPI)
'''
    result = subprocess.run(
        [str(toolkit / "python.exe"), "-I", "-B", "-c", probe, str(root)],
        cwd=root,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError(
            f"Lite runtime probe failed ({result.returncode}):\n{result.stdout}\n{result.stderr}"
        )


def _runtime_helpers(root):
    # Only the probe subprocess should inherit the packaged import root.
    # Leaving it on the host path shadows the real app in spawned workers.
    sys.path.insert(0, str(root))
    try:
        from system import python_runtime
        return python_runtime
    finally:
        sys.path.pop(0)


def verify(application_root, *, python_executable=None, isolation_args=None):
    root = Path(application_root).resolve(strict=True)
    runtime = _runtime_helpers(root)
    PYTHON_ISOLATION_ARGS = runtime.PYTHON_ISOLATION_ARGS
    python_module_command = runtime.python_module_command

    executable = Path(python_executable) if python_executable else root / "toolkit/python.exe"
    arguments = PYTHON_ISOLATION_ARGS if isolation_args is None else isolation_args
    with tempfile.TemporaryDirectory(prefix="neri-python-isolation-") as temporary:
        directory = Path(temporary)
        user_base = directory / "user-base"
        version = f"{sys.version_info.major}.{sys.version_info.minor}"
        user_site = (
            user_base / f"Python{version.replace('.', '')}" / "site-packages"
            if os.name == "nt"
            else user_base / "lib" / f"python{version}" / "site-packages"
        )
        python_path = directory / "python-path"
        for polluted in (user_site, python_path):
            polluted.mkdir(parents=True)
            for module in ("typing_extensions", "uvicorn", "sitecustomize"):
                (polluted / f"{module}.py").write_text(
                    "raise RuntimeError('NERI_HOST_PYTHON_POLLUTION')\n", encoding="utf-8"
                )
        probe = directory / "neri_runtime_probe.py"
        probe.write_text('''import importlib
import json
import os
from pathlib import Path
import site
import sys

assert sys.flags.no_user_site, "user site is enabled"
assert sys.flags.ignore_environment, "Python environment is enabled"
assert not site.ENABLE_USER_SITE
assert os.environ["NERI_PARENT_PID"] == "4242"
prefix = Path(sys.prefix).resolve()
origins = {}
for name in ("typing_extensions", "anyio", "fastapi", "uvicorn"):
    module = importlib.import_module(name)
    origin = Path(module.__file__).resolve()
    assert origin.is_relative_to(prefix), (name, str(origin), str(prefix))
    origins[name] = str(origin)
from anyio._core import _typedattr
print(json.dumps({"passed": True, "origins": origins}))
# Stop after Uvicorn imports the app, before opening a listening socket.
raise SystemExit(0)
''', encoding="utf-8")
        environment = dict(os.environ)
        environment.pop("PYTHONNOUSERSITE", None)
        environment.update(
            APPDATA=str(directory / "appdata"),
            PYTHONUSERBASE=str(user_base),
            PYTHONPATH=str(python_path),
            PYTHONHOME=str(directory / "nonexistent-python-home"),
            NERI_PARENT_PID="4242",
        )
        result = subprocess.run(
            [str(executable), *arguments, "-B", "-m", "uvicorn",
             "neri_runtime_probe:app", "--app-dir", str(directory)],
            cwd=root,
            env=environment,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=60,
        )
        if result.returncode:
            raise RuntimeError(
                f"Python isolation probe failed ({result.returncode}):\n"
                f"{result.stdout}\n{result.stderr}"
            )
        report = json.loads(result.stdout.strip())
        assert report["passed"]
        for module in ("system.backend.maintenance", "system.backend.dinov3_maintenance"):
            command = python_module_command(executable, root, module, "--help")
            worker = subprocess.run(
                [command[0], "-B", *command[1:]],
                cwd=root, env=environment, capture_output=True, text=True,
                encoding="utf-8", errors="replace", timeout=60,
            )
            if worker.returncode or "--operation" not in worker.stdout:
                raise RuntimeError(f"Maintenance module import failed: {module}\n{worker.stdout}\n{worker.stderr}")
        report["maintenance_modules"] = True
        return report


def verify_acceleration_bootstrap(application_root, *, python_executable=None, isolation_args=None):
    root = Path(application_root).resolve(strict=True)
    missing = [
        relative
        for relative in REQUIRED_ACCELERATION_FILES
        if not (root / relative).is_file()
    ]
    if missing:
        raise FileNotFoundError(
            "Packaged acceleration bootstrap is missing required files: " + ", ".join(missing)
        )
    bundled = [
        relative
        for relative in FORBIDDEN_ACCELERATION_BUNDLES
        if (root / relative).exists()
    ]
    engines = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() == ".engine"
    )
    if bundled or engines:
        raise ValueError(
            "Lite package must not bundle TensorRT engines or runtime bundles: "
            + ", ".join(bundled + engines)
        )

    runtime = _runtime_helpers(root)
    PYTHON_ISOLATION_ARGS = runtime.PYTHON_ISOLATION_ARGS
    python_environment = runtime.python_environment

    executable = Path(python_executable) if python_executable else root / "toolkit/python.exe"
    arguments = PYTHON_ISOLATION_ARGS if isolation_args is None else isolation_args
    probe = '''import importlib
import importlib.util
import json
from pathlib import Path
import sys

root = Path(sys.argv[1]).resolve(strict=True)
sys.path.insert(0, str(root))
for forbidden in ("torch", "tensorrt"):
    if importlib.util.find_spec(forbidden) is not None:
        raise RuntimeError(f"Lite package must not preinstall {forbidden}")
modules = (
    "system.model_sync.catalog",
    "system.backend.dinov3_environment",
    "system.backend.tensorrt_setup",
    "system.dinov3.tensorrt_encoder",
)
for name in modules:
    module = importlib.import_module(name)
    origin = getattr(module, "__file__", None)
    if not origin or not Path(origin).resolve().is_relative_to(root):
        raise RuntimeError(f"Package import resolved outside application root: {name}")
import system
if not Path(system.__file__).resolve().is_relative_to(root):
    raise RuntimeError("Verification imported a different application")
forbidden_roots = {
    "torch", "torchvision", "torchaudio", "tensorrt",
    "cuda", "cupy", "pycuda", "cudnn",
}
gpu_modules = sorted(
    name for name in sys.modules
    if name.split(".", 1)[0] in forbidden_roots
    or name == "numba.cuda" or name.startswith("numba.cuda.")
)
if gpu_modules:
    raise RuntimeError("Basic imports loaded GPU-only modules: " + ", ".join(gpu_modules))
print(json.dumps({
    "passed": True,
    "modules": list(modules),
    "gpu_modules_loaded": gpu_modules,
}))
'''
    result = subprocess.run(
        [str(executable), *arguments, "-B", "-c", probe, str(root)],
        cwd=root,
        env=python_environment(),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if result.returncode:
        raise RuntimeError(
            f"Acceleration bootstrap probe failed ({result.returncode}):\n"
            f"{result.stdout}\n{result.stderr}"
        )
    report = json.loads(result.stdout.strip())
    if report.get("passed") is not True or report.get("gpu_modules_loaded") != []:
        raise RuntimeError(f"Invalid acceleration bootstrap report: {report}")
    report["required_files"] = list(REQUIRED_ACCELERATION_FILES)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--application-root", type=Path, required=True)
    application_root = parser.parse_args().application_root
    verify_lite_dependencies(application_root)
    report = verify(application_root)
    report["lite_dependencies"] = True
    report["acceleration_bootstrap"] = verify_acceleration_bootstrap(application_root)
    print(json.dumps(report, indent=2))
