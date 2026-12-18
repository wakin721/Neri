"""Optional Windows TensorRT toolchain for confirmed GPU maintenance jobs.

The release contains scripts, never engines. Use the application's interpreter,
keep build dependencies out of site-packages and verify all external artifacts.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zipfile

VERSION = "10.16.1.11"
LIBS = (
    f"https://pypi.nvidia.com/tensorrt-cu13-libs/tensorrt_cu13_libs-{VERSION}-py3-none-win_amd64.whl",
    "96262c3e8c64a45abd29aa3482d99480fac6845bd420b6de125699bb1ae365ff",
)
LIB_SIZE = 1911173812
LARCH = (
    "https://github.com/agentmorris/MegaDetector/releases/download/v1000.0/md_v1000.0.0-larch.pt",
    "029b81bcbe58f22b8e86a8d47232b925409ad7b8122f4f48617a7b9d3fe2f273",
)
PYPI = "https://files.pythonhosted.org/packages/"
BINDINGS = (
    PYPI + "f7/e8/f6e4bcd9656bfdae64366606b386b5963035ac5fb01d83ccfccd97432a7a/"
    f"tensorrt_cu13_bindings-{VERSION}-cp313-none-win_amd64.whl",
    "44b44154027e5e9e39d74e14b453704af50ba774b3775704f6d40408c8457526",
)
WRAPPER = (
    PYPI + "7c/9a/dfe6c293faa625457563c293d165f8948532d71b29a490e4f59773edf2aa/"
    f"tensorrt_cu13-{VERSION}.tar.gz",
    "5d34203a92f38851b150c4eddd32b9b55c01fd40fc4d19bff83e8dfef1d8f69e",
)
BUILD_WHEELS = (
    (PYPI + "38/ce/102fd4a0b2a6d111a9c86745e084c4c68c0ee020eaa359a03a8d43e4646f/"
     "onnx-1.23.2-cp312-abi3-win_amd64.whl",
     "9b382ba898a7c142a0801d03cf04ecabced96c1543c7b643a86f0928143802de"),
    (PYPI + "e1/8b/200088c6859d8221454825959df35b5244fa9bdf263fd0249ac5fb75e281/"
     "ml_dtypes-0.5.4-cp313-cp313-win_amd64.whl",
     "f21c9219ef48ca5ee78402d5cc831bd58ea27ce89beda894428bc67a52da5328"),
    (PYPI + "76/5d/683efcd4798e0030c1bab27374fd13a89f7c2515fb1f3123efdfaa5eab57/"
     "protobuf-6.33.6-cp310-abi3-win_amd64.whl",
     "0cd27b587afca21b7cfa59a74dcbd48a50f0a6400cfb59391340ad729d91d326"),
    (PYPI + "18/67/36e9267722cc04a6b9f15c7f3441c2363321a3ea07da7ae0c0707beb2a9c/"
     "typing_extensions-4.15.0-py3-none-any.whl",
     "f0fa19c6845758ab08074a0cfa8b7aecb71c999ca73d62883bc25cc018c4e548"),
)


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _download_libraries(url, target, report):
    """Bound concurrent requests and never accept a partial or shifted range."""
    chunk = 8 * 1024**2
    with target.open("wb") as output:
        output.truncate(LIB_SIZE)

    def fetch(start):
        end = min(start + chunk, LIB_SIZE)
        request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end-1}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(request, timeout=45) as resp:
                    if (resp.status != 206 or resp.headers.get("Content-Range") !=
                            f"bytes {start}-{end-1}/{LIB_SIZE}"):
                        raise ValueError("NVIDIA 下载服务器未返回预期文件范围")
                    data = resp.read(end-start+1)
                    if len(data) != end-start:
                        raise OSError("TensorRT 下载分段不完整")
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        with target.open("r+b") as output:
            output.seek(start)
            output.write(data)
        return len(data)

    done = 0
    pool = ThreadPoolExecutor(max_workers=4)
    try:
        futures = [pool.submit(fetch, offset) for offset in range(0, LIB_SIZE, chunk)]
        for i, future in enumerate(as_completed(futures)):
            done += future.result()
            if i % 8 == 0 or done == LIB_SIZE:
                report(f"正在下载 NVIDIA TensorRT 资源包 {done * 100 // LIB_SIZE}%")
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def fetch_checked(asset, cache, report, *, size=None):
    url, expected = asset
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / url.rsplit("/", 1)[1]
    if dest.is_file() and _digest(dest) == expected:
        return dest
    with tempfile.TemporaryDirectory(dir=cache) as work:
        tmp = Path(work) / dest.name
        if asset == LIBS:
            _download_libraries(url, tmp, report)
        else:
            with urllib.request.urlopen(url, timeout=60) as resp, tmp.open("wb") as output:
                while data := resp.read(1024**2):
                    if output.tell() + len(data) > (size or 64 * 1024**2):
                        raise ValueError("下载文件超出预期大小")
                    output.write(data)
        if (size is not None and tmp.stat().st_size != size) or _digest(tmp) != expected:
            raise ValueError(f"{dest.name} 校验失败")
        tmp.replace(dest)
    return dest


def supported_arch(cuda, capability):
    # These are the actual SM-specific builder DLLs in the pinned Windows wheel.
    sm = 10 * capability[0] + capability[1]
    if str(cuda).split(".")[0] != "13" or sm not in (75, 80, 86, 89, 90, 100, 120):
        return None
    return f"nvinfer_builder_resource_sm{sm}_10.dll"


def ensure_detector(directory, cache, report):
    """Install the pinned detector without replacing any user-supplied weights."""
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / LARCH[0].rsplit("/", 1)[1]
    if path.exists() and _digest(path) != LARCH[1]:
        path = directory / "md_v1000.0.0-larch-029b81bc.pt"
    if path.exists():
        if _digest(path) != LARCH[1]:
            raise ValueError("Larch 模型文件名冲突，已保留原文件")
        return path
    report("正在从 MegaDetector 官方 GitHub 获取 Larch 探测权重…")
    source = fetch_checked(LARCH, cache, report, size=51259584)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / path.name
        shutil.copyfile(source, staged)
        if _digest(staged) != LARCH[1]:
            raise ValueError("Larch 权重校验失败")
        staged.rename(path)
    return path


def unpack_tools(work, cache, resource, report):
    """Extract the signed distribution's runtime and only this device's builder."""
    runtime = work / "runtime"
    tools = work / "tools"
    tools.mkdir()
    libraries = fetch_checked(LIBS, cache, report, size=LIB_SIZE)
    with zipfile.ZipFile(libraries) as wheel:
        for item in ("__init__.py", "nvinfer_10.dll", "nvinfer_plugin_10.dll", "nvonnxparser_10.dll"):
            wheel.extract("tensorrt_libs/" + item, runtime)
        wheel.extract("tensorrt_libs/" + resource, tools)
        for item in wheel.namelist():
            if ".dist-info/" in item and "LICENSE" in item:
                wheel.extract(item, runtime)
    with zipfile.ZipFile(fetch_checked(BINDINGS, cache, report)) as wheel:
        wheel.extractall(runtime)
    with tarfile.open(fetch_checked(WRAPPER, cache, report)) as archive:
        prefix = f"tensorrt_cu13-{VERSION}/"
        for member in archive:
            if member.isfile() and member.name.startswith(prefix + "tensorrt/") and member.name.endswith(".py"):
                path = runtime / member.name.removeprefix(prefix)
                path.resolve().relative_to(runtime.resolve())
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, path.open("wb") as dest:
                    shutil.copyfileobj(source, dest)
    report("正在准备隔离的 ONNX 构建依赖…")
    for asset in BUILD_WHEELS:
        with zipfile.ZipFile(fetch_checked(asset, cache, report)) as wheel:
            wheel.extractall(tools)
    return runtime, tools


# The embedded interpreter ignores PYTHONPATH. Keep the temporary compiler and
# ONNX dependencies confined to a child that exits before activation.
_BOOTSTRAP = """
import os, sys, ctypes, runpy
runtime, tools, resource = sys.argv[1:4]
sys.path[:0] = [runtime, tools]
import torch, tensorrt, onnx
if tensorrt.__version__ != sys.argv[4]:
    raise RuntimeError("Unexpected TensorRT version")
directory = os.path.join(tools, 'tensorrt_libs')
dll_path = os.add_dll_directory(directory)
library = ctypes.WinDLL(os.path.join(directory, resource))
sys.argv = sys.argv[5:]
runpy.run_path(sys.argv[0], run_name='__main__')
"""


def compile_plan(python, root, runtime, tools, resource, script, model, out):
    from system.python_runtime import PYTHON_ISOLATION_ARGS, python_environment
    env = python_environment()
    env.update(YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true")
    result = subprocess.run(
        [str(python), *PYTHON_ISOLATION_ARGS, "-B", "-c", _BOOTSTRAP,
         str(runtime), str(tools), resource, VERSION, str(root / "scripts" / script),
         str(model), str(out)],
        env=env, cwd=root, capture_output=True, timeout=1800, text=True,
        encoding="utf-8", errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    if result.returncode:
        from .dinov3_maintenance import _command_error_summary
        raise RuntimeError(_command_error_summary("TensorRT 构建失败", result))


def install_directory(staged, target, validate):
    """Swap a verified build without removing the last usable engine on error."""
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        previous = Path(tmp) / "previous"
        if target.exists():
            target.rename(previous)
        try:
            staged.rename(target)
            if not validate():
                raise RuntimeError("本机 TensorRT 引擎验证失败")
        except BaseException:
            if target.exists():
                target.rename(staged)
            if previous.exists():
                previous.rename(target)
            raise


def _encoder_source(component):
    """Never build from a custom model path supplied by a job or user settings."""
    from system.dinov3.component import _component_root
    from system.dinov3.runtime import read_manifest
    name = (component or {}).get("manifest")
    if not name or Path(name).name != name:
        return None
    root = _component_root().resolve()
    path = (root / name).resolve()
    if path.parent != root or not path.is_file():
        return None
    data = read_manifest(path)
    if data.get("inference_recipe") != "tgef" or data.get("encoder_backend", "pytorch") != "pytorch":
        return None
    return path, data["encoder_sha256"]


def _hardware():
    if sys.platform != "win32" or sys.version_info[:2] != (3, 13) or sys.maxsize <= 2**32:
        return None
    import torch
    if not torch.version.cuda or not torch.cuda.is_available():
        return None
    return supported_arch(torch.version.cuda, torch.cuda.get_device_capability())


def _prepare(component, report, built, errors):
    from . import dinov3_maintenance as worker, maintenance
    from system.dinov3 import tensorrt_encoder as encoder, tensorrt_video as detector
    from system.model_sync.layout import get_model_layout

    root = maintenance.project_root()
    if not (root / "scripts" / "build_dinov3_tensorrt.py").is_file():
        return
    resource = _hardware()
    if not resource:
        return
    source = _encoder_source(component)
    need_encoder = source is not None and encoder.available_weights() != source[1]
    need_detector = not worker._inspect_existing_tensorrt().get("available")
    if not (need_encoder or need_detector):
        return
    python = maintenance.toolkit_python()
    toolkit = root / "toolkit"
    # Temporary build packages, compiler DLLs and ONNX graphs are not runtime dependencies.
    with tempfile.TemporaryDirectory(prefix=".neri-trt-", dir=toolkit) as folder:
        work = Path(folder)
        cache = work / "downloads"
        weights = None
        if need_detector:
            try:
                weights = worker._find_larch_weights(LARCH[1], trusted_only=True)
                if weights is None:
                    weights = ensure_detector(get_model_layout().detect_bundled, cache, report)
            except Exception as exc:
                errors.append(f"Larch 权重下载失败：{exc}")
        if not weights and not need_encoder:
            return
        if shutil.disk_usage(toolkit).free < 4 * 1024**3:
            raise RuntimeError("TensorRT 构建需要至少 4 GiB 可用空间")
        report("正在准备本机 TensorRT 构建环境…")
        runtime, tools = unpack_tools(work, cache, resource, report)
        jobs = []
        if weights:
            jobs.append(("Larch", "build_larch_tensorrt.py", weights))
        if need_encoder:
            jobs.append(("DINOv3", "build_dinov3_tensorrt.py", source[0]))
        for name, script, model in jobs:
            candidate = work / name
            report(f"正在为本机显卡构建 {name} TensorRT FP16 引擎…")
            try:
                compile_plan(python, root, runtime, tools, resource, script, model, candidate)
                # A process which already has this version loaded need not replace
                # locked runtime DLLs. New installations use only our verified files.
                target = detector._BUNDLE / "runtime"
                target.parent.mkdir(parents=True, exist_ok=True)
                if not target.is_dir() or not _runtime_ready():
                    ready = work / ("runtime-" + name)
                    shutil.copytree(runtime, ready)
                    install_directory(ready, target, _runtime_ready)
                if name == "Larch":
                    worker._install_tensorrt_bundle_files(candidate, detector._BUNDLE)
                else:
                    (candidate / "dinov3-fp16.onnx").unlink(missing_ok=True)
                    install_directory(candidate, encoder._BUNDLE,
                                      lambda: encoder.available_weights() == source[1])
                built.append(name)
            except Exception as exc:
                errors.append(f"{name} 构建失败：{exc}")


def _runtime_ready():
    from system.dinov3 import tensorrt_video
    try:
        return tensorrt_video._runtime_version() == VERSION
    except (ImportError, OSError, RuntimeError):
        return False


def prepare(component, acceleration, runtime):
    """An optional optimization must not invalidate a working model install."""
    if runtime != "gpu" or acceleration not in ("auto", "tensorrt_fp16"):
        return [], []
    from . import maintenance
    from system.dinov3.download_diagnostics import redact
    def report(message):
        maintenance._write_status({"state": "running", "progress": 86, "message": message})
    built, errors = [], []
    try:
        _prepare(component, report, built, errors)
    except Exception as exc:
        errors.append(f"TensorRT 准备失败：{exc}")
    return built, [redact(message)[:260] for message in errors]
