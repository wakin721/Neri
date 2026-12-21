"""FastAPI entrypoint for the Flutter-based Neri client."""

import ctypes
import importlib.util
import logging
import os
import sys
import threading
import time
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from system.config import APP_TITLE, APP_VERSION, SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from system.settings_manager import SettingsManager
from system.training import get_queue
from system.training.api import privacy_router

from . import __version__, acceleration
from .crash_logging import configure_backend_crash_logging
from .debug_info import clear_debug_storage, installed_packages, list_debug_logs, read_debug_log, runtime_diagnostics
from .models import (
    ClearCacheRequest,
    ClearCacheResponse,
    CreateJobRequest,
    DebugLogContent,
    DebugLogInfo,
    DetectionItem,
    HealthResponse,
    InstalledPackageInfo,
    InstallPytorchRequest,
    InstallYoloDependenciesRequest,
    ModelClassInfo,
    MaintenanceStartResponse,
    MaintenanceStatusResponse,
    JobSummary,
    PackageSourceResponse,
    PytorchInstallPlanResponse,
    ReinstallPackageRequest,
    RuntimeDiagnostics,
    SettingsResponse,
    SettingsUpdateRequest,
    UpdateSourceResponse,
    ValidationBatchMarkRequest,
    ValidationExportRequest,
    ValidationExportResponse,
    ValidationMarkRequest,
)
from .maintenance import (
    is_mainland_china,
    read_maintenance_status,
    resolve_package_source,
    resolve_pytorch_install_plan,
    schedule_backend_shutdown,
    start_package_reinstall,
    start_pytorch_install,
    start_yolo_dependencies_install,
)
from .model_services import (
    classification_model_directory,
    list_available_classification_models,
    list_available_models,
    model_directory,
)
from .preview_scan import ScanSuperseded, foreground_scans, root_scans
from .preview_changes import router as preview_changes_router
from .preview_memory import router as preview_memory_router
from .cluster_images import router as cluster_images_router
from .preview_directories import preview_directories
from .services import (
    JobNotFoundError,
    ProcessingJobManager,
    detect_gpu_available,
    export_validation_data,
    list_model_classes,
    load_species_types,
    mark_validation_items,
    mark_validation_item,
    missing_yolo_dependencies,
    preview_media_item,
    preview_media_items,
)

configure_backend_crash_logging()
logger = logging.getLogger(__name__)

@asynccontextmanager
async def app_lifespan(_app):
    queue = None
    from .dinov3_learning import resume_learning, stop_learning
    try:
        resume_learning()
    except Exception:
        logger.exception("Automatic model learning could not resume")
    try:
        queue = get_queue()
        queue.start()
    except Exception as error:
        logger.warning("Training worker unavailable (%s)", type(error).__name__)
    try:
        yield
    finally:
        stop_learning()
        if queue is not None:
            queue.stop()


app = FastAPI(
    title="Neri API",
    version=__version__,
    description="Python backend that exposes Neri infrared-camera processing capabilities to a Flutter Material 3 UI.",
    lifespan=app_lifespan,
)
app.include_router(privacy_router(get_queue))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(Exception)
async def unhandled_api_exception(request: Request, exc: Exception) -> JSONResponse:
    """Log uncaught API exceptions and return a readable local error."""

    logger.exception("Unhandled API exception during %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": f"后端内部错误：{exc}"})


job_manager = ProcessingJobManager()
settings_manager = SettingsManager()


def _start_parent_watchdog() -> None:
    """Exit this backend if the owning Flutter process disappears."""

    parent_pid_text = os.environ.get("NERI_PARENT_PID")
    if not parent_pid_text:
        return
    try:
        parent_pid = int(parent_pid_text)
    except ValueError:
        return
    if parent_pid <= 0:
        return

    def _watch_windows_parent() -> None:
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [
            ctypes.c_uint32,
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        kernel32.OpenProcess.restype = ctypes.c_void_p
        kernel32.WaitForSingleObject.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
        ]
        kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
        synchronize = 0x00100000
        infinite = 0xFFFFFFFF
        handle = kernel32.OpenProcess(synchronize, False, parent_pid)
        if not handle:
            # ERROR_INVALID_PARAMETER means the parent PID no longer exists.
            # Other failures, such as access-denied across integrity levels,
            # should not make the backend immediately exit after startup.
            if ctypes.get_last_error() == 87:
                os._exit(0)
            return
        try:
            kernel32.WaitForSingleObject(handle, infinite)
        finally:
            kernel32.CloseHandle(handle)
        os._exit(0)

    def _watch_posix_parent() -> None:
        while True:
            try:
                os.kill(parent_pid, 0)
            except OSError:
                os._exit(0)
            time.sleep(1)

    target = _watch_windows_parent if os.name == "nt" else _watch_posix_parent
    thread = threading.Thread(
        target=target,
        name="neri-parent-watchdog",
        daemon=True,
    )
    thread.start()


_start_parent_watchdog()


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return a simple readiness response for the frontend."""

    return HealthResponse(version=__version__)


@app.post("/api/shutdown")
def shutdown(background_tasks: BackgroundTasks) -> dict[str, str]:
    """Schedule the local backend to exit after the response is flushed."""

    background_tasks.add_task(schedule_backend_shutdown, 0.2)
    return {"status": "shutting_down"}


@app.post("/api/debug/simulate-crash")
def simulate_backend_crash(background_tasks: BackgroundTasks) -> dict[str, str]:
    """Schedule a non-zero backend exit for crash-report testing."""

    background_tasks.add_task(_exit_with_simulated_crash, 0.2)
    return {"status": "simulated_crash_scheduled"}


def _exit_with_simulated_crash(delay: float) -> None:
    time.sleep(delay)
    message = "调试模式模拟 Python 后端崩溃。"
    logger.error(message)
    print(message, file=sys.stderr, flush=True)
    os._exit(86)


_SETTINGS_WRITE_LOCK = threading.Lock()
_GPU_PROBE_LOCK = threading.Lock()
_GPU_PROBE_CACHE: dict[str, object] | None = None
_PREFERENCE_ONLY_SETTINGS_KEYS = frozenset({
    "quick_mark_list",
    "quick_mark_usage_counts",
    "quick_mark_recent_history",
    "auto_sort",
    "auto_group",
    "collapse_groups",
    "auto_group_detect_burst",
    "undo_steps",
    "export_species_summary",
    "export_detection_json",
    "export_empty_photos",
    "favorite_photo_paths",
    "favorite_photo_export_mode",
    "empty_photo_delete_mode",
    "theme_mode",
    "seed_color",
})


def clear_gpu_probe_cache() -> None:
    global _GPU_PROBE_CACHE
    with _GPU_PROBE_LOCK:
        _GPU_PROBE_CACHE = None


@app.get("/api/settings", response_model=SettingsResponse)
def settings(probe_gpu: bool = True) -> SettingsResponse:
    """Return Neri runtime settings and supported media formats."""
    return _build_settings_response(probe_gpu=probe_gpu)


def _build_settings_response(
    probe_gpu: bool = True,
    *,
    reuse_cached_gpu_probe: bool = False,
) -> SettingsResponse:

    stored_settings = settings_manager.load_settings() or {}
    mode = acceleration.mode_of(stored_settings)
    stored_settings["model_acceleration"] = mode
    stored_settings.setdefault("package_source", "auto")
    stored_settings.setdefault("update_source", "auto")
    stored_settings.setdefault("use_augment", True)
    stored_settings.setdefault("video_mode", "fast")
    stored_settings.setdefault("vid_stride", 3)
    stored_settings.setdefault("auto_group", True)
    stored_settings.setdefault("collapse_groups", True)
    stored_settings.setdefault("auto_group_detect_burst", True)
    stored_settings.setdefault("undo_steps", 200)
    quick_mark_settings = settings_manager.load_quick_mark_species() or {}
    if "quick_mark_list" not in stored_settings and isinstance(quick_mark_settings.get("list"), list):
        stored_settings["quick_mark_list"] = quick_mark_settings["list"]
    if "auto_sort" not in stored_settings and isinstance(quick_mark_settings.get("auto"), bool):
        stored_settings["auto_sort"] = quick_mark_settings["auto"]
    if "quick_mark_recent_history" not in stored_settings and isinstance(
        quick_mark_settings.get("recent_history"), list
    ):
        stored_settings["quick_mark_recent_history"] = quick_mark_settings["recent_history"]
    excluded_quick_mark_keys = {"list", "list_auto", "auto", "recent_history"}
    quick_mark_counts = {
        key: int(value)
        for key, value in quick_mark_settings.items()
        if key not in excluded_quick_mark_keys and isinstance(value, (int, float))
    }
    if "quick_mark_usage_counts" not in stored_settings and quick_mark_counts:
        stored_settings["quick_mark_usage_counts"] = quick_mark_counts
    available_models = list_available_models()
    available_classification_models = list_available_classification_models()
    has_saved_model = "selected_model" in stored_settings
    has_saved_classification = any(key in stored_settings for key in (
        "selected_classification_model", "selected_cls_model"))
    saved_model = stored_settings.get("selected_model")
    if "selected_classification_model" in stored_settings:
        saved_classification_model = stored_settings.get(
            "selected_classification_model"
        )
    else:
        saved_classification_model = stored_settings.get("selected_cls_model")
    selected_model = None
    from system.model_sync.catalog import (
        preferred_installed_dinov3_model,
        resolve_classification_model_selection,
        resolve_saved_model_path,
    )
    if isinstance(saved_model, str) and saved_model:
        selected_model = resolve_saved_model_path(saved_model,available_models)
    if not has_saved_model:
        selected_model = available_models[0].path if available_models else None

    selected_classification_model = None
    if isinstance(saved_classification_model, str) and saved_classification_model:
        # Migrate older bundled defaults only. Deliberately selecting Preview
        # after installing the component must still be possible.
        resolve_selection = (
            resolve_saved_model_path
            if stored_settings.get("classification_selection_version") == 1
            else resolve_classification_model_selection
        )
        selected_classification_model = resolve_selection(
            saved_classification_model, available_classification_models,
        )

    pytorch_available = importlib.util.find_spec("torch") is not None
    litert_available = all(
        importlib.util.find_spec(name) is not None
        for name in ("ai_edge_litert", "cv2", "numpy")
    )
    litert_models = [
        model for model in available_models if model.backend == "litert"
    ]
    missing_yolo = missing_yolo_dependencies()
    detection_ready = not missing_yolo or (
        litert_available and bool(litert_models)
    )
    lite_classifiers = [model for model in available_classification_models
                        if getattr(model, "encoder_backend", None) == "litert"]
    if not has_saved_classification and litert_available and lite_classifiers:
        preferred_classifier = preferred_installed_dinov3_model(
            available_classification_models
        )
        preferred_path = (
            preferred_classifier.path
            if preferred_classifier is not None
            and any(model.path == preferred_classifier.path for model in lite_classifiers)
            else None
        )
        selected_classification_model = preferred_path or lite_classifiers[0].path
    if missing_yolo:
        runnable_classifiers={model.path for model in available_classification_models
            if (getattr(model,'encoder_backend',None)=='litert' and litert_available)
            or (model.backend=='dinov3' and getattr(model,'encoder_backend',None) in {None,'pytorch'}
                and pytorch_available)}
        if selected_classification_model not in runnable_classifiers:
            selected_classification_model = None
            if saved_classification_model and litert_available and lite_classifiers:
                selected_classification_model = lite_classifiers[0].path
        if litert_models:
            selected_model = litert_models[0].path
    if (
        isinstance(saved_classification_model, str)
        and saved_classification_model.strip()
        and isinstance(selected_classification_model, str)
        and selected_classification_model != saved_classification_model
    ):
        stored_settings["selected_classification_model"] = selected_classification_model

    global _GPU_PROBE_CACHE
    from system.dinov3 import tensorrt_encoder
    cached_probe = None
    if reuse_cached_gpu_probe:
        with _GPU_PROBE_LOCK:
            cached_probe = _GPU_PROBE_CACHE
    if cached_probe is not None:
        gpu = bool(cached_probe["gpu"])
        nvidia = bool(cached_probe["nvidia"])
        encoder_weights = cached_probe["encoder_weights"]
    elif probe_gpu:
        gpu = detect_gpu_available()
        nvidia = gpu and acceleration.trt.nvidia_available()
        encoder_weights = tensorrt_encoder.available_weights() if nvidia else None
        with _GPU_PROBE_LOCK:
            _GPU_PROBE_CACHE = {
                "gpu": gpu,
                "nvidia": nvidia,
                "encoder_weights": encoder_weights,
            }
    else:
        gpu = False
        nvidia = False
        encoder_weights = None
    profile_weights = encoder_weights if probe_gpu else tensorrt_encoder.profile_weights()
    if profile_weights:
        for model in available_classification_models:
            model.tensorrt_encoder_compatible = tensorrt_encoder.compatible_model(model, profile_weights)
    engine_path = (
        acceleration.trt.compatible_detector(available_models, selected_model)
        if nvidia and not missing_yolo else None
    )
    if selected_model or not has_saved_model:
        selected_model = acceleration.detector_for(
            mode, selected_model, available_models, engine_path,
        ) or selected_model
        if selected_model:
            stored_settings["selected_model"] = selected_model
    return SettingsResponse(
        app_title=APP_TITLE,
        app_version=APP_VERSION,
        supported_image_extensions=list(SUPPORTED_IMAGE_EXTENSIONS),
        supported_video_extensions=list(SUPPORTED_VIDEO_EXTENSIONS),
        model_directory=str(model_directory()),
        classification_model_directory=str(classification_model_directory()),
        available_models=available_models,
        available_classification_models=available_classification_models,
        selected_model=selected_model,
        selected_classification_model=selected_classification_model,
        species_types=load_species_types(),
        # The first screen must not import PyTorch just to display settings.
        # The client requests the full GPU status after the shell is ready.
        gpu_available=gpu,
        nvidia_gpu_available=nvidia,
        tensorrt_available=bool(engine_path),
        tensorrt_encoder_available=bool(encoder_weights),
        tensorrt_model_path=engine_path,
        missing_yolo_dependencies=missing_yolo,
        pytorch_available=pytorch_available,
        litert_available=litert_available,
        detection_ready=detection_ready,
        settings=stored_settings,
    )


@app.get("/api/models/classes", response_model=list[ModelClassInfo])
def model_classes(model_path: str = Query(..., min_length=1)) -> list[ModelClassInfo]:
    """Return the classes exposed by a selected YOLO model."""

    try:
        return list_model_classes(model_path)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.put("/api/settings", response_model=SettingsResponse)
def update_settings(request: SettingsUpdateRequest) -> SettingsResponse:
    """Persist advanced settings and return the refreshed settings snapshot."""

    if ("model_acceleration" in request.settings
            and acceleration.mode_of(request.settings) != request.settings["model_acceleration"]):
        raise HTTPException(status_code=400, detail="无法识别所选的模型加速方式。")
    with _SETTINGS_WRITE_LOCK:
        before_settings = dict(settings_manager.load_settings() or {})
        effective_changed_keys = {
            key
            for key, value in request.settings.items()
            if key not in before_settings or before_settings.get(key) != value
        }
        current_settings = dict(before_settings)
        current_settings.update(request.settings)
        if "selected_classification_model" in request.settings:
            current_settings["classification_selection_version"] = 1
        if not settings_manager.save_settings(current_settings):
            raise HTTPException(status_code=500, detail="Failed to save settings")
        quick_mark_settings = settings_manager.load_quick_mark_species() or {}
        quick_mark_list = current_settings.get("quick_mark_list")
        if isinstance(quick_mark_list, list):
            quick_mark_settings["list"] = quick_mark_list
        if isinstance(current_settings.get("auto_sort"), bool):
            quick_mark_settings["auto"] = current_settings["auto_sort"]
        recent_history = current_settings.get("quick_mark_recent_history")
        if isinstance(recent_history, list):
            quick_mark_settings["recent_history"] = recent_history
        usage_counts = current_settings.get("quick_mark_usage_counts")
        if isinstance(usage_counts, dict):
            for key, value in usage_counts.items():
                if isinstance(value, (int, float)):
                    quick_mark_settings[str(key)] = int(value)
        settings_manager.save_quick_mark_species(quick_mark_settings)
    if not effective_changed_keys or effective_changed_keys <= _PREFERENCE_ONLY_SETTINGS_KEYS:
        with _GPU_PROBE_LOCK:
            has_cached_probe = _GPU_PROBE_CACHE is not None
        if has_cached_probe:
            return _build_settings_response(
                probe_gpu=True,
                reuse_cached_gpu_probe=True,
            )
    clear_gpu_probe_cache()
    return settings()


@app.get("/api/environment/maintenance-status", response_model=MaintenanceStatusResponse)
def maintenance_status() -> MaintenanceStatusResponse:
    """Return the last environment-maintenance status."""

    return MaintenanceStatusResponse(**read_maintenance_status())


@app.get("/api/environment/package-source", response_model=PackageSourceResponse)
def package_source(
    source: str = Query("auto", min_length=1, max_length=32),
) -> PackageSourceResponse:
    """Resolve the configured Python package source for the current public IP."""

    source_key, source_label, _ = resolve_package_source(source)
    return PackageSourceResponse(source=source_key, label=source_label)


@app.get("/api/environment/update-source", response_model=UpdateSourceResponse)
def update_source() -> UpdateSourceResponse:
    """Use the Python package detector for the desktop update download source."""

    return UpdateSourceResponse(mainland_china=is_mainland_china())


@app.get("/api/debug/packages", response_model=list[InstalledPackageInfo])
def debug_packages() -> list[InstalledPackageInfo]:
    """Return installed Python packages for diagnostics."""

    return [InstalledPackageInfo(**item) for item in installed_packages()]


@app.get("/api/debug/runtime", response_model=RuntimeDiagnostics)
def debug_runtime() -> RuntimeDiagnostics:
    """Return runtime PyTorch and GPU diagnostics."""

    return RuntimeDiagnostics(**runtime_diagnostics())


@app.get("/api/debug/logs", response_model=list[DebugLogInfo])
def debug_logs() -> list[DebugLogInfo]:
    """Return software log files available for diagnostics."""

    return [DebugLogInfo(**item) for item in list_debug_logs()]


@app.get("/api/debug/logs/content", response_model=DebugLogContent)
def debug_log_content(
    path: str = Query(..., min_length=1),
    max_bytes: int = Query(32_000, ge=1024, le=200_000),
) -> DebugLogContent:
    """Return readable content for one whitelisted software log."""

    try:
        return DebugLogContent(**read_debug_log(path, max_bytes=max_bytes))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/debug/clear-cache", response_model=ClearCacheResponse)
def clear_cache(request: ClearCacheRequest) -> ClearCacheResponse:
    """Clear selected local logs and runtime cache files."""

    try:
        return ClearCacheResponse(
            **clear_debug_storage(
                clear_logs=request.clear_logs,
                clear_software_cache=request.clear_software_cache,
            )
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/environment/pytorch-install-plan", response_model=PytorchInstallPlanResponse)
def pytorch_install_plan(env_choice: str = Query("自动检测", min_length=1)) -> PytorchInstallPlanResponse:
    """Resolve PyTorch target and Intel driver preflight data."""

    try:
        plan = resolve_pytorch_install_plan(env_choice)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PytorchInstallPlanResponse(**plan)


@app.post("/api/environment/install-pytorch", response_model=MaintenanceStartResponse, status_code=202)
def install_pytorch(request: InstallPytorchRequest, background_tasks: BackgroundTasks) -> MaintenanceStartResponse:
    """Start PyTorch installation, then restart the Python backend."""

    try:
        status = start_pytorch_install(
            request.env_choice,
            request.package_source,
            install_intel_driver=request.install_intel_driver,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    background_tasks.add_task(schedule_backend_shutdown)
    return MaintenanceStartResponse(**status)


@app.post("/api/environment/install-yolo-dependencies", response_model=MaintenanceStartResponse, status_code=202)
def install_yolo_dependencies(
    request: InstallYoloDependenciesRequest,
    background_tasks: BackgroundTasks,
) -> MaintenanceStartResponse:
    """Install PyTorch and ultralytics, then restart the Python backend."""

    try:
        status = start_yolo_dependencies_install(
            request.env_choice,
            request.package_source,
            install_intel_driver=request.install_intel_driver,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    background_tasks.add_task(schedule_backend_shutdown)
    return MaintenanceStartResponse(**status)


@app.post("/api/environment/reinstall-package", response_model=MaintenanceStartResponse, status_code=202)
def reinstall_package(
    request: ReinstallPackageRequest,
    background_tasks: BackgroundTasks,
) -> MaintenanceStartResponse:
    """Force-reinstall one Python package, then restart the Python backend."""

    try:
        status = start_package_reinstall(request.package, request.package_source)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    background_tasks.add_task(schedule_backend_shutdown)
    return MaintenanceStartResponse(**status)


def _missing_job_pytorch_dependencies(request: CreateJobRequest) -> list[str]:
    """Keep LiteRT jobs independent of unused YOLO/PyTorch packages."""
    from .services import (
        _dino_manifest_payload,
        _resolve_classification_model_path,
        _resolve_model_path,
    )

    options = request.options
    if options.model_path:
        detector = _resolve_model_path(options.model_path)
        if detector.suffix.lower() not in {".tflite", ".litert"}:
            return missing_yolo_dependencies()
    if options.classification_model_path:
        classifier = _resolve_classification_model_path(options.classification_model_path)
        manifest = _dino_manifest_payload(classifier)
        if manifest is None:
            return missing_yolo_dependencies()
        if manifest.get("encoder_backend", "pytorch") != "litert":
            return ["torch"] if importlib.util.find_spec("torch") is None else []
    return []


@app.post("/api/jobs", response_model=JobSummary, status_code=202)
def create_job(request: CreateJobRequest) -> JobSummary:
    """Start an asynchronous folder processing job."""

    if request.options.enable_detection:
        try:
            if "model_acceleration" not in request.options.model_fields_set:
                preference = acceleration.mode_of(settings_manager.load_settings() or {})
                request = request.model_copy(update={
                    "options": request.options.model_copy(update={"model_acceleration": preference}),
                })
            request = acceleration.resolve_request(request, list_available_models)
            missing = _missing_job_pytorch_dependencies(request)
        except (ValueError, OSError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if missing:
            raise HTTPException(
                status_code=409,
                detail={
                    "code": "missing_yolo_dependencies",
                    "message": "所选模型缺少处理依赖，请先安装依赖后再开始识别。",
                    "missing": missing,
                },
            )
    return job_manager.create_job(request)


@app.post("/api/jobs/{job_id}/cancel", response_model=JobSummary)
def cancel_job(job_id: str) -> JobSummary:
    """Request cancellation for a queued or running processing job."""

    try:
        return job_manager.cancel_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


@app.post("/api/jobs/{job_id}/resume", response_model=JobSummary, status_code=202)
def resume_job(job_id: str) -> JobSummary:
    """Resume an interrupted processing job in place."""

    try:
        return job_manager.resume_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post(
    "/api/jobs/{job_id}/retry-failed",
    response_model=JobSummary,
    status_code=202,
)
def retry_failed_job(job_id: str) -> JobSummary:
    """Create a new job containing only the failed items from one job."""

    try:
        return job_manager.retry_failed_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/jobs/{job_id}", status_code=204)
def delete_job(job_id: str) -> None:
    """Delete one job from the progress list."""

    try:
        job_manager.delete_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc


@app.delete("/api/jobs", status_code=204)
def clear_jobs() -> None:
    """Clear all jobs from the progress list."""

    job_manager.clear_jobs()


app.include_router(preview_changes_router)
app.include_router(preview_memory_router)
app.include_router(cluster_images_router)


@app.get("/api/preview/directories", response_model=list[str])
def preview_directory_list(input_path: str = Query(..., min_length=1)) -> list[str]:
    """List terminal media folders without waiting for the media snapshot."""
    try:
        return preview_directories(input_path)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/preview", response_model=list[DetectionItem])
def preview(
    response: Response,
    input_path: str = Query(..., min_length=1),
    output_dir: str | None = None,
    include_cached: bool = True,
    background: bool = False,
    defer_false_positives: bool = False,
    scan_id: str | None = Query(None, min_length=1, max_length=96),
) -> list[DetectionItem]:
    """List previewable media and cached DB detections without starting a job."""

    # Visible child scans can supersede each other without cancelling the
    # parent snapshot that continues to fill the directory cache.
    coordinator = root_scans if background else foreground_scans
    key = (os.path.normcase(os.path.abspath(input_path)), output_dir, include_cached, defer_false_positives)
    if defer_false_positives:
        response.headers["X-Neri-Deferred-Memory"] = "1"

    def read(cancelled, report):
        options = {"defer_false_positives": True, "progress": report} if defer_false_positives else {}
        return preview_media_items(input_path, output_dir, include_cached=include_cached,
                                   cancelled=cancelled, **options)

    try:
        return coordinator.run(key, scan_id, read)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ScanSuperseded as exc:
        raise HTTPException(409, "Preview scan superseded") from exc


@app.get("/api/preview/item", response_model=DetectionItem)
def preview_item(
    file_path: str = Query(..., min_length=1),
    input_path: str | None = None,
    output_dir: str | None = None,
) -> DetectionItem:
    """Return full metadata for one preview item."""

    try:
        return preview_media_item(file_path, input_path, output_dir)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/validation/mark", response_model=DetectionItem)
def mark_validation(request: ValidationMarkRequest) -> DetectionItem:
    """Persist one manual validation decision and return the refreshed item."""

    try:
        return mark_validation_item(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/validation/mark/batch", response_model=list[DetectionItem])
def mark_validation_batch(request: ValidationBatchMarkRequest) -> list[DetectionItem]:
    """Persist multiple manual validation decisions in one batch."""

    try:
        return mark_validation_items(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/validation/export", response_model=ValidationExportResponse)
def export_validation(request: ValidationExportRequest) -> ValidationExportResponse:
    """Export validation data using system.data_processor."""

    try:
        return export_validation_data(request)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.get("/api/jobs", response_model=list[JobSummary])
def list_jobs(include_results: bool = Query(True)) -> list[JobSummary]:
    """List all jobs known to this backend process."""

    return job_manager.list_jobs(include_results=include_results)


@app.get("/api/jobs/{job_id}", response_model=JobSummary)
def get_job(job_id: str) -> JobSummary:
    """Fetch progress and results for a single job."""

    try:
        return job_manager.get_job(job_id)
    except JobNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Job not found") from exc
