"""Local API routes for environment maintenance and diagnostics."""

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query

from .debug_info import (
    clear_debug_storage,
    installed_packages,
    list_debug_logs,
    read_debug_log,
    runtime_diagnostics,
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
from .models import (
    ClearCacheRequest,
    ClearCacheResponse,
    DebugLogContent,
    DebugLogInfo,
    InstalledPackageInfo,
    InstallPytorchRequest,
    InstallYoloDependenciesRequest,
    MaintenanceStartResponse,
    MaintenanceStatusResponse,
    PackageSourceResponse,
    PytorchInstallPlanResponse,
    ReinstallPackageRequest,
    RuntimeDiagnostics,
    UpdateSourceResponse,
)

router = APIRouter()


@router.get("/api/environment/maintenance-status", response_model=MaintenanceStatusResponse)
def maintenance_status() -> MaintenanceStatusResponse:
    """Return the last environment-maintenance status."""

    return MaintenanceStatusResponse(**read_maintenance_status())


@router.get("/api/environment/package-source", response_model=PackageSourceResponse)
def package_source(
    source: str = Query("auto", min_length=1, max_length=32),
) -> PackageSourceResponse:
    """Resolve the configured Python package source for the current public IP."""

    source_key, source_label, _ = resolve_package_source(source)
    return PackageSourceResponse(source=source_key, label=source_label)


@router.get("/api/environment/update-source", response_model=UpdateSourceResponse)
def update_source() -> UpdateSourceResponse:
    """Use the Python package detector for the desktop update download source."""

    return UpdateSourceResponse(mainland_china=is_mainland_china())


@router.get("/api/debug/packages", response_model=list[InstalledPackageInfo])
def debug_packages() -> list[InstalledPackageInfo]:
    """Return installed Python packages for diagnostics."""

    return [InstalledPackageInfo(**item) for item in installed_packages()]


@router.get("/api/debug/runtime", response_model=RuntimeDiagnostics)
def debug_runtime() -> RuntimeDiagnostics:
    """Return runtime PyTorch and GPU diagnostics."""

    return RuntimeDiagnostics(**runtime_diagnostics())


@router.get("/api/debug/logs", response_model=list[DebugLogInfo])
def debug_logs() -> list[DebugLogInfo]:
    """Return software log files available for diagnostics."""

    return [DebugLogInfo(**item) for item in list_debug_logs()]


@router.get("/api/debug/logs/content", response_model=DebugLogContent)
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


@router.post("/api/debug/clear-cache", response_model=ClearCacheResponse)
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


@router.get("/api/environment/pytorch-install-plan", response_model=PytorchInstallPlanResponse)
def pytorch_install_plan(env_choice: str = Query("自动检测", min_length=1)) -> PytorchInstallPlanResponse:
    """Resolve PyTorch target and Intel driver preflight data."""

    try:
        plan = resolve_pytorch_install_plan(env_choice)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return PytorchInstallPlanResponse(**plan)


@router.post("/api/environment/install-pytorch", response_model=MaintenanceStartResponse, status_code=202)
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
    background_tasks.add_task(schedule_backend_shutdown, maintenance_id=status["maintenance_id"])
    return MaintenanceStartResponse(**status)


@router.post("/api/environment/install-yolo-dependencies", response_model=MaintenanceStartResponse, status_code=202)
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
    background_tasks.add_task(schedule_backend_shutdown, maintenance_id=status["maintenance_id"])
    return MaintenanceStartResponse(**status)


@router.post("/api/environment/reinstall-package", response_model=MaintenanceStartResponse, status_code=202)
def reinstall_package(
    request: ReinstallPackageRequest,
    background_tasks: BackgroundTasks,
) -> MaintenanceStartResponse:
    """Force-reinstall one Python package, then restart the Python backend."""

    try:
        status = start_package_reinstall(request.package, request.package_source)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    background_tasks.add_task(schedule_backend_shutdown, maintenance_id=status["maintenance_id"])
    return MaintenanceStartResponse(**status)
