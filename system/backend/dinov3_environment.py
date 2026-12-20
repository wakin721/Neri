"""FastAPI environment-maintenance surface for the offline DINOv3 component."""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, BackgroundTasks, HTTPException
from pydantic import BaseModel, Field

from system.dinov3.component import dinov3_component_status
from system.dinov3.distribution import DinoV3DistributionClient, DinoV3DistributionError
from system.dinov3.runtime_selection import resolve_runtime_choice
from system.model_sync.layout import get_model_layout

from .dinov3_maintenance import start_dinov3_install, start_dinov3_remove
from .maintenance import schedule_backend_shutdown


class DinoV3InstallRequest(BaseModel):
    env_choice: str = Field(default="自动检测", min_length=1, max_length=64)
    package_source: str = Field(default="auto", min_length=1, max_length=32)
    runtime_choice: Literal["auto", "cpu", "gpu"] = "auto"
    acceleration: Literal["auto", "litert", "pytorch", "tensorrt_fp16"] = "auto"
    repair_only: bool = False


class DinoV3ComponentStatusResponse(BaseModel):
    installed: bool
    healthy: bool
    architecture: str
    component_version: int
    display_name: str
    class_count: int | None = None
    feature_dim: int | None = None
    manifest: str | None = None
    message: str = ""
    encoder_backend: str | None = None
    runtime_choice: str | None = None
    resolved_runtime_choice: str | None = None


class DinoV3MaintenanceStartResponse(BaseModel):
    operation: str = ""
    state: str = "starting"
    message: str = ""
    progress: int = 0
    status_path: str | None = None
    log_path: str | None = None
    maintenance_pid: int | None = None
    runtime_choice: str | None = None
    resolved_runtime_choice: str | None = None
    acceleration: str | None = None
    resolved_acceleration: str | None = None
    acceleration_message: str = ""
    tensorrt_reused: bool | None = None
    tensorrt_build_attempted: bool | None = None
    tensorrt_unavailable: bool | None = None
    repair_only: bool = False


class DinoV3UpdateResponse(BaseModel):
    available: bool
    runtime: Literal["cpu", "gpu"]
    download_bytes: int
    manifest_id: str


class DinoV3UpdateResponse(BaseModel):
    available: bool
    runtime: Literal["cpu", "gpu"]
    download_bytes: int
    manifest_id: str


def dinov3_environment_router() -> APIRouter:
    router = APIRouter(prefix="/api/environment", tags=["environment", "dinov3"])

    @router.get("/dinov3-status", response_model=DinoV3ComponentStatusResponse)
    def status() -> DinoV3ComponentStatusResponse:
        return DinoV3ComponentStatusResponse(**dinov3_component_status())

    @router.get("/dinov3-update", response_model=DinoV3UpdateResponse)
    def check_update(runtime_choice: Literal["auto", "cpu", "gpu"] = "auto"):
        runtime = resolve_runtime_choice(runtime_choice)
        client = DinoV3DistributionClient(runtime=runtime, current=True,
                                          installed_dir=get_model_layout().dinov3_root)
        try:
            manifest = client.fetch_manifest()
        except DinoV3DistributionError as exc:
            raise HTTPException(status_code=503, detail="无法获取最新的联合模型清单。") from exc
        changed = [entry for entry in manifest.files if client.installed_file(entry) is None]
        return DinoV3UpdateResponse(
            available=bool(changed), runtime=runtime, manifest_id=manifest.manifest_id,
            download_bytes=sum(item.size for item in changed),
        )

    @router.post(
        "/install-dinov3",
        response_model=DinoV3MaintenanceStartResponse,
        status_code=202,
    )
    def install(
        request: DinoV3InstallRequest,
        background_tasks: BackgroundTasks,
    ) -> DinoV3MaintenanceStartResponse:
        try:
            options: dict[str, object] = {}
            if request.acceleration != "auto":
                options["acceleration"] = request.acceleration
            if request.repair_only:
                options["repair_only"] = True
            result = start_dinov3_install(
                request.env_choice,
                request.package_source,
                request.runtime_choice,
                **options,
            )
            result.setdefault("acceleration", request.acceleration)
            result.setdefault("repair_only", request.repair_only)
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        background_tasks.add_task(schedule_backend_shutdown)
        return DinoV3MaintenanceStartResponse(**result)

    @router.post(
        "/remove-dinov3",
        response_model=DinoV3MaintenanceStartResponse,
        status_code=202,
    )
    def remove(
        background_tasks: BackgroundTasks,
    ) -> DinoV3MaintenanceStartResponse:
        try:
            result = start_dinov3_remove()
        except (FileNotFoundError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        background_tasks.add_task(schedule_backend_shutdown)
        return DinoV3MaintenanceStartResponse(**result)

    return router
