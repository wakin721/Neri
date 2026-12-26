"""Cancellable, camera-local false-positive projections for an open preview."""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
import sqlite3

from fastapi import APIRouter, HTTPException, Response
from pydantic import BaseModel, Field

from . import false_positive_index as storage
from .false_positive import annotate_records
from .models import DetectionItem
from .preview_fast import load_media_indexes
from .preview_scan import ScanSuperseded, foreground_scans, memory_scans, root_scans

router = APIRouter()
_lanes = (foreground_scans, root_scans, memory_scans)


@router.get("/api/preview/progress")
async def preview_progress(scan_id: str):
    for lane in _lanes:
        status = lane.status(scan_id)
        if status is not None:
            return status
    return Response(status_code=204)


@router.delete("/api/preview/progress")
async def cancel_preview(scan_id: str):
    for lane in _lanes:
        lane.cancel(scan_id)
    return Response(status_code=204)


class PreviewMemoryRequest(BaseModel):
    input_path: str = Field(min_length=1)
    scan_id: str = Field(min_length=1, max_length=96)


def _project_camera(directory: Path, cancelled, report) -> list[DetectionItem]:
    """Return only marked files. A successful empty list revokes previous marks."""
    from . import job_manager
    from system.detection_db import get_db_path

    def check():
        if cancelled():
            raise ScanSuperseded()

    check()
    if not directory.is_dir():
        raise ValueError("机位目录不存在")
    dbs = job_manager._candidate_detection_dbs_for_roots([directory], recursive=False)
    if not dbs:
        return []

    def generation():
        return tuple(storage.database_stamp(db) for db in dbs)

    initial = generation()

    def check_current():
        check()
        if generation() != initial:
            raise RuntimeError("标注已更新，请重新读取机位")

    report("indexing", 0, 0)
    stamps = storage.media_stamps(directory, check)
    records, flags = load_media_indexes(
        stamps, lambda *args, **kwargs: dbs,
        reuse_detections=True,
        cancelled=cancelled, progress=lambda done, total: report("indexing", done, total),
    )
    check_current()
    inputs = {p: records[str(p)] for p in stamps if str(p) in records}
    if not inputs:
        return []
    # Only reuse a matching index. Never start an index rebuild on the preview path.
    indexed = (len(dbs) == 1 and dbs[0] == Path(get_db_path(str(directory)))
               and storage.index_path(directory).is_file())
    report("matching", 0, len(inputs))
    with (storage.camera_index(directory) if indexed else nullcontext(None)) as index:
        if index is not None:
            index.stamps = stamps
            if not index.load(index.signature(dbs[0], stamps, initial[0])):
                index = None
        projected = annotate_records(
            inputs, {p for p in inputs if flags.get(str(p))}, index_cache=index,
            check_current=check_current, cancelled=cancelled,
            progress=lambda done, total: report("matching", done, total),
        )
    check_current()
    items = []
    for path, data in projected.items():
        check()
        if not any(isinstance(b, dict) and b.get("false_positive") for b in data.get("检测框") or []):
            continue
        item = job_manager._build_fast_metadata_item(path)
        item = job_manager._apply_validation_state(item, str(path), flags)
        item = job_manager._apply_detection_data(item, data)
        # The desktop already has the photo and raw detection payload. Only
        # normalized box identities and markers are needed to apply a delta.
        items.append(item.model_copy(update={"detection_data": {}}))
    check_current()
    return items


@router.post("/api/preview/memory", response_model=list[DetectionItem])
def preview_memory(request: PreviewMemoryRequest):
    directory = Path(request.input_path).expanduser().resolve()
    try:
        return memory_scans.run(
            directory, request.scan_id,
            lambda cancelled, report: _project_camera(directory, cancelled, report),
        )
    except ScanSuperseded as exc:
        raise HTTPException(409, "Preview scan superseded") from exc
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (OSError, RuntimeError, sqlite3.Error) as exc:
        raise HTTPException(409, f"机位误检比对未完成：{exc}") from exc
