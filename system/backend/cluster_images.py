"""Lazy, read-only thumbnails and frame context for a cluster review."""
from __future__ import annotations

from contextlib import closing
import json
import math
import sqlite3
from threading import BoundedSemaphore
from pathlib import Path

from fastapi import APIRouter, HTTPException, Response

from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from system.detection_db import get_db_path
from system.dinov3.observation_support import (
    _box_bbox, _locate_raw_box, parse_dinov3_observation_id,
)

router = APIRouter()
# A large grid may queue dozens of thumbnails at once. Bound full-size decodes.
_decoders = BoundedSemaphore(3)


def _frame_rect(box, width, height):
    coords = _box_bbox(box)
    if not coords or not all(map(math.isfinite, coords)):
        return None
    if all(0 <= v <= 1 for v in coords):
        coords = [v * dim for v, dim in zip(coords, (width, height, width, height))]
    x, y, r, b = coords
    x, y = max(0, math.floor(x)), max(0, math.floor(y))
    r, b = min(width, math.ceil(r)), min(height, math.ceil(b))
    return (x, y, r, b) if r > x and b > y else None


def _same_frame(box, target):
    if target.get("frame_index") is not None:
        return box.get("frame_index") == target["frame_index"]
    return box.get("timestamp") == target.get("timestamp")


def _render(observation_id: str, context: bool) -> bytes:
    from .media_examples import _read_media_frame
    import cv2

    decoded = parse_dinov3_observation_id(observation_id)
    path = decoded[0]
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("不支持的媒体格式")
    db = Path(get_db_path(str(path.parent)))
    if not db.is_file() or db.resolve().parent != path.parent:
        raise FileNotFoundError("当前机位缺少标注库")
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True, timeout=3)) as conn:
        row = conn.execute("SELECT detection_json FROM detections WHERE base_name=? AND image_filename=?",
                           (path.stem, path.name)).fetchone()
    if not row:
        raise FileNotFoundError("未找到该文件的检测记录")
    boxes = json.loads(row[0]).get("检测框") or []
    # An edited rectangle may no longer match the coordinates encoded in its
    # stable observation ID. Always render the saved box and its exact frame.
    target = _locate_raw_box(boxes, observation_id, decoded)
    frame = _read_media_frame(dict(source_path=str(path), frame_index=target.get("frame_index"),
                                   timestamp_seconds=target.get("timestamp")))
    height, width = frame.shape[:2]
    rect = _frame_rect(target, width, height)
    if rect is None:
        raise ValueError("检测框超出画面范围")
    if not context:
        x, y, r, b = rect
        pad = max(2, int(max(r - x, b - y) * .12))
        frame = frame[max(0, y-pad):min(height, b+pad), max(0, x-pad):min(width, r+pad)]
    scale = min(1.0, (1600 if context else 320) / max(frame.shape[:2]))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)),
                                   max(1, round(frame.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
    if context:
        def outline(bounds, color, thickness):
            x, y, r, b = [round(v * scale) for v in bounds]
            cv2.rectangle(frame, (x, y), (r-1, b-1), (0, 0, 0), thickness + 2)
            cv2.rectangle(frame, (x, y), (r-1, b-1), color, thickness)

        for box in boxes:
            if (not isinstance(box, dict) or box is target or not _same_frame(box, target)
                    or box.get("物种") == "空"):
                continue
            other = _frame_rect(box, width, height)
            if other:
                outline(other, (255, 213, 0), 2)
        outline(rect, (0, 215, 255), 4)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("无法编码预览图")
    return encoded.tobytes()


@router.get("/api/dino/feedback/observations/{observation_id}/review-image")
def review_image(observation_id: str, context: bool = False):
    try:
        with _decoders:
            content = _render(observation_id, context)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(404, "检测目标不存在，请刷新") from exc
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(400, f"无法预览当前目标：{exc}") from exc
    return Response(content, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})
