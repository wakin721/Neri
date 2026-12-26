"""Lazy, read-only thumbnails and frame context for a cluster review."""
from __future__ import annotations

import asyncio
import base64
from collections import OrderedDict
import hashlib
import json
import math
import sqlite3
from threading import Lock
from weakref import WeakKeyDictionary

import anyio
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import JSONResponse

from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
from .camera_records import review_json
from system.dinov3.observation_support import (
    _box_bbox, _locate_raw_box, decode_saved_box_id,
)

router = APIRouter()
# A large grid may queue dozens of thumbnails at once. Bound full-size decodes
# per running event loop so sync worker threads are never starved.
_loop_semaphores: WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Semaphore] = WeakKeyDictionary()
_cache_lock = Lock()
_render_cache: OrderedDict[tuple[object, ...], bytes] = OrderedDict()
_render_cache_bytes = 0
_RENDER_CACHE_MAX_ITEMS = 128
_RENDER_CACHE_MAX_BYTES = 16 * 1024 * 1024


def _loop_semaphore() -> asyncio.Semaphore:
    loop = asyncio.get_running_loop()
    sem = _loop_semaphores.get(loop)
    if sem is None:
        sem = asyncio.Semaphore(3)
        _loop_semaphores[loop] = sem
    return sem


def _cache_get(key: tuple[object, ...]) -> bytes | None:
    with _cache_lock:
        value = _render_cache.get(key)
        if value is not None:
            _render_cache.move_to_end(key)
        return value


def _cache_put(key: tuple[object, ...], value: bytes) -> None:
    global _render_cache_bytes
    size = len(value)
    if size > _RENDER_CACHE_MAX_BYTES:
        return
    with _cache_lock:
        old = _render_cache.pop(key, None)
        if old is not None:
            _render_cache_bytes -= len(old)
        _render_cache[key] = value
        _render_cache_bytes += size
        while len(_render_cache) > _RENDER_CACHE_MAX_ITEMS or _render_cache_bytes > _RENDER_CACHE_MAX_BYTES:
            _, evicted = _render_cache.popitem(last=False)
            _render_cache_bytes -= len(evicted)


def clear_review_image_cache() -> None:
    global _render_cache_bytes
    with _cache_lock:
        _render_cache.clear()
        _render_cache_bytes = 0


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


def _normalized_frame_box(box, width, height):
    if _frame_rect(box, width, height) is None:
        return None
    coords = _box_bbox(box)
    if all(0 <= value <= 1 for value in coords):
        normalized = coords
    else:
        normalized = [
            coords[0] / width,
            coords[1] / height,
            coords[2] / width,
            coords[3] / height,
        ]
    x, y, r, b = (min(1.0, max(0.0, float(value))) for value in normalized)
    if r <= x or b <= y:
        return None
    return [x, y, r, b]


def _box_species(box) -> str:
    for key in ("物种", "species"):
        value = box.get(key)
        if value is not None:
            text = str(value).strip()
            if text:
                return text
    return ""


def _is_marked_empty(box) -> bool:
    return _box_species(box).casefold() in {"空", "empty", "无"}


def _is_auto_excluded_box(box) -> bool:
    status = str(box.get("feedback_status") or "").strip().casefold()
    if status in {"confirmed", "image_label"}:
        return False
    if box.get("auto_excluded") is True:
        return True
    annotation = box.get("false_positive")
    return (
        isinstance(annotation, dict)
        and str(annotation.get("level") or "").strip().casefold() == "high"
        and annotation.get("exclude") is True
    )


def _review_location(observation_id: str):
    decoded = decode_saved_box_id(observation_id)
    if decoded is None:
        raise KeyError(observation_id)
    path = decoded[0]
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError("不支持的媒体格式")
    return decoded


def _read_review_source(observation_id: str, decoded, raw: str):
    from .media_examples import _read_media_frame

    path = decoded[0]
    data = json.loads(raw)
    boxes = data.get("检测框") if isinstance(data, dict) else None
    if boxes is not None and not isinstance(boxes, list):
        raise ValueError("检测记录无效")
    boxes = boxes or []
    # Use the saved geometry and frame even if the stable ID predates an edit.
    target = _locate_raw_box(
        boxes, observation_id, decoded, allow_opaque_legacy=True,
    )
    frame = _read_media_frame(dict(
        source_path=str(path),
        frame_index=target.get("frame_index"),
        timestamp_seconds=target.get("timestamp"),
    ))
    if frame is None or getattr(frame, "ndim", 0) < 2:
        raise ValueError("无法读取审核帧")
    return frame, target, boxes


def _visible_siblings(boxes, target):
    for box in boxes:
        if (isinstance(box, dict) and box is not target and _same_frame(box, target)
                and not _is_marked_empty(box) and not _is_auto_excluded_box(box)):
            yield box


def _focus_crop(rect, width, height):
    """Keep the current box in a wide source-resolution crop for the review pane."""
    x, y, r, b = rect
    box_width = r - x
    box_height = b - y
    fit_height = min(float(height), width / 2.0)
    fraction = max(float(box_height), box_width / 2.0) / fit_height
    zoom = min(5.0, max(1.0, 0.9 / math.sqrt(fraction)))
    crop_width = 2.0 * fit_height / zoom
    crop_height = fit_height / zoom
    pad = max(2.0, max(box_width, box_height) * .12)
    crop_width = max(crop_width, box_width + 2.0 * pad)
    crop_height = max(crop_height, box_height + 2.0 * pad)
    if crop_width > width or crop_height > height:
        return (0, 0, width, height)
    crop_width = min(width, max(1, math.ceil(crop_width)))
    crop_height = min(height, max(1, math.ceil(crop_height)))
    center_x = (x + r) / 2.0
    center_y = (y + b) / 2.0
    left = int(round(center_x - crop_width / 2.0))
    top = int(round(center_y - crop_height / 2.0))
    left = max(0, min(width - crop_width, left))
    top = max(0, min(height - crop_height, top))
    return (left, top, left + crop_width, top + crop_height)


def _render_frame(observation_id: str) -> dict[str, object]:
    import cv2

    decoded = _review_location(observation_id)
    frame, target, boxes = _read_review_source(
        observation_id, decoded, review_json(decoded[0]),
    )
    height, width = frame.shape[:2]
    target_box = _normalized_frame_box(target, width, height)
    if target_box is None:
        raise ValueError("检测框超出画面范围")
    other_boxes = []
    for box in _visible_siblings(boxes, target):
        normalized = _normalized_frame_box(box, width, height)
        if normalized is not None:
            other_boxes.append(normalized)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError("无法编码审核帧")
    return {
        "image_base64": base64.b64encode(encoded.tobytes()).decode("ascii"),
        "width": int(width),
        "height": int(height),
        "boxes": [target_box, *other_boxes],
    }


def _render(observation_id: str, context: bool, focus: bool = False) -> bytes:
    import cv2

    context = bool(context)
    focus = context and bool(focus)
    decoded = _review_location(observation_id)
    path = decoded[0]
    try:
        media_stat = path.stat()
        media_stamp: tuple[int, int] | None = (media_stat.st_mtime_ns, media_stat.st_size)
    except OSError:
        media_stamp = None
    raw = review_json(path)
    # Hash the committed row payload read through SQLite (which sees WAL frames
    # before checkpoint) instead of relying on the main DB file's mtime/size.
    row_digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=16).hexdigest()
    cache_key = (observation_id, context, focus, row_digest, media_stamp)
    if media_stamp is not None:
        cached = _cache_get(cache_key)
        if cached is not None:
            return cached
    frame, target, boxes = _read_review_source(observation_id, decoded, raw)
    height, width = frame.shape[:2]
    rect = _frame_rect(target, width, height)
    if rect is None:
        raise ValueError("检测框超出画面范围")
    if context and focus:
        crop = _focus_crop(rect, width, height)
    elif not context:
        x, y, r, b = rect
        pad = max(2, int(max(r - x, b - y) * .12))
        crop = (
            max(0, x - pad),
            max(0, y - pad),
            min(width, r + pad),
            min(height, b + pad),
        )
    else:
        crop = (0, 0, width, height)
    crop_left, crop_top, crop_right, crop_bottom = crop
    frame = frame[crop_top:crop_bottom, crop_left:crop_right]
    scale = min(1.0, (1600 if context else 320) / max(frame.shape[:2]))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(frame.shape[1] * scale)),
                                   max(1, round(frame.shape[0] * scale))),
                           interpolation=cv2.INTER_AREA)
    if context:
        view_height, view_width = frame.shape[:2]

        def outline(bounds, color, thickness, clamp=False):
            x, y, r, b = [
                round((bounds[0] - crop_left) * scale),
                round((bounds[1] - crop_top) * scale),
                round((bounds[2] - crop_left) * scale),
                round((bounds[3] - crop_top) * scale),
            ]
            if clamp:
                x = max(0, min(view_width - 1, x))
                y = max(0, min(view_height - 1, y))
                r = max(x + 1, min(view_width, r))
                b = max(y + 1, min(view_height, b))
            if focus and (r <= x or b <= y):
                return
            cv2.rectangle(frame, (x, y), (r-1, b-1), (0, 0, 0), thickness + 2)
            cv2.rectangle(frame, (x, y), (r-1, b-1), color, thickness)

        for box in _visible_siblings(boxes, target):
            other = _frame_rect(box, width, height)
            if (other and other[2] > crop_left and other[0] < crop_right
                    and other[3] > crop_top and other[1] < crop_bottom):
                outline(other, (255, 213, 0), 2)
        outline(rect, (0, 215, 255), 4, clamp=focus)
    ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError("无法编码预览图")
    data = encoded.tobytes()
    if media_stamp is not None:
        _cache_put(cache_key, data)
    return data


@router.get("/api/dino/feedback/observations/{observation_id}/review-image")
async def review_image(observation_id: str, context: bool = False, focus: bool = False):
    try:
        async with _loop_semaphore():
            content = await anyio.to_thread.run_sync(_render, observation_id, context, focus)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(404, "检测目标不存在，请刷新") from exc
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(400, f"无法预览当前目标：{exc}") from exc
    return Response(content, media_type="image/jpeg", headers={"Cache-Control": "private, no-store"})


@router.get("/api/dino/feedback/observations/{observation_id}/review-frame")
async def review_frame(observation_id: str):
    try:
        async with _loop_semaphore():
            payload = await anyio.to_thread.run_sync(_render_frame, observation_id)
    except (FileNotFoundError, KeyError) as exc:
        raise HTTPException(404, "检测目标不存在，请刷新") from exc
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(400, f"无法预览当前目标：{exc}") from exc
    return JSONResponse(payload, headers={"Cache-Control": "private, no-store"})
