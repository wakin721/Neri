"""Sample only human-confirmed video boxes, using their recorded frame numbers."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import logging
import math
import os
from pathlib import Path

from system.dinov3.observation_support import _box_bbox
from .semantics import BATCH_REVIEW_SOURCES

logger = logging.getLogger(__name__)


def is_video(path):
    from system.config import SUPPORTED_VIDEO_EXTENSIONS
    return Path(path).suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS


def _frame(value):
    # In particular, do not mistake frame zero for a missing index.
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        return None
    if isinstance(value, str) and not value.isdecimal():
        return None
    try:
        number = int(value)
    except (ValueError, OverflowError):
        return None
    if number < 0 or number > 2**31-1 or (isinstance(value, float) and number != value):
        return None
    return number


def _track(box):
    from .scoped_review import box_track_id
    return box_track_id(box)


def _mode(data):
    if data.get('video_mode') == 'fast':
        return 'fast'
    if data.get('video_mode') == 'all' or data.get('classification_scope') == 'video_track':
        return 'all'
    # Older recordings may predate video_mode. Bound long runs conservatively.
    return 'fast' if 0 < len(data.get('sampled_frames') or []) <= 3 else 'all'


def video_metadata(path, data, box):
    index = _frame(box.get('frame_index'))
    if index is None:
        raise ValueError('视频框缺少有效帧号。')
    track = _track(box)
    clip = hashlib.sha256(os.path.normcase(str(Path(path).resolve())).encode()).hexdigest()
    unit = f'track:{track}' if track else f'frame:{index}'
    return dict(frame_index=index, track_id=track, video_mode=_mode(data),
                sequence=f'video:{clip}:{unit}')


def select_video_boxes(path, data, *, include_clusters=False):
    """Return original box positions. Never extend a manual label to an unreviewed neighbour."""
    from .dinov3_learning import usable_sample_name

    if not is_video(path):
        return []
    tracks = defaultdict(list)
    fast = _mode(data) == 'fast'
    for i, box in enumerate(data.get('检测框') or []):
        if not isinstance(box, dict) or box.get('feedback_status') != 'confirmed':
            continue
        source = box.get('label_source')
        if source in BATCH_REVIEW_SOURCES:
            if not include_clusters:
                continue
        elif source != 'box_annotation' or box.get('learning_eligible') is False:
            continue
        if box.get('learning_excluded') or box.get('false_positive'):
            continue
        name = str(box.get('物种') or '').strip()
        if not usable_sample_name(name):
            continue
        index = _frame(box.get('frame_index'))
        rect = _box_bbox(box)
        if (index is None or len(rect) != 4 or not all(map(math.isfinite, rect))
                or rect[2] <= rect[0] or rect[3] <= rect[1]):
            continue
        tracks[_track(box), name].append((index, i))

    selected = []
    for (track, _name), points in tracks.items():
        # Without a track ID there is no evidence that these targets are one animal.
        if fast or not track:
            selected.extend(i for _, i in points)
            continue
        # At most one observation per track and frame. Choose the confirmed
        # frame nearest the temporal midpoint, not an interpolated box.
        unique = {}
        for frame, i in points:
            unique.setdefault(frame, i)
        frames = sorted(unique)
        if len(frames) > 3:
            mid = min(frames[1:-1], key=lambda f: abs(2*f - frames[0] - frames[-1]))
            frames = [frames[0], mid, frames[-1]]
        selected.extend(unique[frame] for frame in frames)
    return [(i, data['检测框'][i]) for i in sorted(selected)]


def read_frame(path, frame_index):
    """Return the exact BGR frame or fail the sample, not the human annotation."""
    import cv2
    from .video_frames import _open_video

    index = _frame(frame_index)
    if index is None:
        raise ValueError('视频帧号无效。')
    cap = _open_video(Path(path), 2)
    try:
        if not cap.isOpened():
            raise ValueError(f'无法打开视频：{Path(path).name}')
        if index:
            try:
                if cap.set(cv2.CAP_PROP_POS_FRAMES, index):
                    ok, image = cap.read()
                    if ok and image is not None and abs(cap.get(cv2.CAP_PROP_POS_FRAMES)-(index+1)) < .5:
                        return image
            except cv2.error:
                pass
            cap.release()
            cap = _open_video(Path(path), 2)
            for _ in range(index):
                if not cap.grab():
                    raise ValueError(f'视频缺少第 {index} 帧。')
        ok, image = cap.read()
        if not ok or image is None:
            raise ValueError(f'无法解码第 {index} 帧。')
        return image
    finally:
        cap.release()


def track_feedback(path, detection, tracks, existing):
    """Rebalance confirmed frames only on the edited tracks, including earlier representatives."""
    boxes = [
        box for box in detection.get('检测框', []) if isinstance(box, dict)
        and _track(box) in tracks and box.get('observation_id')
        and (box.get('label_source') not in BATCH_REVIEW_SOURCES
             or box.get('learning_eligible') is True or box['observation_id'] in existing)
    ]
    selected = {box['observation_id']: box for _, box in
                select_video_boxes(path, dict(detection, 检测框=boxes), include_clusters=True)}
    entries = []
    for obs, data in existing.items():
        if data.get('species') and data.get('track_id') in tracks and obs not in selected:
            entries.append((path, dict(observation_id=obs, 边界框=data['bbox'], 物种=data['species']),
                            'unverified', None))
    for obs, box in selected.items():
        if box.get('label_source') in BATCH_REVIEW_SOURCES:
            # Imported labels can predate automatic admission of batch decisions.
            if existing.get(obs, {}).get('species') == box.get('物种'):
                continue
            box = dict(box, learning_eligible=True)
        entries.append((path, box, 'update', video_metadata(path, detection, box)))
    return selected, entries


def stage_review(model_path, root, path, detection, target, action, operation):
    """Synchronize just the edited track, after the detection DB has committed."""
    from . import dinov3_learning as learning
    from system.dinov3.runtime import read_manifest

    if action == 'keep':
        return None
    try:
        payload = read_manifest(model_path) if model_path else None
        if not learning._candidate_mode(payload):
            if action in ('correct','update'):
                return '视频校验已保存。当前模型不支持视频样本学习。'
            return None
        track = _track(target)
        key = learning._candidate_key(payload)
        with learning._write_lock() as conn:
            learning.prepare_shared_learning(model_path, payload, connection=conn)
            previous = conn.execute(
                "SELECT observation,data FROM samples WHERE model=? AND json_extract(data,'$.file_path')=?",
                (key, str(path))).fetchall()
            existing = {row['observation']: json.loads(row['data']) for row in previous}
            selected, entries = track_feedback(path, detection, {track}, existing)
            for _, box, queue_action, metadata in entries:
                learning.stage_feedback(model_path, root, path, box, queue_action, operation,
                                        connection=conn, video=metadata)
        learning.schedule_learning(model_path)
        if action in ('correct','update') and target['observation_id'] not in selected:
            if _frame(target.get('frame_index')) is None:
                return '视频校验已保存。该框缺少有效帧号，未加入学习。'
            if not any(b.get('物种') == target.get('物种') for b in selected.values()):
                return '视频校验已保存。该框不满足学习条件。'
    except Exception:
        logger.exception('Video annotation saved but learning could not be queued')
        return '视频校验已保存。本次学习未排入队列，可从历史样本重新导入。'
    return None
