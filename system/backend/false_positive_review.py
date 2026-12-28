"""Review immutable camera-local proposals and commit only explicitly selected boxes."""
from __future__ import annotations

from collections import defaultdict
from contextlib import closing, nullcontext
from dataclasses import dataclass
from hashlib import sha256
import math
import json
import logging
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Lock
import time
from typing import TYPE_CHECKING
from uuid import uuid4

from system.detection_db import get_db_path
from system.dinov3.observation_support import (
    _box_bbox, _box_observation_ids, _confirmed_empty_feedback, _locate_raw_box,
    _same_geometry, _sync_empty_training_contribution, decode_saved_box_id,
    is_dinov3_box_mapping, make_dinov3_observation_id, make_local_box_id,
)
from . import dinov3_learning as learning
from .dino_feedback_service import _path_identity, _recompute_detection_summary
from .false_positive import _is_manual, _load
from .false_positive_match import (
    _MatchContext,
    _is_video,
    _manual_box,
    _manual_whole_image,
    find_candidates,
)
from . import false_positive_index as index_storage
from .false_positive_index import camera_index, media_stamps
from . import duplicate_recommender

if TYPE_CHECKING:
    from .dino_feedback_api import FixedReviewRequest

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Proposal:
    created: float
    camera: Path
    root: Path
    model: str | None
    burst_id: str | None
    # The client can select proposed IDs, never submit arbitrary paths or boxes.
    entries: dict[str, tuple[Path, int, str]]
    frames: TemporaryDirectory | None
    # Fixed-background review exposes only representatives to the client.
    # Expansion always uses this immutable server-side snapshot.
    linked: dict[str, tuple[str, ...]] | None = None
    track_review: bool = False
    refinement: FixedReviewRequest | None = None
    photos_only: bool = False
    # A combined proposal owns both sets of previews and retains the origin
    # of every added member for fixed-background feedback on commit.
    extra_frames: TemporaryDirectory | None = None
    fixed_ids: frozenset[str] = frozenset()


_proposals: dict[str, Proposal] = {}
_lock = Lock()


def _learning_model(model):
    if model is None:
        return None
    value = str(model)
    return value.strip() or None


def _camera_db(directory):
    db = Path(get_db_path(str(directory)))
    if not db.is_file() or db.resolve().parent != directory or db.is_symlink():
        raise ValueError("当前机位没有可写的本地识别记录")
    return db


def _fingerprint(path, raw, validated, stamp=None):
    if stamp is None:
        stat = path.stat()
        stamp = stat.st_size, stat.st_mtime_ns
    return sha256(f"{stamp[0]}/{stamp[1]}/{validated}/{raw}".encode()).hexdigest()


def _read_camera(directory, allowed, *, stamps=None, check=None, progress=None, project=None,
                 projection_cache=None,
                 keep_revisions=False,
                 phase="读取机位标注", start=.02, end=.08):
    records, revisions, validated = {}, {}, set()
    db = _camera_db(directory)
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as conn:
        query = ("SELECT d.image_filename,d.detection_json,v.is_validated FROM detections d "
                 "LEFT JOIN validation v ON v.image_filename=d.image_filename")
        def rows():
            if not allowed:
                yield from conn.execute(query)
                return
            names = [path.name for path in allowed]
            for start in range(0, len(names), 500):
                chunk = names[start:start + 500]
                sql = query + " WHERE d.image_filename IN (" + ",".join("?" for _ in chunk) + ")"
                yield from conn.execute(sql, chunk)

        count = len(allowed) if allowed else conn.execute("SELECT count(*) FROM detections").fetchone()[0]
        for name, raw, flag in index_storage._with_progress(
                rows(), count, check, progress, phase, start, end):
            if not name or Path(name).name != name:
                continue
            path = directory / name
            if allowed and path not in allowed:
                continue
            if stamps is not None:
                if path not in stamps:
                    continue
            elif not path.is_file() or path.is_symlink():
                continue
            if projection_cache is not None:
                # The revision covers the entire source JSON, validation flag
                # and media stamp. Even hot reads must verify it before reuse.
                revision = _fingerprint(path, raw, flag, stamps[path])
                cached = projection_cache.get(path, revision)
                if cached is not None:
                    records[path], manual = cached
                    revisions[path] = revision
                    if flag or manual:
                        validated.add(path)
                    continue
            data = json.loads(raw)
            if not isinstance(data, dict) or not data.get("检测框"):
                continue
            if projection_cache is not None:
                revisions[path] = revision
            elif project is None or keep_revisions:
                revisions[path] = _fingerprint(path, raw, flag, stamps[path] if stamps is not None else None)
            records[path] = data if project is None else project(path, data)
            manual = bool(flag or _is_manual(data))
            if manual:
                validated.add(path)
            if projection_cache is not None:
                projection_cache.put(path, revision, records[path], manual)
    return records, revisions, validated


def _video_preview(path, index, folder, position):
    """Keep the exact reviewed frame local for the lifetime of the proposal."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened() or index < 0:
            return None
        if index and not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
            return None
        ok, frame = capture.read()
        if not ok:
            return None
        ok, jpeg = cv2.imencode(".jpg", frame)
        if not ok:
            return None
        output = Path(folder.name) / f"{position}.jpg"
        output.write_bytes(jpeg.tobytes())
        return str(output)
    finally:
        capture.release()


def _changed_file_names(directory, changed_paths):
    names = set()
    for raw in changed_paths or ():
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = directory / path
        try:
            path = path.resolve()
        except OSError:
            continue
        if path.parent == directory:
            names.add(path.name)
    return names


def _capture_source_rows(index, directory, db, check, stamps=None, report=None):
    if stamps is None:
        stamps = media_stamps(directory, check)
    for _ in range(4):
        check()
        before = index_storage._database_stamp(db)
        rows = index_storage.read_db_rows(db, check=check, report=report)
        after = index_storage._database_stamp(db)
        if before != after:
            continue
        signature = index.signature(db, stamps)
        if index_storage._database_stamp(db) != after:
            continue
        index.stamps = stamps
        return rows, signature
    raise ValueError("机位标注在读取索引期间发生变化，请重试")


def _verify_source(index, directory, db, signature, check):
    def verify():
        check()
        fresh = index.signature(db, media_stamps(directory, check))
        if fresh != signature:
            raise index_storage.IndexConflict("机位在更新索引期间发生变化")
    return verify


def _full_index_rebuild(index, directory, rows, signature, check, report, prepare, verify):
    current_names = {name for name in rows if directory / name in index.stamps}
    check()
    records, validated = index_storage.project_database_rows(
        directory, rows, current_names, check=check, report=report,
    )
    check()
    manifest = {}
    for name in current_names:
        path = directory / name
        extent_x, extent_y = index_storage.record_extent(records.get(path))
        manifest[path] = (rows[name][2], extent_x, extent_y)

    def run_prepare():
        if prepare is not None:
            prepare(records, validated)

    report_fn = report or (lambda *_: None)
    index.build(
        records, validated, signature, check, report_fn,
        manifest=manifest, prepare=run_prepare if prepare is not None else None,
        verify=verify,
    )


def _sync_camera_index(index, directory, db, *, check, report=None, changed_names=None,
                       prepare=None, attempts=4, rows=None, stamps=None, db_stamp=None,
                       inventory=None):
    changed_names = set(changed_names or ())
    report_fn = report or (lambda *_: None)
    using_snapshot = rows is not None and stamps is not None and db_stamp is not None
    last_conflict = None
    for _ in range(attempts):
        check()
        if using_snapshot and index_storage.database_stamp(db) != db_stamp:
            using_snapshot = False
        if using_snapshot:
            index.stamps = dict(stamps)
            signature = index.signature(db, index.stamps, db_stamp)
            ready = index.load(signature)
            if ready and not changed_names:
                return signature, False
            source_rows = rows

            def verify():
                check()
                if index_storage.database_stamp(db) != db_stamp:
                    raise index_storage.IndexConflict("机位标注已变化，预读快照已过期")
        else:
            index.stamps = media_stamps(directory, check, report=report, inventory=inventory)
            signature = index.signature(db)
            ready = index.load(signature)
            if ready and not changed_names:
                return signature, False
            source_rows, snapshot_signature = _capture_source_rows(
                index, directory, db, check, index.stamps, report=report,
            )
            if snapshot_signature != signature:
                signature = snapshot_signature
                ready = index.load(signature)
                if ready and not changed_names:
                    return signature, False
            verify = _verify_source(index, directory, db, signature, check)

        if not index.schema_ready or index.published_signature is None or index.published_extent is None:
            try:
                _full_index_rebuild(
                    index, directory, source_rows, signature, check, report_fn, prepare, verify,
                )
                return signature, True
            except index_storage.IndexConflict as exc:
                last_conflict = exc
                continue

        stored = index.manifest()
        current_names = {name for name in source_rows if directory / name in index.stamps}
        removed = set(stored) - current_names
        dirty_names = set()
        for name in current_names:
            path = directory / name
            stamp = index.stamps[path]
            digest = source_rows[name][2]
            old = stored.get(name)
            if old is None or (old[0], old[1], old[2]) != (stamp[0], stamp[1], digest):
                dirty_names.add(name)

        if not dirty_names and not removed:
            if ready:
                return signature, False
            try:
                index.update(
                    {}, set(), set(), set(), {}, signature,
                    index.published_signature, index.published_extent,
                    index.published_extent, check, report_fn, verify=verify,
                )
                return signature, False
            except index_storage.IndexConflict as exc:
                last_conflict = exc
                continue

        dirty_paths = {directory / name for name in dirty_names}
        records, validated = index_storage.project_database_rows(
            directory, source_rows, dirty_names, check=check, report=report,
        )
        max_x = max_y = 1.0
        entries = {}
        for name in current_names:
            path = directory / name
            if name in dirty_names:
                extent_x, extent_y = index_storage.record_extent(records.get(path))
                entries[path] = (source_rows[name][2], extent_x, extent_y)
            else:
                _, _, _, extent_x, extent_y = stored[name]
            max_x = max(max_x, extent_x)
            max_y = max(max_y, extent_y)
        new_extent = (max_x, max_y)
        if new_extent != index.published_extent:
            try:
                _full_index_rebuild(
                    index, directory, source_rows, signature, check, report_fn, prepare, verify,
                )
                return signature, True
            except index_storage.IndexConflict as exc:
                last_conflict = exc
                continue

        dirty_records = {path: data for path, data in records.items() if path in dirty_paths}
        dirty_validated = {path for path in validated if path in dirty_paths}

        def run_prepare():
            if prepare is not None:
                prepare(dirty_records, dirty_validated)

        try:
            index.update(
                dirty_records, dirty_validated, dirty_paths, removed, entries,
                signature, index.published_signature, index.published_extent,
                new_extent, check, report_fn,
                prepare=run_prepare if prepare is not None else None,
                verify=verify,
            )
            return signature, bool(dirty_paths or removed)
        except index_storage.IndexConflict as exc:
            last_conflict = exc
    raise last_conflict or index_storage.IndexConflict("Camera index could not be synchronized")


def _indexed_camera(index, directory, seed_path, request, check, report, inventory=None, *,
                    seed_files=()):
    db = _camera_db(directory)
    for _ in range(3):
        signature, changed = _sync_camera_index(
            index, directory, db, check=check, report=report, inventory=inventory,
        )
        index.conn.execute("BEGIN")
        try:
            row = index.conn.execute(
                "SELECT m.signature,s.version,s.complete FROM metadata m "
                "JOIN index_state s ON s.id=1 WHERE m.id=1"
            ).fetchone()
            if (not row or row[0] != signature or int(row[1]) != index_storage._VERSION
                    or int(row[2]) != 1):
                index.conn.rollback()
                continue
            records, revisions, validated = _read_camera(
                directory, {seed_path}, stamps=index.stamps, check=check,
            )
            check()
            seed = _validate_seed(request, seed_path, records, validated)
            context = _MatchContext(records)
            index.configure(context)
            seed_geom = context.geometry(context.ref(seed_path, records[seed_path], seed[1]))
            hits = index.camera_candidates(seed_geom, check)
            index.conn.commit()
        except Exception:
            index.conn.rollback()
            raise
        records, revisions, validated = _read_camera(
            directory, set(hits).union(seed_files, {seed_path}), stamps=index.stamps, check=check, progress=report,
            phase="读取候选文件", start=.40 if changed else .10, end=.45,
        )
        context = _MatchContext(records)
        index.configure(context)
        if signature != index.signature(db, media_stamps(directory, check)):
            raise ValueError("查询期间机位标注发生变化，请重新查找")
        return records, revisions, validated, context, hits
    raise ValueError("空间索引更新频繁，请重新查找")


def refresh_camera_index(directory: Path, changed_paths: set[Path], *, rows=None,
                         stamps=None, db_stamp=None, index_cache=None):
    """Return the committed generation, or None if an unindexed read is needed."""
    directory = Path(directory).expanduser().resolve()
    try:
        if not directory.is_dir():
            return
        changed_names = _changed_file_names(directory, changed_paths)
        db = _camera_db(directory)
        snapshot_ok = rows is not None and stamps is not None and db_stamp is not None
        if not snapshot_ok:
            if not index_storage.index_path(directory).is_file():
                return
            rows = stamps = db_stamp = None
            db_stamp = index_storage.database_stamp(db)
            stamps = media_stamps(directory, lambda: None)
            if index_storage.database_stamp(db) != db_stamp:
                return
            rows = index_storage.read_db_rows(db)
        if index_storage.database_stamp(db) != db_stamp:
            return
        with (nullcontext(index_cache) if index_cache is not None else camera_index(directory)) as index:
            if index is None:
                return
            if (not snapshot_ok
                    and not index.conn.execute("SELECT 1 FROM metadata WHERE id=1").fetchone()):
                return
            signature, _ = _sync_camera_index(
                index, directory, db, check=lambda: None, changed_names=changed_names,
                rows=rows, stamps=stamps, db_stamp=db_stamp,
            )
            return signature
    except (OSError, sqlite3.Error, ValueError, index_storage.IndexConflict):
        log.warning("Could not refresh camera review index for %s", directory, exc_info=True)


def _validate_seed(request, seed_path, records, validated):
    from .annotation_review import review_issue
    if review_issue(seed_path, records.get(seed_path, {}), seed_path in validated):
        raise ValueError("此文件有标注冲突或疑似误标，请先核对标注再使用联动标空")
    boxes = records.get(seed_path, {}).get("检测框") or []
    obs = request.observation_id
    decoded = decode_saved_box_id(obs)
    if decoded and _path_identity(decoded[0]) != _path_identity(seed_path):
        raise ValueError("目标框与照片不匹配")
    box = _locate_raw_box(boxes, obs, decoded)
    if (seed_path in validated or box.get("feedback_status") in {"confirmed", "image_label"}
            or box.get("物种") == "空"):
        raise ValueError("目标已人工标注，请勿联动覆盖")
    if len(request.bbox) != 4 or len(_box_bbox(box)) != 4 or not _same_geometry(
        request.bbox, _box_bbox(box), normalized=True, width=None, height=None,
    ):
        raise ValueError("目标位置已改变，请刷新")
    return seed_path, next(i for i, b in enumerate(boxes) if b is box)


def _companion_boxes(record, index):
    boxes = record["检测框"]
    target = boxes[index]
    frame = target.get("frame_index")
    others = []
    for i, box in enumerate(boxes):
        if i == index or not isinstance(box, dict) or box.get("frame_index") != frame:
            continue
        if frame is None and box.get("timestamp") != target.get("timestamp"):
            continue
        species = box.get("物种") or box.get("species") or "未知"
        bbox = _box_bbox(box)
        if (str(species).strip().casefold() in ("空", "empty") or len(bbox) != 4
                or not all(map(math.isfinite, bbox)) or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
            continue
        marker = box.get("false_positive") or {}
        others.append(dict(bbox=bbox, species=species, auto_excluded=marker.get("exclude") is True))
    return others


def _observation_identifier(path, index, box, record, *, seed, seed_id):
    if (path, index) == seed:
        return seed_id
    identifiers = _box_observation_ids(box)
    if identifiers:
        return identifiers[0]
    coordinates = _box_bbox(box)
    make_identifier = (
        make_dinov3_observation_id
        if is_dinov3_box_mapping(box, record)
        else make_local_box_id
    )
    return make_identifier(path, index, coordinates)


def _track_only_box(records, members):
    for path, index in members:
        others = _companion_boxes(records[path], index)
        if not any(not other["auto_excluded"] for other in others):
            return True
    return False


def _matched_track_items(matches, seed, records, validated, photos_only):
    from .fixed_background import group_key

    items = []
    for match in matches:
        path = Path(match["path"])
        index = int(match["index"])
        record = records.get(path)
        if not isinstance(record, dict):
            continue
        boxes = record.get("检测框")
        if not isinstance(boxes, list) or not 0 <= index < len(boxes):
            continue
        box = boxes[index]
        if not isinstance(box, dict):
            continue
        is_seed = (path, index) == seed
        if not is_seed and photos_only and photos_only() and _is_video(path, record):
            continue
        if not is_seed and (
            path in validated
            or box.get("false_positive_protected")
            or box.get("feedback_status") in {"confirmed", "image_label"}
        ):
            continue
        if len(_box_bbox(box)) != 4 or box.get("物种") == "空":
            continue
        key = group_key(path, index, box, record=record)
        if not isinstance(key, tuple) or not key:
            continue
        items.append(
            {
                "path": path,
                "index": index,
                "match": match,
                "key": key,
                "seed": is_seed,
            }
        )
    return items


def _wanted_track_keys(matched_items):
    return {
        item["key"]
        for item in matched_items
        if item["key"][0] != "single"
    }


def _indexed_track_names(index, matched_items, wanted_keys):
    if index is None or not getattr(index, "fixed_ready", False):
        raise index_storage.IndexConflict("Fixed track index is not ready")
    encode = getattr(index_storage, "_fixed_group_text", None)
    if encode is None:
        raise index_storage.IndexConflict("Fixed track index encoder is unavailable")
    text_by_key = {key: encode(key) for key in wanted_keys}

    matched_names = sorted(
        {
            item["path"].name
            for item in matched_items
            if item["key"] in wanted_keys
        }
    )
    known_rows = {}
    for start in range(0, len(matched_names), 400):
        chunk = matched_names[start:start + 400]
        placeholders = ",".join("?" for _ in chunk)
        for name, index_value, text, single in index.conn.execute(
            "SELECT name,idx,group_key,single FROM fixed_boxes "
            f"WHERE name IN ({placeholders})",
            chunk,
        ):
            known_rows[(str(name), int(index_value))] = (str(text), int(single))
    for item in matched_items:
        key = item["key"]
        if key not in wanted_keys:
            continue
        actual = known_rows.get((item["path"].name, int(item["index"])))
        if actual is None or actual[0] != text_by_key[key] or actual[1]:
            raise index_storage.IndexConflict("Fixed track index is stale")

    encoded = sorted(set(text_by_key.values()))
    found = defaultdict(set)
    for start in range(0, len(encoded), 400):
        chunk = encoded[start:start + 400]
        placeholders = ",".join("?" for _ in chunk)
        for text, name in index.conn.execute(
            "SELECT DISTINCT group_key,name FROM fixed_boxes "
            f"WHERE group_key IN ({placeholders})",
            chunk,
        ):
            found[str(text)].add(str(name))
    expected = {}
    for key, text in text_by_key.items():
        names = found.get(text)
        if not names:
            raise index_storage.IndexConflict("Fixed track index has no members")
        expected[key] = frozenset(names)
    return expected


def _overlay_indexed_track_records(
    directory,
    index,
    records,
    revisions,
    validated,
    expected_names,
    check,
    report,
):
    from .fixed_background import _track_id, group_key

    known_names = {path.name for path in records}
    expected_all = set().union(*expected_names.values())
    needed = {name for name in expected_all if name not in known_names}
    merged_records = dict(records)
    merged_revisions = dict(revisions)
    merged_validated = set(validated)
    if needed:
        stamps = getattr(index, "stamps", None)
        if not isinstance(stamps, dict) or not stamps:
            raise index_storage.IndexConflict("Fixed track index stamps are unavailable")
        extra_records, extra_revisions, extra_validated = _read_camera(
            directory,
            {directory / name for name in needed},
            stamps=stamps,
            check=check,
            progress=report,
            keep_revisions=True,
            phase="补读轨迹文件",
            start=.90,
            end=.94,
        )
        if {path.name for path in extra_records} != needed:
            raise index_storage.IndexConflict("Track member files are incomplete")
        for path, revision in extra_revisions.items():
            existing = merged_revisions.get(path)
            if existing is not None and existing != revision:
                raise index_storage.IndexConflict("Track member revision changed")
        merged_records.update(extra_records)
        merged_revisions.update(extra_revisions)
        merged_validated.update(extra_validated)

    observed = defaultdict(set)
    track_members = defaultdict(list)
    # Both reliable photo and video keys end in the track id. Reject
    # unrelated tracks cheaply, but never join on a local id alone.
    wanted_ids = {key[-1] for key in expected_names}
    for path, record in merged_records.items():
        if check:
            check()
        boxes = record.get("检测框") if isinstance(record, dict) else None
        if not isinstance(boxes, list):
            continue
        for index_value, box in enumerate(boxes):
            if not isinstance(box, dict) or _track_id(box) not in wanted_ids:
                continue
            key = group_key(path, index_value, box, record=record)
            if key in expected_names:
                observed[key].add(path.name)
                track_members[path].append((index_value, key))
    for key, expected in expected_names.items():
        if frozenset(observed.get(key, ())) != expected:
            raise index_storage.IndexConflict(
                "Fixed track index group membership does not match camera records"
            )
    return merged_records, merged_revisions, merged_validated, track_members


def _new_track_box_allowed(path, box, record, photos_only):
    from . import scoped_review as policy

    if not isinstance(box, dict):
        return False
    if photos_only and photos_only() and _is_video(path, record):
        return False
    if _manual_box(box) or not policy._is_complete_eligible(box):
        return False
    species = policy._box_species(box).strip().casefold()
    return bool(species) and species not in {"空", "empty", "无"}


def _build_track_units(matched_items, seed, records, validated, photos_only, *,
                       check=None, track_members=None):
    from .annotation_review import review_issue, review_snapshot
    from .fixed_background import group_key
    from . import scoped_review as policy

    wanted = _wanted_track_keys(matched_items)
    if not wanted:
        return None
    matched_refs = {(item["path"], item["index"]) for item in matched_items}
    history = review_snapshot()
    record_safe = {}

    def record_allows_new_members(path, record):
        if path not in record_safe:
            if not isinstance(record, dict):
                record_safe[path] = False
            else:
                status = str(record.get("feedback_status") or "").strip().casefold()
                source = str(record.get("label_source") or "").strip().casefold()
                record_safe[path] = (
                    isinstance(record.get("检测框"), list)
                    and path not in validated
                    and not record.get("annotation_review")
                    and not record.get("sequence_pending")
                    and not record.get("error")
                    and record.get("false_positive_protected") is not True
                    and record.get("learning_excluded") is not True
                    and status not in {"confirmed", "image_label"}
                    and source not in {"image_annotation", "manual", "human"}
                    and not _manual_whole_image(record)
                    and review_issue(path, record, False, history=history) is None
                )
        return record_safe[path]

    members_by_key = defaultdict(list)
    # The indexed path has already verified every member against the
    # original records. Reuse those keys only within this same snapshot.
    paths = records if track_members is None else track_members
    for path in paths:
        record = records[path]
        if check:
            check()
        boxes = record.get("检测框") if isinstance(record, dict) else None
        if not isinstance(boxes, list):
            continue
        keyed = track_members[path] if track_members is not None else (
            (i, group_key(path, i, box, record=record))
            for i, box in enumerate(boxes) if isinstance(box, dict)
        )
        for index, key in keyed:
            if key not in wanted:
                continue
            box = boxes[index]
            ref = (path, index)
            if ref in matched_refs:
                if not (ref == seed) and photos_only and photos_only() and _is_video(path, record):
                    continue
                members_by_key[key].append(ref)
                continue
            if not record_allows_new_members(path, record):
                continue
            if not _new_track_box_allowed(path, box, record, photos_only):
                continue
            members_by_key[key].append(ref)

    for key, members in list(members_by_key.items()):
        members_by_key[key] = sorted(
            set(members),
            key=lambda item: (str(item[0]).casefold(), str(item[0]), item[1]),
        )

    eligible_items = []
    for item in matched_items:
        path = item["path"]
        ref = (path, item["index"])
        if not item["seed"] and photos_only and photos_only() and _is_video(path, records[path]):
            continue
        key = item["key"]
        if key[0] != "single" and ref not in members_by_key.get(key, ()):
            continue
        eligible_items.append(item)

    items_by_key = defaultdict(list)
    for item in eligible_items:
        if item["key"][0] != "single":
            items_by_key[item["key"]].append(item)
    active_keys = {
        key
        for key, members in members_by_key.items()
        if len(members) > 1 and items_by_key.get(key)
    }
    if not active_keys:
        return None

    representatives = {
        key: next((item for item in items_by_key[key] if item["seed"]), items_by_key[key][0])
        for key in active_keys
    }
    units = []
    emitted = set()
    for item in eligible_items:
        key = item["key"]
        if key in active_keys:
            if key in emitted or representatives[key] is not item:
                continue
            emitted.add(key)
            members = members_by_key[key]
        else:
            members = [(item["path"], item["index"])]
        box = records[item["path"]]["检测框"][item["index"]]
        track_id = policy.box_track_id(box) or None
        units.append(
            (
                item["path"],
                item["index"],
                item["match"],
                item["seed"],
                track_id,
                tuple(members),
            )
        )
    return units


def _explicit_camera_track(request, locations, seed, records, validated, check):
    """Validate the clicked members using the same guards as deep review."""
    from .annotation_review import review_snapshot
    from .fixed_background import group_key
    from .fixed_review import _group_seeds, _unsafe_record

    history = review_snapshot()
    blocked = set(validated)
    for path in {location[0] for location in locations.values()}:
        check()
        if path not in records or _unsafe_record(path, records[path], history):
            blocked.add(path)
    groups, members = _group_seeds(request, records, blocked, locations, check)
    if members.get(seed) != request.observation_id:
        raise ValueError("当前框不在所选轨迹中，请刷新后重试")
    keys = set()
    for group in groups:
        path, index = group[0]
        keys.add(group_key(path, index, records[path]["检测框"][index], record=records[path]))
    return members, keys


def _refinement_request(root, candidates, entries, linked, records):
    from .dino_feedback_api import FixedReviewRequest, FixedReviewSeed
    from .scoped_review import _box_species, _is_animal, box_track_id

    anchor = next((c["observation_id"] for c in candidates if c["seed"]), None)
    if not anchor:
        return None
    members = linked[anchor] if linked else (anchor,)
    if len(members) > 10000:
        return None
    seeds = []
    for identifier in members:
        path, index, _ = entries[identifier]
        box = records[path]["检测框"][index]
        if not _is_animal(box) or _manual_box(box):
            return None
        seeds.append(FixedReviewSeed(
            observation_id=identifier, bbox=_box_bbox(box),
            species=_box_species(box), track_id=box_track_id(box) or None,
        ))
    return FixedReviewRequest(input_path=str(root), scope="fixed", seeds=seeds)


def preview_review(request, *, progress=None, cancelled=None, photos_only=None, inventory=None):
    def check():
        if cancelled and cancelled():
            from .false_positive_jobs import SearchCancelled
            raise SearchCancelled()

    last_fraction = 0.

    def report(phase, done, total, fraction, *extra):
        nonlocal last_fraction
        if progress:
            # Index changes may trigger a retry or a fallback to a direct scan.
            last_fraction = max(last_fraction, fraction)
            progress(phase, done, total, last_fraction, *extra)

    check()
    if request.scope == "refine":
        from .fixed_review import preview_fixed
        with _lock:
            base = _proposals.get(request.review_id)
        if not base or not base.refinement or time.monotonic() - base.created > 1800:
            raise ValueError("快速复核已结束，请重新查找相似框")
        return preview_fixed(
            base.refinement, check, report, (lambda: True) if base.photos_only else photos_only,
            inventory, extend=(request.review_id, base),
        )
    if request.scope == "fixed":
        from .fixed_review import preview_fixed
        return preview_fixed(request, check, report, photos_only, inventory)
    seed_path = Path(request.file_path).expanduser().resolve()
    directory = seed_path.parent
    root = Path(request.input_path).expanduser().resolve()
    if not root.is_dir() or not seed_path.is_relative_to(root):
        raise ValueError("目标不在当前目录")
    burst = request.scope == "burst"
    allowed = {Path(p).expanduser().resolve() for p in request.burst_paths} if burst else set()
    if burst and (seed_path not in allowed or any(p.parent != directory for p in allowed)):
        raise ValueError("连拍组需包含当前照片且属于同一机位")
    obs = request.observation_id
    settings = _load(directory)["settings"]
    track_requested = bool(getattr(request, "track_review", False))
    locations = {}
    explicit_members = {}
    seed_keys = set()
    if getattr(request, "seeds", None) is not None:
        from .fixed_review import _seed_locations
        if burst or not track_requested:
            raise ValueError("指定轨迹成员仅适用于同机位轨迹复核")
        camera, locations = _seed_locations(request, root)
        if camera != directory or obs not in locations:
            raise ValueError("当前框不在所选机位轨迹中，请刷新后重试")
    track_matches = []
    track_scope_ready = False
    track_scope_fallback = False
    track_members = None
    with (nullcontext(None) if burst else camera_index(directory)) as index:
        indexed = None
        if index is not None:
            try:
                indexed = _indexed_camera(
                    index, directory, seed_path, request, check, report, inventory,
                    seed_files={location[0] for location in locations.values()},
                )
            except (sqlite3.Error, index_storage.IndexConflict):
                index.conn.rollback()
                log.warning("Index unavailable; retrying direct camera scan", exc_info=True)
        if indexed is None:
            stamps = None
            if not burst and (progress or inventory):
                stamps = media_stamps(directory, check, report=report, inventory=inventory)
            records, revisions, validated = _read_camera(
                directory, allowed, stamps=stamps, check=check, progress=report,
            )
            context = hits = None
        else:
            records, revisions, validated, context, hits = indexed
        check()
        seed = _validate_seed(request, seed_path, records, validated)
        if locations:
            explicit_members, seed_keys = _explicit_camera_track(
                request, locations, seed, records, validated, check,
            )
        matches = find_candidates(records, seed, burst=burst, settings=settings, validated=validated,
                                  context=context, candidates=hits, progress=report, check=check,
                                  photos_only=photos_only)
        if track_requested:
            track_matches = _matched_track_items(matches, seed, records, validated, photos_only)
            if explicit_members:
                # Never auto-expand the clicked track. Other hits still use
                # the ordinary camera index and reliable-track expansion.
                track_matches = [item for item in track_matches if item["key"] not in seed_keys]
                matches = [item["match"] for item in track_matches]
            wanted_keys = _wanted_track_keys(track_matches)
            if wanted_keys:
                if index is not None and indexed is not None:
                    try:
                        expected_names = _indexed_track_names(index, track_matches, wanted_keys)
                        records, revisions, validated, track_members = _overlay_indexed_track_records(
                            directory,
                            index,
                            records,
                            revisions,
                            validated,
                            expected_names,
                            check,
                            report,
                        )
                        track_scope_ready = True
                    except (
                        sqlite3.Error,
                        index_storage.IndexConflict,
                        KeyError,
                        OSError,
                        TypeError,
                        ValueError,
                    ):
                        log.debug(
                            "Track index expansion failed; falling back to full camera read",
                            exc_info=True,
                        )
                        track_scope_fallback = True
                else:
                    track_scope_ready = True
    check()
    if track_requested and track_scope_fallback:
        full_records, full_revisions, full_validated = _read_camera(
            directory,
            set(),
            check=check,
            progress=report,
            keep_revisions=True,
            phase="扩展可靠轨迹",
            start=.90,
            end=.94,
        )
        if any(full_revisions.get(path) != revision for path, revision in revisions.items()):
            raise ValueError("候选文件或标注已改变，请重新查找")
        records, revisions, validated = full_records, full_revisions, full_validated
        track_scope_ready = True
    track_units = None
    if track_requested and track_scope_ready and _wanted_track_keys(track_matches):
        track_units = _build_track_units(
            track_matches,
            seed,
            records,
            validated,
            photos_only=photos_only,
            check=check,
            track_members=track_members,
        )
    track_active = track_units is not None or bool(explicit_members)
    units = track_units if track_units is not None else []
    if track_units is None:
        for match in matches:
            ref = Path(match["path"]), int(match["index"])
            units.append((*ref, match, ref == seed, None, (ref,) if track_active else None))
    if explicit_members:
        from .scoped_review import box_track_id
        seed_box = records[seed_path]["检测框"][seed[1]]
        units.insert(0, (*seed, {"score": 1., "reason": "已选误检样本"}, True,
                         box_track_id(seed_box) or None, tuple(explicit_members)))
    candidates, entries = [], {}
    linked = {} if track_active else None
    frames = None
    with closing(learning._connect()) as recommendation_connection:
        recommendation_booster = duplicate_recommender.load_model(
            recommendation_connection
        )
        for position, unit in enumerate(units):
            check()
            report("准备复核预览", position, len(units), .95 + .05 * position / len(units))
            path, index, match, is_seed, track_id, members = unit
            record = records[path]
            box = record["检测框"][index]
            if not is_seed and photos_only and photos_only() and _is_video(path, record):
                continue
            if (
                not is_seed
                and (
                    path in validated
                    or box.get("false_positive_protected")
                    or box.get("feedback_status") in {"confirmed", "image_label"}
                )
            ):
                continue
            coords = _box_bbox(box)
            if len(coords) != 4 or box.get("物种") == "空":
                continue
            preview_path = None
            if box.get("frame_index") is not None:
                if frames is None:
                    frames = TemporaryDirectory(prefix="neri-review-", ignore_cleanup_errors=True)
                preview_path = _video_preview(
                    path, int(box["frame_index"]), frames, len(candidates)
                )
                if preview_path is None:
                    if is_seed:
                        raise ValueError("无法读取待复核的视频帧")
                    continue
            if track_active:
                member_ids = []
                member_refs = []
                for member_path, member_index in members:
                    check()
                    member_box = records[member_path]["检测框"][member_index]
                    member_identifier = explicit_members.get((member_path, member_index))
                    if member_identifier is None:
                        member_identifier = _observation_identifier(
                            member_path, member_index, member_box, records[member_path],
                            seed=seed, seed_id=obs,
                        )
                    if member_identifier in entries:
                        raise ValueError("存在重复检测框标识，请重新识别后再复核")
                    entries[member_identifier] = (
                        member_path,
                        member_index,
                        revisions[member_path],
                    )
                    member_ids.append(member_identifier)
                    member_refs.append((member_path, member_index))
                identifier = member_ids[member_refs.index((path, index))]
                linked[identifier] = tuple(member_ids)
            else:
                identifier = _observation_identifier(
                    path,
                    index,
                    box,
                    record,
                    seed=seed,
                    seed_id=obs,
                )
                if identifier in entries:
                    raise ValueError("存在重复检测框标识，请重新识别后再复核")
                entries[identifier] = path, index, revisions[path]
            others = _companion_boxes(record, index)
            recommendation = duplicate_recommender.recommend_keep(
                coords,
                others,
                dinov3_score=float(match["score"]),
                connection=recommendation_connection,
                booster=recommendation_booster,
            )
            only_box = (
                _track_only_box(records, member_refs)
                if track_active
                else not any(not other["auto_excluded"] for other in others)
            )
            candidate = dict(
                path=str(path),
                observation_id=identifier,
                bbox=coords,
                other_boxes=others,
                only_box=only_box,
                preview_path=preview_path,
                frame_index=box.get("frame_index"),
                species=box.get("物种") or box.get("species") or "未知",
                score=float(match["score"]),
                reason=match["reason"],
                seed=is_seed,
                **({
                    "recommended_keep": recommendation["keep"],
                    "recommendation_model": recommendation["model"],
                    "recommendation_confidence": recommendation["confidence"],
                } if recommendation is not None else {}),
            )
            if track_active:
                candidate.update(
                    track_id=track_id,
                    linked_count=len(member_ids),
                    linked_file_count=len({member_path for member_path, _ in member_refs}),
                    linked_paths=sorted({str(member_path) for member_path, _ in member_refs}),
                )
            candidates.append(candidate)
    check()
    if photos_only and photos_only():
        # A request can arrive while video thumbnails are being generated.
        if track_active:
            kept_candidates = []
            filtered_linked = {}
            filtered_entries = {}
            for candidate in candidates:
                candidate_path = Path(candidate["path"])
                if not candidate["seed"] and _is_video(candidate_path, records[candidate_path]):
                    continue
                identifier = candidate["observation_id"]
                member_ids = []
                member_refs = []
                for member_id in linked[identifier]:
                    member_path, member_index, _ = entries[member_id]
                    keep_seed = candidate["seed"] and (bool(explicit_members) or member_id == obs)
                    if not keep_seed and _is_video(member_path, records[member_path]):
                        continue
                    member_ids.append(member_id)
                    member_refs.append((member_path, member_index))
                if not member_ids:
                    continue
                if len(member_ids) != len(linked[identifier]):
                    candidate = dict(candidate)
                    candidate.update(
                        linked_count=len(member_ids),
                        linked_file_count=len({member_path for member_path, _ in member_refs}),
                        linked_paths=sorted(
                            {str(member_path) for member_path, _ in member_refs}
                        ),
                        only_box=_track_only_box(records, member_refs),
                    )
                filtered_linked[identifier] = tuple(member_ids)
                for member_id in member_ids:
                    filtered_entries[member_id] = entries[member_id]
                kept_candidates.append(candidate)
            candidates = kept_candidates
            linked = filtered_linked
            entries = filtered_entries
        else:
            candidates = [
                candidate
                for candidate in candidates
                if candidate["seed"]
                or not _is_video(
                    Path(candidate["path"]), records[Path(candidate["path"])]
                )
            ]
            entries = {
                candidate["observation_id"]: entries[candidate["observation_id"]]
                for candidate in candidates
            }
    if track_active and not explicit_members and not any(len(members) > 1 for members in linked.values()):
        track_active = False
        entries = {
            candidate["observation_id"]: entries[candidate["observation_id"]]
            for candidate in candidates
        }
        linked = None
        for candidate in candidates:
            for key in ("track_id", "linked_count", "linked_file_count", "linked_paths"):
                candidate.pop(key, None)
    if not candidates:
        raise ValueError("没有可复核的检测框")
    burst_id = sha256("\0".join(sorted(path.name for path in allowed)).encode()).hexdigest() if burst else None
    refinement = None
    if not burst and track_requested and getattr(request, "progressive", False):
        try:
            refinement = _refinement_request(root, candidates, entries, linked, records)
        except ValueError:
            # Legacy metadata can still be reviewed with the fast matcher.
            log.debug("Cannot prepare fixed-background seeds", exc_info=True)
    proposal = Proposal(
        time.monotonic(),
        directory,
        root,
        _learning_model(getattr(request, "classification_model_path", None)),
        burst_id,
        entries,
        frames,
        linked=linked if track_active else None,
        track_review=track_active,
        refinement=refinement,
        photos_only=bool(photos_only and photos_only()),
    )
    response = _register_proposal(proposal, candidates, records)
    if refinement is not None:
        response["can_refine"] = True
    if track_active:
        response["track_review"] = True
    return response


def _linked_view(identifier, entries, records):
    """Return metadata only. Review images remain lazy and use the image cache."""
    path, index, _ = entries[identifier]
    record = records[path]
    box = record["检测框"][index]
    candidates = box.get("候选项") or box.get("candidates") or []
    primary = next((c for c in candidates if isinstance(c, dict)), {})
    view = dict(
        observation_id=identifier, path=str(path), bbox=_box_bbox(box),
        frame_index=box.get("frame_index"), species=box.get("物种") or box.get("species"),
        width=record.get("width"), height=record.get("height"),
    )
    for name, aliases in (
        ("raw_det_conf", ("raw_det_conf", "置信度", "confidence")),
        ("review_sharpness", ("review_sharpness", "sharpness", "清晰度")),
        ("review_track_cosine", ("review_track_cosine",)),
    ):
        for key in aliases:
            value = primary.get(key, box.get(key))
            if isinstance(value, (float, int)) and math.isfinite(value):
                view[name] = value
                break
    return view


def _register_proposal(proposal, candidates, records=None, *, extend=None):
    if proposal.linked and records is not None:
        for candidate in candidates:
            members = proposal.linked[candidate["observation_id"]]
            if len(members) > 1:
                candidate["linked_views"] = [
                    _linked_view(mid, proposal.entries, records) for mid in members
                ]
    review_id = uuid4().hex
    with _lock:
        for key, old in list(_proposals.items()):
            if time.monotonic() - old.created > 1800:
                _proposals.pop(key)
        if extend is not None and _proposals.get(extend[0]) is not extend[1]:
            raise ValueError("快速复核已结束")
        while len(_proposals) >= 32:
            _proposals.pop(next(k for k in _proposals if not extend or k != extend[0]))
        _proposals[review_id] = proposal
    return {"review_id": review_id, "candidates": candidates}


def discard_review(review_id):
    with _lock:
        _proposals.pop(review_id, None)
    return {"discarded": True}


def _journal(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS false_positive_batches(
        operation TEXT PRIMARY KEY, camera TEXT NOT NULL, model TEXT NOT NULL, changes TEXT NOT NULL)""")


def _read_row(conn, path):
    row = conn.execute(
        "SELECT d.detection_json,v.is_validated FROM camera.detections d "
        "LEFT JOIN camera.validation v ON v.image_filename=d.image_filename "
        "WHERE d.base_name=? AND d.image_filename=?", (path.stem, path.name),
    ).fetchone()
    if row is None or not path.is_file() or path.is_symlink():
        raise ValueError(f"文件或识别记录已改变：{path.name}")
    return row


def _replace(conn, path, raw):
    cur = conn.execute("UPDATE camera.detections SET detection_json=?,updated_at=? "
                       "WHERE base_name=? AND image_filename=?", (raw, int(time.time()), path.stem, path.name))
    if cur.rowcount != 1:
        raise ValueError("检测结果发生变化，请重新复核")


def _saved_items(notifications):
    """Return the exact committed rows without waiting for a camera rescan."""
    from . import job_manager

    items = []
    for path, data, _, flag in notifications:
        item = job_manager._build_fast_metadata_item(path)
        if flag is not None:
            item = item.model_copy(update={"validated": bool(flag)})
        items.append(job_manager._apply_detection_data(item, data))
    return items


def apply_review(request):
    with _lock:
        proposal = _proposals.get(request.review_id)
    if not proposal or time.monotonic() - proposal.created > 1800:
        raise ValueError("复核已过期，请重新查找相似框")
    selected = set(request.observation_ids)
    keep_size = getattr(request, "keep_size", None)
    frame_only = getattr(request, "frame_only", False)
    if frame_only and keep_size is not None:
        raise ValueError("逐框复核不能同时使用整轨大小筛选")
    allowed = proposal.linked if proposal.linked is not None else proposal.entries
    if frame_only and proposal.linked is not None:
        allowed = {member for group in proposal.linked.values() for member in group
                   if member in proposal.entries}
    if not selected or not selected.issubset(allowed):
        raise ValueError("请选择本次复核的候选框")
    if proposal.linked is not None and not frame_only:
        if keep_size is not None:
            mode = "轨迹" if proposal.track_review else "固定背景"
            raise ValueError(f"{mode}复核不支持按大小自动选择")
        expanded = {
            member
            for representative in selected
            for member in proposal.linked[representative]
        }
        if not expanded.issubset(proposal.entries):
            raise ValueError("候选框已失效，请重新复核")
        selected = expanded
        if len(selected) > 10000:
            raise ValueError("一次最多标空 10000 个框，请减少勾选的轨迹")
    grouped = defaultdict(list)
    for identifier in selected:
        path, index, revision = proposal.entries[identifier]
        grouped[path].append((index, identifier, revision))
    if frame_only and len(grouped) != 1:
        raise ValueError("重叠框必须在同一文件")
    op = "fp:" + uuid4().hex
    changes, notifications = [], []
    model = proposal.model if not selected.issubset(proposal.fixed_ids) else None
    learning_feedback_count = 0
    recommendation_scores = getattr(request, "recommendation_scores", {}) or {}
    with learning._write_lock() as conn:
        _journal(conn)
        conn.execute("ATTACH DATABASE ? AS camera", (str(_camera_db(proposal.camera)),))
        for path, targets in grouped.items():
            raw, flag = _read_row(conn, path)
            if _fingerprint(path, raw, flag) != targets[0][2]:
                raise ValueError(f"复核期间文件或标注已改变：{path.name}，请重新复核")
            data = json.loads(raw)
            was_empty = _confirmed_empty_feedback(data)
            from .box_restore import (
                EMPTY_REVIEW_VERSION,
                EMPTY_REVIEW_VERSION_KEY,
                save_empty_original_snapshot,
            )
            if frame_only:
                boxes = [data["检测框"][index] for index, _, _ in targets]
                if len({(b.get("frame_index"), b.get("timestamp") if b.get("frame_index") is None else None)
                        for b in boxes}) != 1:
                    raise ValueError("重叠框必须在同一帧")
            for index, identifier, _ in targets:
                box = data["检测框"][index]
                if keep_size is not None:
                    learning_feedback_count += duplicate_recommender.record_feedback(
                        conn,
                        current_bbox=_box_bbox(box),
                        other_boxes=_companion_boxes(data, index),
                        keep_size=keep_size,
                        dinov3_score=float(recommendation_scores.get(identifier, 0.0)),
                        fit=False,
                    )
                save_empty_original_snapshot(box, operation_id=op, observation_id=identifier)
                box.update(物种="空", feedback_status="confirmed", label_source="box_annotation",
                           observation_id=identifier, learning_eligible=False, learning_excluded=False)
                box[EMPTY_REVIEW_VERSION_KEY] = EMPTY_REVIEW_VERSION
                box.pop("false_positive_protected", None)
                if identifier in proposal.fixed_ids or (proposal.linked is not None and not proposal.track_review):
                    box["fixed_background_seed"] = True
                if proposal.burst_id:
                    box["empty_burst_id"] = proposal.burst_id
                if model and identifier not in proposal.fixed_ids:
                    learning.stage_feedback(model, proposal.root, path, box, "empty", op, connection=conn)
            if not _is_manual(data):
                _recompute_detection_summary(data)
            after = json.dumps(data, ensure_ascii=False)
            _replace(conn, path, after)
            changes.append((path.name, raw, _fingerprint(path, after, flag)))
            notifications.append((path, data, was_empty, flag))
        conn.execute("INSERT INTO false_positive_batches VALUES(?,?,?,?)",
                     (op, str(proposal.camera), model or "", json.dumps(changes, ensure_ascii=False)))
    if learning_feedback_count > 0:
        for _ in range(3):
            with closing(learning._connect()) as read_conn:
                fitted = duplicate_recommender.fit_model_from_connection(read_conn)
            if fitted is None:
                break
            model_text, sample_count, version = fitted
            with learning._write_lock() as conn:
                saved = duplicate_recommender.save_fitted_model(
                    conn,
                    model_text,
                    sample_count,
                    expected_version=version,
                )
            if saved:
                break
    with _lock:
        _proposals.pop(request.review_id, None)
    for path, data, was_empty, _ in notifications:
        _sync_empty_training_contribution(path, data, was_empty=was_empty)
    if model:
        learning.schedule_learning(model)
    return {"operation_id": op, "paths": [str(path) for path in grouped],
            "count": len(selected), "learning_feedback_count": learning_feedback_count,
            **({"applied_observation_ids": sorted(selected)} if proposal.linked is not None else {}),
            "items": _saved_items(notifications)}


def revert_review(operation_id):
    notifications = []
    with learning._write_lock() as conn:
        _journal(conn)
        row = conn.execute("SELECT * FROM false_positive_batches WHERE operation=?", (operation_id,)).fetchone()
        if not row:
            raise ValueError("该批标空记录不存在或已撤销")
        directory, model = Path(row["camera"]), _learning_model(row["model"])
        conn.execute("ATTACH DATABASE ? AS camera", (str(_camera_db(directory)),))
        for name, original, revision in json.loads(row["changes"]):
            path = directory / name
            raw, flag = _read_row(conn, path)
            if _fingerprint(path, raw, flag) != revision:
                raise ValueError(f"{name} 已有新的标注，请先撤销更新的操作")
            _replace(conn, path, original)
            notifications.append((path, json.loads(original), _confirmed_empty_feedback(json.loads(raw)), flag))
        if model and not learning._is_fixed_dual_evidence(model):
            learning.revert_staged_feedback(model, operation_id, connection=conn)
        conn.execute("DELETE FROM false_positive_batches WHERE operation=?", (operation_id,))
    for path, data, was_empty, _ in notifications:
        _sync_empty_training_contribution(path, data, was_empty=was_empty)
    if model:
        learning.schedule_learning(model)
    return {
        "operation_id": operation_id,
        "affected_species": [],
        "restored_count": len(notifications),
        "paths": [str(path) for path, _, _, _ in notifications],
        "items": _saved_items(notifications),
    }
