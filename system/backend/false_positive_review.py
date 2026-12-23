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
from .false_positive_match import _MatchContext, _is_video, find_candidates
from . import false_positive_index as index_storage
from .false_positive_index import camera_index, media_stamps
from . import duplicate_recommender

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


def _read_camera(directory, allowed, *, stamps=None, check=None, progress=None, project=None):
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
        for i, (name, raw, flag) in enumerate(rows()):
            if i % 32 == 0:
                if check:
                    check()
                if progress:
                    progress("读取机位标注", i, count, .02 + .06 * i / max(1, count))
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
            data = json.loads(raw)
            if not isinstance(data, dict) or not data.get("检测框"):
                continue
            if project is None:
                records[path] = data
                revisions[path] = _fingerprint(path, raw, flag, stamps[path] if stamps is not None else None)
            else:
                records[path] = project(path, data)
            if flag or _is_manual(data):
                validated.add(path)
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


def _capture_source_rows(index, directory, db, check, stamps=None):
    if stamps is None:
        stamps = media_stamps(directory, check)
    for _ in range(4):
        check()
        before = index_storage._database_stamp(db)
        rows = index_storage.read_db_rows(db)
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
    if report:
        report("读取机位标注", 0, len(current_names), .02)
    check()
    records, validated = index_storage.project_database_rows(directory, rows, current_names)
    if report:
        report("读取机位标注", len(current_names), len(current_names), .08)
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
                       prepare=None, attempts=4, rows=None, stamps=None, db_stamp=None):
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
            index.stamps = media_stamps(directory, check)
            signature = index.signature(db)
            ready = index.load(signature)
            if ready and not changed_names:
                return signature, False
            source_rows, snapshot_signature = _capture_source_rows(
                index, directory, db, check, index.stamps,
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
        records, validated = index_storage.project_database_rows(directory, source_rows, dirty_names)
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


def _indexed_camera(index, directory, seed_path, request, check, report):
    db = _camera_db(directory)
    report("检查机位文件", 0, 0, .01)
    for _ in range(3):
        signature, changed = _sync_camera_index(index, directory, db, check=check, report=report)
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
            hits = index.overlapping(seed_geom)
            index.conn.commit()
        except Exception:
            index.conn.rollback()
            raise
        if not changed:
            report("查询空间索引", 0, len(hits), .10)
        records, revisions, validated = _read_camera(
            directory, set(hits) | {seed_path}, stamps=index.stamps, check=check,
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


def preview_review(request, *, progress=None, cancelled=None, photos_only=None):
    def check():
        if cancelled and cancelled():
            from .false_positive_jobs import SearchCancelled
            raise SearchCancelled()

    def report(*args):
        if progress:
            progress(*args)

    check()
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
    with (nullcontext(None) if burst else camera_index(directory)) as index:
        indexed = None
        if index is not None:
            try:
                indexed = _indexed_camera(index, directory, seed_path, request, check, report)
            except (sqlite3.Error, index_storage.IndexConflict):
                index.conn.rollback()
                log.warning("Index unavailable; retrying direct camera scan", exc_info=True)
        if indexed is None:
            records, revisions, validated = _read_camera(directory, allowed, check=check, progress=report)
            context = hits = None
        else:
            records, revisions, validated, context, hits = indexed
        check()
        seed = _validate_seed(request, seed_path, records, validated)
        matches = find_candidates(records, seed, burst=burst, settings=settings, validated=validated,
                                  context=context, candidates=hits, progress=report, check=check,
                                  photos_only=photos_only)
    check()
    candidates, entries = [], {}
    frames = None
    with closing(learning._connect()) as recommendation_connection:
        recommendation_booster = duplicate_recommender.load_model(
            recommendation_connection
        )
        for position, match in enumerate(matches):
            check()
            report("准备复核预览", position, len(matches), .95 + .05 * position / len(matches))
            path, index = Path(match["path"]), match["index"]
            b = records[path]["检测框"][index]
            is_seed = (path, index) == seed
            if not is_seed and photos_only and photos_only() and _is_video(path, records[path]):
                continue
            if (not is_seed and (path in validated or b.get("false_positive_protected")
                                or b.get("feedback_status") in {"confirmed", "image_label"})):
                continue
            coords = _box_bbox(b)
            if len(coords) != 4 or b.get("物种") == "空":
                continue
            ids = _box_observation_ids(b)
            if is_seed:
                identifier = obs
            elif ids:
                identifier = ids[0]
            elif is_dinov3_box_mapping(b, records[path]):
                identifier = make_dinov3_observation_id(path, index, coords)
            else:
                identifier = make_local_box_id(path, index, coords)
            if identifier in entries:
                raise ValueError("存在重复检测框标识，请重新识别后再复核")
            preview_path = None
            if b.get("frame_index") is not None:
                if frames is None:
                    frames = TemporaryDirectory(prefix="neri-review-", ignore_cleanup_errors=True)
                preview_path = _video_preview(path, int(b["frame_index"]), frames, len(candidates))
                if preview_path is None:
                    if is_seed:
                        raise ValueError("无法读取待复核的视频帧")
                    continue
            entries[identifier] = path, index, revisions[path]
            others = _companion_boxes(records[path], index)
            recommendation = duplicate_recommender.recommend_keep(
                coords,
                others,
                dinov3_score=float(match["score"]),
                connection=recommendation_connection,
                booster=recommendation_booster,
            )
            candidates.append(dict(path=str(path), observation_id=identifier, bbox=coords,
                                   other_boxes=others, only_box=not any(not b["auto_excluded"] for b in others),
                                   preview_path=preview_path,
                                   frame_index=b.get("frame_index"), species=b.get("物种") or b.get("species") or "未知",
                                   score=float(match["score"]), reason=match["reason"], seed=is_seed,
                                   **({
                                       "recommended_keep": recommendation["keep"],
                                       "recommendation_model": recommendation["model"],
                                       "recommendation_confidence": recommendation["confidence"],
                                   } if recommendation is not None else {})))
    check()
    if photos_only and photos_only():
        # A request can arrive while video thumbnails are being generated.
        candidates = [c for c in candidates if c["seed"] or not _is_video(Path(c["path"]), records[Path(c["path"])])]
        entries = {c["observation_id"]: entries[c["observation_id"]] for c in candidates}
    if not candidates:
        raise ValueError("没有可复核的检测框")
    review_id = uuid4().hex
    with _lock:
        for key, old in list(_proposals.items()):
            if time.monotonic() - old.created > 1800:
                _proposals.pop(key)
        while len(_proposals) >= 32:
            _proposals.pop(next(iter(_proposals)))
        burst_id = sha256("\0".join(sorted(path.name for path in allowed)).encode()).hexdigest() if burst else None
        _proposals[review_id] = Proposal(time.monotonic(), directory, root,
                                         _learning_model(getattr(request, "classification_model_path", None)),
                                         burst_id, entries, frames)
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
    if not selected or not selected.issubset(proposal.entries):
        raise ValueError("请选择本次复核的候选框")
    grouped = defaultdict(list)
    for identifier in selected:
        path, index, revision = proposal.entries[identifier]
        grouped[path].append((index, identifier, revision))
    op = "fp:" + uuid4().hex
    changes, notifications = [], []
    learning_feedback_count = 0
    keep_size = getattr(request, "keep_size", None)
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
                if proposal.burst_id:
                    box["empty_burst_id"] = proposal.burst_id
                if proposal.model:
                    learning.stage_feedback(proposal.model, proposal.root, path, box, "empty", op, connection=conn)
            if not _is_manual(data):
                _recompute_detection_summary(data)
            after = json.dumps(data, ensure_ascii=False)
            _replace(conn, path, after)
            changes.append((path.name, raw, _fingerprint(path, after, flag)))
            notifications.append((path, data, was_empty, flag))
        conn.execute("INSERT INTO false_positive_batches VALUES(?,?,?,?)",
                     (op, str(proposal.camera), proposal.model or "", json.dumps(changes, ensure_ascii=False)))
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
    if proposal.model:
        learning.schedule_learning(proposal.model)
    return {"operation_id": op, "paths": [str(path) for path in grouped],
            "count": len(selected), "learning_feedback_count": learning_feedback_count,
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
