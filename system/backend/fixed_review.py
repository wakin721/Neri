"""Camera-local review of explicit, user-selected false positives and similar tracks."""
from __future__ import annotations

from collections import Counter, OrderedDict, defaultdict
from dataclasses import replace
import logging
import marshal
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Lock
import time

from system.dinov3.observation_support import (
    _box_bbox, _box_observation_ids, _index_requested_boxes, _locate_raw_box_index,
    decode_saved_box_id, is_dinov3_box_mapping, make_dinov3_observation_id, make_local_box_id,
)

from . import false_positive_review as review
from . import scoped_review as policy
from .annotation_review import review_issue, review_snapshot
from .false_positive_index import IndexConflict, camera_index, media_stamps
from .false_positive_match import _is_video
from .fixed_background import (
    _event_id, _rejected_cluster, _track_reliable, find_fixed_candidates, group_key, indexed_candidate_files,
)


log = logging.getLogger(__name__)


class _ProjectionCache:
    """Bounded, process-local copies of compact non-seed records."""

    def __init__(self, limit=128 * 1024 * 1024):
        self.limit = limit
        self.size = 0
        self.entries = OrderedDict()
        self.lock = Lock()

    def get(self, path, revision):
        with self.lock:
            entry = self.entries.get(path)
            if entry is None or entry[0] != revision:
                return None
            self.entries.move_to_end(path)
            payload = entry[1]
        # Only bytes encoded in this process are accepted. Return an
        # independent tree so concurrent searches never share mutable boxes.
        return marshal.loads(payload)

    def put(self, path, revision, record, manual):
        if not record:
            return
        # Historical exclusions also depend on a separate review journal.
        # Always run the current review_issue check for these files.
        if any(isinstance(b, dict) and b.get("feedback_status") == "confirmed"
               and b.get("物种") == "空" for b in record["检测框"]):
            return
        payload = marshal.dumps((record, manual))
        if len(payload) > self.limit:
            return
        with self.lock:
            previous = self.entries.pop(path, None)
            if previous is not None:
                self.size -= len(previous[1])
            self.entries[path] = (revision, payload)
            self.size += len(payload)
            while self.size > self.limit:
                self.size -= len(self.entries.popitem(last=False)[1][1])


_projections = _ProjectionCache()


def _seed_locations(request, root):
    if not root.is_dir():
        raise ValueError("请先打开机位目录")
    resolved = {}
    locations = {}
    camera = None
    for point in request.seeds:
        oid = point.observation_id.strip()
        if not oid or oid in locations:
            raise ValueError("检测框标识为空或重复，请刷新后重试")
        try:
            decoded = decode_saved_box_id(oid, resolved_paths=resolved)
        except (KeyError, ValueError, OSError) as exc:
            raise ValueError("所选检测框已失效，请刷新") from exc
        if decoded is None or not decoded[0].is_relative_to(root):
            raise ValueError("检测框不属于当前目录")
        if camera is None:
            camera = decoded[0].parent
        if decoded[0].parent != camera:
            raise ValueError("请仅选择同一机位的目标")
        locations[oid] = decoded
    if not locations:
        raise ValueError("请选择要联动标空的目标")
    return camera, locations


def _unsafe_record(path, record, history):
    return (not isinstance(record.get("检测框"), list) or record.get("sequence_pending")
            or record.get("annotation_review") or record.get("error")
            or record.get("false_positive_protected") is True or record.get("learning_excluded") is True
            or review._manual_whole_image(record)
            or review_issue(path, record, history=history))


def _group_seeds(request, records, blocked, locations, check):
    spec = policy.ScopedReviewSpec(
        scope="animals", label="空",
        previous_boxes={s.observation_id.strip(): s.bbox for s in request.seeds},
        previous_species={s.observation_id.strip(): s.species for s in request.seeds},
        previous_tracks={s.observation_id.strip(): s.track_id.strip() for s in request.seeds
                         if s.track_id and s.track_id.strip()},
    )
    by_file = defaultdict(set)
    for oid, (path, _, _) in locations.items():
        by_file[path].add(oid)
    groups = defaultdict(list)
    selected = {}
    for path, ids in by_file.items():
        check()
        if path not in records or path in blocked:
            raise ValueError(f"{path.name} 已校验、已变更或存在标注风险，请刷新")
        boxes = records[path]["检测框"]
        positions = _index_requested_boxes(boxes, ids)
        for oid in sorted(ids):
            check()
            try:
                i = _locate_raw_box_index(boxes, oid, locations[oid], positions, allow_opaque_legacy=True)
            except (KeyError, ValueError) as exc:
                raise ValueError("检测框已改变，请刷新后重新选择") from exc
            box = boxes[i]
            policy.validate_box(spec, oid, box, path=path)
            if review._manual_box(box):
                raise ValueError("该检测框已受保护或已人工标注，请刷新")
            if (path, i) in selected:
                raise ValueError("所选目标包含重复框，请刷新")
            selected[path, i] = oid
            groups[group_key(path, i, box, record=records[path])].append((path, i))
    return list(groups.values()), selected


def _review_id(path, index, box, record):
    for oid in _box_observation_ids(box):
        if oid.startswith(("dinov3:", "box:")):
            return oid
    make_id = make_dinov3_observation_id if is_dinov3_box_mapping(box, record) else make_local_box_id
    return make_id(path, index, _box_bbox(box))


def _selectable(path, index, records, blocked):
    if path in blocked or path not in records:
        return False
    boxes = records[path]["检测框"]
    if not 0 <= index < len(boxes):
        return False
    box = boxes[index]
    return (isinstance(box, dict) and policy._is_animal(box)
            and policy._is_complete_eligible(box))


def _frame_key(box):
    frame = box.get("frame_index")
    return (frame, None if frame is not None else box.get("timestamp"))


def _frame_counts(record):
    # Check every linked frame, without scanning the entire video per box.
    return Counter(
        _frame_key(box) for box in record["检测框"]
        if isinstance(box, dict)
        and policy._box_species(box) not in {"空", "empty", "无"}
        and policy._valid_bbox(_box_bbox(box))
        and not policy._is_auto_excluded(box)
    )


def _compact(data):
    # Release classifier output as each row is read. The full rows of matched
    # files are re-read and revision-checked before building a proposal.
    for key in ("tracks", "objects", "detect_results", "all_classes", "all_confidences", "fp_features",
                "分类候选项", "video_reference"):
        data.pop(key, None)
    for box in data["检测框"]:
        if not isinstance(box, dict):
            continue
        track = policy.box_track_id(box)
        if track:
            box["track_id"] = track
            if not _track_reliable(box):
                box["track_reliable"] = False
            event = _event_id(box)
            if event:
                box["event_id"] = event
        if not policy._is_animal(box):
            box["false_positive_protected"] = True
        # The manual video matcher needs the verified run identity even on
        # a warm index. Do not retain embeddings or the full cluster payload.
        cluster = box.get("rejection_cluster") if _rejected_cluster(box) else None
        for key in ("候选项", "candidates", "discrimination_evidence", "embedding", "raw_embedding",
                    "empty_original_snapshot", "rejection_cluster"):
            box.pop(key, None)
        if cluster:
            box["rejection_cluster"] = {k: cluster[k] for k in (
                "cluster_id", "run_id", "candidate_number", "status",
                "density_verified", "model_fingerprint",
            ) if k in cluster}
    return data


def _indexed_fixed_search(
    request,
    camera,
    locations,
    seed_files,
    *,
    check,
    report,
    photos_only,
    inventory,
    history,
    progress,
):
    unsafe = set()
    db = review._camera_db(camera)

    def project(path, record):
        if _unsafe_record(path, record, history):
            unsafe.add(path)
            return {}
        return record if path in seed_files else _compact(record)

    last_fraction = 0.0

    def index_report(phase, done, total, fraction):
        nonlocal last_fraction
        value = .02 + .16 * max(0., min(1., float(fraction)))
        last_fraction = max(last_fraction, value)
        report(phase, done, total, last_fraction)

    with camera_index(camera) as index:
        if index is None:
            return None
        signature, _ = review._sync_camera_index(
            index, camera, db, check=check, report=index_report, inventory=inventory,
        )
        if not index.fixed_ready:
            return None
        seed_records, revisions, validated = review._read_camera(
            camera, seed_files, stamps=index.stamps, check=check, progress=report,
            project=project, keep_revisions=True, phase="读取种子", start=.02, end=.06,
        )
        for path in unsafe:
            seed_records.pop(path, None)
        blocked = set(validated) | unsafe
        groups, seeds = _group_seeds(request, seed_records, blocked, locations, check)
        candidate_names = indexed_candidate_files(index, seed_records, groups, check=check)
        if candidate_names is None:
            return None
        candidate_paths = {
            camera / name for name in candidate_names
            if isinstance(name, str) and Path(name).name == name
        } - seed_files
        records = dict(seed_records)
        if candidate_paths:
            candidate_records, candidate_revisions, candidate_validated = review._read_camera(
                camera, candidate_paths, stamps=index.stamps, check=check, progress=report,
                projection_cache=_projections,
                project=project, keep_revisions=True, phase="读取候选文件", start=.06, end=.18,
            )
            for path in unsafe:
                candidate_records.pop(path, None)
            records.update(candidate_records)
            revisions.update(candidate_revisions)
            validated.update(candidate_validated)
        for path in unsafe:
            records.pop(path, None)
        blocked = set(validated) | unsafe
        report("合并同轨目标", len(groups), len(groups), .18)
        if signature != index.signature(db, media_stamps(camera, check)):
            raise IndexConflict("Fixed camera index changed during search")
        matches = find_fixed_candidates(
            records, groups, validated=blocked, check=check, progress=progress,
            photos_only=photos_only, feature_store=index,
        )
        return records, revisions, blocked, groups, seeds, matches


def _additional_matches(base, pending, current, check):
    """Compare actual saved members, even if the two matchers chose different covers."""
    owners = {}
    linked = base.linked or {oid: (oid,) for oid in base.entries}
    for representative, members in linked.items():
        check()
        for member in members:
            path, index, revision = base.entries[member]
            if path in current and current[path] != revision:
                raise ValueError("复核期间文件或标注已改变，请重新查找")
            owners[path, index] = representative
    additional, matched = [], set()
    for candidate in pending:
        check()
        _, members, seed, _, _ = candidate
        if seed:
            continue
        shared = {owners[ref] for ref in members if ref in owners}
        if shared:
            # A second hit can promote a visible track but must not enlarge
            # its frozen selection or offer a different cover a second time.
            matched.update(shared)
        else:
            additional.append(candidate)
    return additional, matched, linked


def preview_fixed(request, check, report, photos_only, inventory, *, extend=None):
    root = Path(request.input_path).expanduser().resolve()
    camera, locations = _seed_locations(request, root)
    seed_files = {decoded[0] for decoded in locations.values()}
    history = review_snapshot()

    def progress(phase, done, total, fraction):
        report(phase, done, total, .18 + .72 * max(0., min(1., fraction)))

    indexed = None
    try:
        indexed = _indexed_fixed_search(
            request, camera, locations, seed_files, check=check, report=report,
            photos_only=photos_only, inventory=inventory, history=history, progress=progress,
        )
    except (sqlite3.Error, IndexConflict):
        log.warning("Fixed camera index unavailable; using direct search", exc_info=True)
    if indexed is None:
        stamps = media_stamps(camera, check, report=report, inventory=inventory)
        unsafe = set()

        def project(path, record):
            if _unsafe_record(path, record, history):
                unsafe.add(path)
                return {}
            return record if path in seed_files else _compact(record)

        records, revisions, validated = review._read_camera(
            camera, None, stamps=stamps, check=check, progress=report, project=project,
            keep_revisions=True, phase="读取机位检测记录", start=.02, end=.18,
        )
        for path in unsafe:
            records.pop(path, None)
        blocked = validated | unsafe
        groups, seeds = _group_seeds(request, records, blocked, locations, check)
        report("合并同轨目标", len(groups), len(groups), .18)
        matches = find_fixed_candidates(
            records, groups, validated=blocked, check=check, progress=progress,
            photos_only=photos_only,
        )
    else:
        records, revisions, blocked, groups, seeds, matches = indexed
    check()
    # User-selected seeds always remain available for explicit review. A
    # background match never implicitly enlarges the seed's selected extent.
    pending = []
    used = set(seeds)
    for members in groups:
        representative = sorted(members)[len(members) // 2]
        pending.append((representative, members, True, 1., "已选误检样本"))
    for match in matches:
        check()
        representative = (Path(match["path"]), match["index"])
        members = list(dict.fromkeys((Path(p), i) for p, i in match["members"]))
        if representative not in members or used.intersection(members):
            continue
        if not all(_selectable(p, i, records, blocked) for p, i in members):
            continue
        pending.append((representative, members, False, match["score"], match["reason"]))
        used.update(members)

    del records
    paths = {path for path, _ in used}
    records, current, validated = review._read_camera(
        camera, paths, check=check, progress=report, phase="核对候选轨迹", start=.9, end=.94,
    )
    if any(current.get(p) != revisions[p] for p in paths):
        raise ValueError("候选文件或标注已改变，请重新查找")
    if extend is not None:
        _, base = extend
        pending, matched, original_links = _additional_matches(base, pending, current, check)

    counts = {p: _frame_counts(record) for p, record in records.items()}
    frames = None
    candidates, entries, linked = [], {}, {}
    for number, ((path, index), members, seed, score, reason) in enumerate(pending):
        check()
        report("准备轨迹代表图", number, len(pending), .94 + .06 * number / len(pending))
        video = _is_video(path, records[path])
        if not seed and photos_only and photos_only() and video:
            continue
        if not all(_selectable(p, i, records, validated) for p, i in members):
            raise ValueError("所选框已有保护或人工标注，请刷新后重试")
        box = records[path]["检测框"][index]
        preview = None
        if video:
            if box.get("frame_index") is None:
                if seed:
                    raise ValueError(f"{path.name} 缺少视频帧编号")
                continue
            if frames is None:
                frames = TemporaryDirectory(prefix="neri-fixed-", ignore_cleanup_errors=True)
            preview = review._video_preview(path, int(box["frame_index"]), frames, number)
            if preview is None:
                if seed:
                    raise ValueError(f"无法读取 {path.name} 的选中视频帧")
                continue
        member_ids = []
        for p, i in members:
            check()
            b = records[p]["检测框"][i]
            oid = seeds.get((p, i)) or _review_id(p, i, b, records[p])
            if oid in entries:
                raise ValueError("机位内存在重复检测框标识，请重新识别后复核")
            entries[oid] = p, i, current[p]
            member_ids.append(oid)
        oid = member_ids[members.index((path, index))]
        linked[oid] = tuple(member_ids)
        candidates.append(dict(
            path=str(path), observation_id=oid, frame_index=box.get("frame_index"),
            bbox=_box_bbox(box), species=policy._box_species(box), reason=reason,
            score=score, seed=seed, track_id=policy.box_track_id(box) or None,
            linked_count=len(members), linked_file_count=len({p for p, _ in members}),
            linked_paths=sorted({str(p) for p, _ in members}),
            preview_path=preview, other_boxes=review._companion_boxes(records[path], index),
            only_box=any(counts[p][_frame_key(records[p]["检测框"][i])] <= 1 for p, i in members),
        ))
    check()
    if photos_only and photos_only():
        candidates = [c for c in candidates if c["seed"] or not _is_video(
            Path(c["path"]), records[Path(c["path"])])]
        linked = {c["observation_id"]: linked[c["observation_id"]] for c in candidates}
        entries = {oid: entries[oid] for group in linked.values() for oid in group}
    if extend is not None:
        if base.entries.keys() & entries.keys():
            raise ValueError("机位内存在重复检测框标识，请重新识别后复核")
        track_review = base.track_review or any(len(group) > 1 for group in linked.values())
        proposal = replace(
            base, refinement=None, extra_frames=frames, fixed_ids=frozenset(entries),
            entries={**base.entries, **entries}, track_review=track_review,
            linked={**original_links, **linked} if track_review else None,
        )
        result = review._register_proposal(proposal, candidates, records, extend=extend)
        return dict(result, matched_ids=sorted(matched), track_review=track_review)
    proposal = review.Proposal(time.monotonic(), camera, root, None, None, entries, frames, linked)
    return review._register_proposal(proposal, candidates, records)
