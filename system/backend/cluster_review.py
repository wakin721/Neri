"""Atomic, reversible cluster labeling for rejected DINOv3 detection boxes."""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time
from typing import Any, Mapping

from system.detection_db import get_db_path
from system.dinov3.observation_support import (
    _UNKNOWN_SPECIES,
    _box_bbox,
    _locate_raw_box,
    _same_observation_bbox,
    parse_dinov3_observation_id,
)
from . import dinov3_learning as learning
from .annotation_review import review_issue, review_snapshot
from .dino_feedback_service import _path_identity, _recompute_detection_summary


_BATCH_TABLE = "cluster_review_batches"
_MAX_ATTACHED_CAMERAS = 9
_REJECTED_BOX_SPECIES = {"", "Unknown", "unknown", "拒识/Unknown", "拒识/unknown"}
_INVALID_LABELS = {
    "",
    "unknown",
    "unknow",
    "拒识/unknown",
    "empty",
    "none",
    "null",
    "未知",
    "未知物种",
    "待确认",
    "待核实",
    "无",
}


@dataclass(frozen=True)
class _ModelInfo:
    path: Path
    identity: str
    fingerprints: frozenset[str]
    has_partzoom: bool
    declared_recipe: str


@dataclass(frozen=True)
class _CameraHandle:
    connection: sqlite3.Connection
    prefix: str
    standalone: bool


@dataclass(frozen=True)
class _Mutation:
    path: Path
    directory: Path
    original_raw: str
    new_raw: str
    validated: int | None
    revision: str
    box_count: int = 1


def _ensure_batch_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_BATCH_TABLE}(
            operation_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            model_fingerprint TEXT NOT NULL,
            input_path TEXT NOT NULL,
            changes TEXT NOT NULL,
            created_at TEXT NOT NULL
        )
        """
    )


def _fingerprint(
    path: Path,
    raw: str,
    validated: int | bool | None,
    stamp: tuple[int, int] | None = None,
) -> str:
    if stamp is None:
        info = path.stat()
        stamp = info.st_size, info.st_mtime_ns
    return sha256(
        f"{stamp[0]}/{stamp[1]}/{validated}/{raw}".encode("utf-8")
    ).hexdigest()


def _camera_db(directory: Path) -> Path:
    directory = directory.expanduser().resolve()
    db = Path(get_db_path(str(directory)))
    if not db.is_file() or db.is_symlink() or db.resolve().parent != directory:
        raise ValueError("当前机位没有可写的本地识别记录")
    return db


def _operation_id(raw: Any) -> str:
    text = str(raw or "").strip()
    if not text:
        raise ValueError("feedback_operation_id 不能为空")
    if not text.startswith("cr:"):
        text = "cr:" + text
    if not text[3:].strip():
        raise ValueError("feedback_operation_id 不能为空")
    return text


def _normalize_label(raw: Any) -> str:
    label = str(raw or "").strip()
    if label == "空":
        return label
    if label in _UNKNOWN_SPECIES or label.casefold() in _INVALID_LABELS:
        raise ValueError("请输入明确的物种名称，或使用“空”标记空框")
    return label


def _model_fingerprints(payload: Mapping[str, Any]) -> set[str]:
    fingerprints: set[str] = set()
    encoder = payload.get("encoder_sha256")
    checkpoint = payload.get("checkpoint_sha256")
    backend = payload.get("encoder_backend", "pytorch")
    if isinstance(encoder, str) and encoder and isinstance(checkpoint, str) and checkpoint:
        if backend == "litert":
            litert = payload.get("encoder_litert_sha256")
            if isinstance(litert, str) and litert:
                base = f"litert:{litert}:{encoder}:{checkpoint}"
            else:
                base = ""
        else:
            base = f"{encoder}:{checkpoint}"
        if base:
            if base and "partzoom" in payload:
                assets = payload.get("partzoom")
                if isinstance(assets, Mapping) and assets:
                    hashes: list[str] = []
                    for key in sorted(assets):
                        entry = assets[key]
                        digest = entry.get("sha256") if isinstance(entry, Mapping) else None
                        if not isinstance(digest, str) or not digest:
                            hashes = []
                            break
                        hashes.append(digest)
                    if hashes:
                        base += ":partzoom:" + ":".join(hashes)
                    else:
                        base = ""
                else:
                    base = ""
            if base:
                fingerprints.add(base)
    explicit = payload.get("model_fingerprint")
    if isinstance(explicit, str) and explicit.strip():
        fingerprints.add(explicit.strip())
    return fingerprints


def _load_model(model_path: Any) -> _ModelInfo:
    from . import services

    raw_path = Path(str(model_path or "")).expanduser()
    resolved = raw_path.resolve() if raw_path.is_file() else None
    if resolved is None:
        resolved = services._resolve_classification_model_path(str(model_path or ""))
    if resolved is None or not Path(resolved).is_file():
        raise FileNotFoundError(f"分类模型文件不存在: {model_path}")
    resolved = Path(resolved).expanduser().resolve()
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"DINOv3 联合模型无效: {exc}") from exc
    if not isinstance(payload, Mapping) or payload.get("backend") != "dinov3":
        raise ValueError("该分类模型不是 DINOv3 联合模型")
    direct_fingerprints = _model_fingerprints(payload)
    if payload.get("inference_recipe") == "tgef":
        from .tgef_adaptation import snapshot_id
        digest = snapshot_id(payload)
        if digest:
            direct_fingerprints = {fp + ":local:" + digest for fp in direct_fingerprints}
    family_fingerprints: set[str] = set()
    try:
        from system.dino.state import default_state_root
        from system.dinov3.shared_learning import family_descriptor, family_manifest

        descriptor = family_descriptor(resolved, dict(payload))
        if descriptor is not None:
            family_path = family_manifest(default_state_root(), descriptor["id"])
            if family_path.is_file():
                family_payload = json.loads(family_path.read_text(encoding="utf-8"))
                if isinstance(family_payload, Mapping):
                    family_fingerprints.update(_model_fingerprints(family_payload))
    except Exception:  # noqa: BLE001 - optional compatibility snapshot.
        pass
    fingerprints = family_fingerprints or direct_fingerprints
    return _ModelInfo(
        path=resolved,
        identity=_path_identity(resolved),
        fingerprints=frozenset(fingerprints),
        has_partzoom=(
            "partzoom" in payload
            or payload.get("head_type") == "partzoom_hybrid_with_history"
        ),
        declared_recipe=str(payload.get("inference_recipe") or "").strip(),
    )


def _box_species(box: Mapping[str, Any]) -> str:
    value = box.get("物种")
    if value is None:
        value = box.get("species")
    return str(value or "").strip()


def _box_recipe(box: Mapping[str, Any]) -> str:
    value = box.get("inference_recipe")
    if isinstance(value, str) and value.strip():
        return value.strip()
    candidates = box.get("候选项") or box.get("candidates")
    if isinstance(candidates, list) and candidates and isinstance(candidates[0], Mapping):
        value = candidates[0].get("inference_recipe")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _model_matches_cluster(
    model: _ModelInfo | None,
    cluster: Mapping[str, Any],
    box: Mapping[str, Any],
) -> str:
    fingerprint = str(cluster.get("model_fingerprint") or "").strip()
    if not fingerprint:
        raise ValueError("拒识簇缺少模型标识，请重新识别")
    if model is None:
        return fingerprint
    if model.fingerprints:
        if fingerprint not in model.fingerprints:
            raise ValueError("拒识簇不属于所选分类模型，请刷新后重试")
        return fingerprint
    # Lightweight manifests in tests may omit checksums. They can still be
    # checked for an explicit Part-Zoom/recipe mismatch.
    recipe = _box_recipe(box).casefold()
    if model.has_partzoom and recipe and "partzoom" not in recipe:
        raise ValueError("拒识簇与所选 Part-Zoom 模型不匹配")
    if not model.has_partzoom and recipe and "partzoom" in recipe:
        raise ValueError("拒识簇与所选分类模型不匹配")
    if (
        model.declared_recipe
        and recipe
        and not model.has_partzoom
        and recipe != model.declared_recipe.casefold()
    ):
        raise ValueError("拒识簇与所选分类模型不匹配")
    return fingerprint


def _validate_cluster_box(
    box: Mapping[str, Any],
    cluster_id: str,
    model: _ModelInfo | None,
) -> tuple[str, str]:
    cluster = box.get("rejection_cluster")
    if not isinstance(cluster, Mapping):
        raise ValueError("检测框不是拒识簇成员")
    actual_id = str(cluster.get("cluster_id") or "").strip()
    if actual_id != cluster_id:
        raise ValueError("检测框已不属于当前拒识簇，请刷新")
    if cluster.get("is_noise") is True:
        raise ValueError("噪声框不属于可批量标注的拒识簇")
    status = str(cluster.get("status") or "").strip().casefold()
    if status in {"noise", "failed"}:
        raise ValueError("该拒识簇未完成有效聚类，不能批量标注")
    if not cluster.get("density_verified"):
        raise ValueError("该拒识簇尚未通过密度校验，不能批量标注")

    run_id = str(cluster.get("run_id") or "").strip()
    candidate_number = cluster.get("candidate_number")
    try:
        number = int(candidate_number) if candidate_number not in (None, "") else None
    except (TypeError, ValueError) as exc:
        raise ValueError("拒识簇编号无效") from exc
    if run_id:
        prefix = run_id + ":"
        if not actual_id.startswith(prefix):
            raise ValueError("cluster_id 不是完整的聚类标识，请刷新")
        suffix = actual_id[len(prefix):]
        if not suffix or suffix in {"noise", "failed"}:
            raise ValueError("该拒识簇不可批量标注")
        if number is not None and (number <= 0 or suffix != str(number)):
            raise ValueError("cluster_id 与聚类编号不一致，请刷新")
    else:
        if actual_id.endswith(":noise") or actual_id.endswith(":failed"):
            raise ValueError("该拒识簇不可批量标注")
        if number is not None and number <= 0:
            raise ValueError("该拒识簇不可批量标注")

    if box.get("sequence_pending") is True:
        raise ValueError("该检测框的序列结果尚未完成，请刷新")
    if box.get("accepted") is True:
        raise ValueError("模型已接纳的检测框不属于拒识簇标注范围")
    if box.get("false_positive_protected") or box.get("false_positive"):
        raise ValueError("该检测框受误检保护，不能批量覆盖")
    if box.get("label_source") == "image_annotation":
        raise ValueError("该检测框已有整图人工标注，请刷新")
    feedback_status = str(box.get("feedback_status") or "").strip().casefold()
    if feedback_status not in {"", "unverified"}:
        raise ValueError("该检测框已有人工标注，请刷新后再操作")
    if _box_species(box) not in _REJECTED_BOX_SPECIES:
        raise ValueError("该检测框已有人工标注或不是拒识框")
    fingerprint = _model_matches_cluster(model, cluster, box)
    return fingerprint, run_id


def _is_whole_image_manual(data: Mapping[str, Any]) -> bool:
    return (
        data.get("最低置信度") == "人工校验"
        or isinstance(data.get("image_annotation"), Mapping)
    )


def _read_detection_row(handle: _CameraHandle, path: Path) -> tuple[str, int | None]:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"文件不存在或已改变：{path}")
    row = handle.connection.execute(
        f"SELECT d.detection_json, v.is_validated "
        f"FROM {handle.prefix}detections AS d "
        f"LEFT JOIN {handle.prefix}validation AS v "
        f"ON v.image_filename = d.image_filename "
        f"WHERE d.base_name = ? AND d.image_filename = ?",
        (path.stem, path.name),
    ).fetchone()
    if row is None:
        raise ValueError("检测结果已变更，请刷新")
    raw, validated = row[0], row[1]
    if not isinstance(raw, str):
        raise ValueError("检测结果格式无效")
    return raw, None if validated is None else int(bool(validated))


def _replace_detection(
    handle: _CameraHandle,
    path: Path,
    raw: str,
    expected_raw: str | None = None,
) -> None:
    sql = (
        f"UPDATE {handle.prefix}detections "
        f"SET detection_json = ?, updated_at = ? "
        f"WHERE base_name = ? AND image_filename = ?"
    )
    parameters: list[Any] = [raw, int(time.time()), path.stem, path.name]
    if expected_raw is not None:
        sql += " AND detection_json = ?"
        parameters.append(expected_raw)
    cursor = handle.connection.execute(sql, parameters)
    if cursor.rowcount != 1:
        raise ValueError("检测结果发生变化，请重新复核")


@contextmanager
def _open_camera_handles(
    conn: sqlite3.Connection,
    directories: list[Path],
):
    directories = sorted({directory.expanduser().resolve() for directory in directories})
    handles: dict[Path, _CameraHandle] = {}
    standalone: list[sqlite3.Connection] = []
    try:
        if len(directories) <= _MAX_ATTACHED_CAMERAS:
            for index, directory in enumerate(directories):
                db_path = _camera_db(directory)
                alias = f"cluster_review_camera_{index}"
                conn.execute(f"ATTACH DATABASE ? AS {alias}", (str(db_path),))
                handles[directory] = _CameraHandle(conn, f"{alias}.", False)
            yield handles, True
            return
        for directory in directories:
            db_path = _camera_db(directory)
            camera_conn = sqlite3.connect(
                db_path.as_uri() + "?mode=rw",
                uri=True,
                timeout=15,
            )
            camera_conn.row_factory = sqlite3.Row
            camera_conn.execute("BEGIN IMMEDIATE")
            standalone.append(camera_conn)
            handles[directory] = _CameraHandle(camera_conn, "", True)
        yield handles, False
    except BaseException:
        for camera_conn in standalone:
            try:
                camera_conn.rollback()
            except sqlite3.Error:
                pass
        raise
    finally:
        for camera_conn in standalone:
            try:
                camera_conn.close()
            except sqlite3.Error:
                pass


def _commit_standalone(
    handles: dict[Path, _CameraHandle],
    compensations: dict[Path, list[tuple[Path, str, str]]],
    message: str,
) -> None:
    committed: list[Path] = []
    try:
        for directory in sorted(handles):
            handle = handles[directory]
            if handle.standalone:
                handle.connection.commit()
                committed.append(directory)
    except sqlite3.Error as exc:
        for directory in sorted(handles):
            if directory in committed:
                continue
            handle = handles[directory]
            if handle.standalone:
                try:
                    handle.connection.rollback()
                except sqlite3.Error:
                    pass
        for directory in committed:
            handle = handles[directory]
            try:
                handle.connection.execute("BEGIN IMMEDIATE")
                for path, restore_raw, expected_raw in compensations.get(directory, ()):
                    _replace_detection(handle, path, restore_raw, expected_raw)
                handle.connection.commit()
            except Exception as restore_error:  # noqa: BLE001
                try:
                    handle.connection.rollback()
                except sqlite3.Error:
                    pass
                raise RuntimeError(
                    f"{message}，且写入回滚失败：{restore_error}"
                ) from exc
        raise RuntimeError(f"{message}，已回滚") from exc


def _saved_items(
    notifications: list[tuple[Path, Mapping[str, Any], int | None]],
):
    from . import services

    items = []
    for path, data, validated in notifications:
        item = services._build_fast_metadata_item(path)
        if validated is not None:
            item = item.model_copy(update={"validated": bool(validated)})
        items.append(services._apply_detection_data(item, dict(data)))
    return items


def _duplicate_operation(conn: sqlite3.Connection, operation_id: str) -> bool:
    if conn.execute(
        f"SELECT 1 FROM {_BATCH_TABLE} WHERE operation_id = ?",
        (operation_id,),
    ).fetchone():
        return True
    exists = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' "
        "AND name = 'feedback_ecological_operations'"
    ).fetchone()
    if not exists:
        return False
    return (
        conn.execute(
            "SELECT 1 FROM feedback_ecological_operations "
            "WHERE operation_id = ? LIMIT 1",
            (operation_id,),
        ).fetchone()
        is not None
    )


def apply_cluster_review(request: Any) -> dict[str, Any]:
    """Label selected rejected boxes in one cluster and journal the whole batch."""
    from . import services

    operation_id = _operation_id(getattr(request, "feedback_operation_id", None))
    label = _normalize_label(getattr(request, "species_name", None))
    cluster_id = str(getattr(request, "cluster_id", "") or "").strip()
    if not cluster_id:
        raise ValueError("cluster_id 不能为空")
    root = Path(str(getattr(request, "input_path", "") or "")).expanduser().resolve()
    if not root.exists():
        raise ValueError(f"输入路径不存在: {root}")
    model_path = str(
        getattr(request, "classification_model_path", None) or ""
    ).strip()
    model = _load_model(model_path) if model_path else None

    raw_ids = list(getattr(request, "observation_ids", None) or [])
    if not raw_ids:
        raise ValueError("请选择要标注的检测框")
    raw_previous = getattr(request, "previous_boxes", None)
    if raw_previous is None:
        previous_boxes: Mapping[str, Any] = {}
    elif isinstance(raw_previous, Mapping):
        previous_boxes = {}
        for key, value in raw_previous.items():
            identifier = str(key or "").strip()
            if (
                not identifier
                or not isinstance(value, (list, tuple))
                or len(value) != 4
            ):
                raise ValueError("previous_boxes 格式无效，请刷新")
            previous_boxes[identifier] = list(value)
    else:
        raise ValueError("previous_boxes 格式无效，请刷新")
    seen_ids: set[str] = set()
    seen_locations: set[tuple[str, int, tuple[float, ...] | None]] = set()
    targets_by_file: dict[Path, list[tuple[str, tuple[Path, int, list[float]]]]] = {}
    for raw_id in raw_ids:
        identifier = str(raw_id or "").strip()
        if not identifier:
            raise ValueError("检测框标识不能为空")
        if identifier in seen_ids:
            raise ValueError("检测框列表包含重复项，请刷新后重试")
        seen_ids.add(identifier)
        try:
            decoded = parse_dinov3_observation_id(identifier)
        except KeyError as exc:
            raise ValueError("检测框标识无效，请刷新后重试") from exc
        path, box_index, bbox = decoded
        if root.is_file():
            if _path_identity(path) != _path_identity(root):
                raise ValueError("检测目标不在当前文件")
        elif root.is_dir():
            if not path.is_relative_to(root):
                raise ValueError("检测目标已移出当前目录")
        else:
            raise ValueError("输入路径无效")
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"检测目标文件不存在: {path}")
        bbox_key = tuple(round(float(value), 2) for value in bbox) if len(bbox) == 4 else None
        location = (_path_identity(path), box_index, bbox_key)
        if location in seen_locations:
            raise ValueError("检测框列表包含重复框，请刷新后重试")
        seen_locations.add(location)
        targets_by_file.setdefault(path, []).append((identifier, decoded))

    with learning._write_lock() as conn:
        _ensure_batch_table(conn)
        if _duplicate_operation(conn, operation_id):
            raise ValueError("该批次操作号已使用，请勿重复提交")

        directories = [path.parent for path in targets_by_file]
        history = review_snapshot()
        with _open_camera_handles(conn, directories) as (handles, attached):
            mutations: list[_Mutation] = []
            notifications: list[tuple[Path, Mapping[str, Any], int | None]] = []
            seen_model_fingerprints: set[str] = set()
            seen_run_ids: set[str] = set()

            for path, targets in sorted(targets_by_file.items(), key=lambda item: str(item[0])):
                handle = handles[path.parent]
                raw, validated = _read_detection_row(handle, path)
                if validated:
                    raise ValueError("该文件已人工校验，不能批量标注")
                try:
                    data = json.loads(raw)
                except json.JSONDecodeError as exc:
                    raise ValueError("检测结果格式无效，请刷新") from exc
                if not isinstance(data, dict):
                    raise ValueError("检测结果格式无效，请刷新")
                if _is_whole_image_manual(data):
                    raise ValueError("该文件已有人工标注，不能批量标注")
                if data.get("sequence_pending"):
                    raise ValueError("该文件序列尚未完成，请刷新")
                issue = review_issue(
                    path,
                    data,
                    bool(validated),
                    history=history,
                )
                if issue:
                    reason = str(issue.get("reason") or "").strip()
                    raise ValueError(
                        "该文件存在标注冲突或风险，请先处理"
                        + (f"：{reason}" if reason else "")
                    )
                boxes = data.get("检测框")
                if not isinstance(boxes, list):
                    raise ValueError("检测结果格式无效，请刷新")

                targeted_indexes: set[int] = set()
                for identifier, decoded in targets:
                    try:
                        box = _locate_raw_box(boxes, identifier, decoded)
                    except (KeyError, ValueError) as exc:
                        raise ValueError("检测框不存在或已过期，请刷新") from exc
                    index = next(
                        (position for position, candidate in enumerate(boxes) if candidate is box),
                        -1,
                    )
                    if index < 0 or index in targeted_indexes:
                        raise ValueError("检测框列表包含重复或无效目标，请刷新")
                    targeted_indexes.add(index)
                    _, _decoded_index, decoded_bbox = decoded
                    current_bbox = _box_bbox(box)
                    if identifier in previous_boxes:
                        previous_bbox = previous_boxes[identifier]
                        if (
                            not current_bbox
                            or not _same_observation_bbox(
                                previous_bbox,
                                current_bbox,
                            )
                        ):
                            raise ValueError("检测框位置已改变，请刷新")
                    elif decoded_bbox:
                        if not current_bbox or not _same_observation_bbox(decoded_bbox, current_bbox):
                            raise ValueError("检测框位置已改变，请刷新")
                    elif not current_bbox:
                        raise ValueError("检测框位置无效，请刷新")
                    fingerprint, run_id = _validate_cluster_box(box, cluster_id, model)
                    seen_model_fingerprints.add(fingerprint)
                    if run_id:
                        seen_run_ids.add(run_id)
                    if label == "空":
                        from .box_restore import (
                            EMPTY_REVIEW_VERSION,
                            EMPTY_REVIEW_VERSION_KEY,
                            save_empty_original_snapshot,
                        )

                        save_empty_original_snapshot(
                            box,
                            operation_id=operation_id,
                            observation_id=identifier,
                        )
                        box[EMPTY_REVIEW_VERSION_KEY] = EMPTY_REVIEW_VERSION
                    box["物种"] = label
                    box["feedback_status"] = "confirmed"
                    box["label_source"] = "cluster_review"
                    box["cluster_review_operation"] = operation_id
                    box["learning_eligible"] = False

                if len(seen_model_fingerprints) > 1 or len(seen_run_ids) > 1:
                    raise ValueError("所选检测框不属于同一聚类运行，请刷新")
                _recompute_detection_summary(data)
                new_raw = json.dumps(data, ensure_ascii=False)
                mutations.append(
                    _Mutation(
                        path=path,
                        directory=path.parent,
                        original_raw=raw,
                        new_raw=new_raw,
                        validated=validated,
                        revision=_fingerprint(path, new_raw, validated),
                        box_count=len(targets),
                    )
                )
                notifications.append((path, data, validated))

            for mutation in mutations:
                _replace_detection(
                    handles[mutation.directory],
                    mutation.path,
                    mutation.new_raw,
                    mutation.original_raw,
                )

            changes = [
                {
                    "path": str(mutation.path),
                    "directory": str(mutation.directory),
                    "base_name": mutation.path.stem,
                    "name": mutation.path.name,
                    "original": mutation.original_raw,
                    "revision": mutation.revision,
                    "validated": mutation.validated,
                    "box_count": mutation.box_count,
                }
                for mutation in mutations
            ]
            conn.execute(
                f"INSERT INTO {_BATCH_TABLE}("
                "operation_id, model, model_fingerprint, input_path, changes, created_at"
                ") VALUES(?,?,?,?,?,?)",
                (
                    operation_id,
                    model.identity if model is not None else "",
                    sorted(seen_model_fingerprints)[0],
                    str(root),
                    json.dumps(changes, ensure_ascii=False),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            if not attached:
                compensations: dict[Path, list[tuple[Path, str, str]]] = {}
                for mutation in mutations:
                    compensations.setdefault(mutation.directory, []).append(
                        (mutation.path, mutation.original_raw, mutation.new_raw)
                    )
                _commit_standalone(handles, compensations, "批量簇标注写入失败")

            paths = [str(mutation.path) for mutation in mutations]
            return {
                "operation_id": operation_id,
                "paths": paths,
                "count": sum(mutation.box_count for mutation in mutations),
                "items": _saved_items(notifications),
                "affected_species": [],
            }


def _model_matches_request(model_request: Any, stored_identity: str) -> bool:
    from . import services

    text = str(model_request or "").strip()
    if not text:
        return False
    candidates = {_path_identity(text)}
    raw_path = Path(text).expanduser()
    if raw_path.is_file():
        candidates.add(_path_identity(raw_path))
    else:
        resolved = services._resolve_classification_model_path(text)
        if resolved is not None:
            candidates.add(_path_identity(resolved))
    return stored_identity in candidates


def revert_cluster_review(request: Any) -> dict[str, Any]:
    """Restore every file changed by one cluster review operation atomically."""
    if isinstance(request, str):
        operation_id = request.strip()
        model_request = None
    else:
        operation_id = str(
            getattr(request, "feedback_operation_id", "") or ""
        ).strip()
        model_request = getattr(request, "classification_model_path", None)
    if not operation_id.startswith("cr:"):
        raise ValueError("无效的簇标注操作号")

    with learning._write_lock() as conn:
        _ensure_batch_table(conn)
        row = conn.execute(
            f"SELECT model, changes FROM {_BATCH_TABLE} WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
        if row is None:
            raise ValueError("该簇标注记录不存在或已撤销")
        stored_model, changes_json = row[0], row[1]
        requested_model = str(model_request or "").strip()
        if requested_model and not _model_matches_request(
            requested_model,
            stored_model,
        ):
            raise ValueError("分类模型与本次簇标注不匹配")
        try:
            changes = json.loads(changes_json)
        except (TypeError, json.JSONDecodeError) as exc:
            raise ValueError("簇标注记录损坏") from exc
        if not isinstance(changes, list) or not changes:
            raise ValueError("簇标注记录损坏")

        entries: list[tuple[Path, Path, str, str, int]] = []
        seen_paths: set[str] = set()
        for change in changes:
            if not isinstance(change, Mapping):
                raise ValueError("簇标注记录损坏")
            path = Path(str(change.get("path") or "")).expanduser().resolve()
            directory = Path(str(change.get("directory") or "")).expanduser().resolve()
            if path.parent != directory or _path_identity(path) in seen_paths:
                raise ValueError("簇标注记录损坏")
            original_raw = change.get("original")
            revision = change.get("revision")
            if not isinstance(original_raw, str) or not isinstance(revision, str):
                raise ValueError("簇标注记录损坏")
            try:
                original_data = json.loads(original_raw)
            except json.JSONDecodeError as exc:
                raise ValueError("簇标注记录损坏") from exc
            if not isinstance(original_data, dict):
                raise ValueError("簇标注记录损坏")
            box_count = change.get("box_count", 1)
            if (
                isinstance(box_count, bool)
                or not isinstance(box_count, int)
                or box_count <= 0
            ):
                raise ValueError("簇标注记录损坏")
            seen_paths.add(_path_identity(path))
            entries.append((path, directory, original_raw, revision, box_count))

        directories = [entry[1] for entry in entries]
        with _open_camera_handles(conn, directories) as (handles, attached):
            mutations: list[_Mutation] = []
            notifications: list[tuple[Path, Mapping[str, Any], int | None]] = []
            for path, directory, original_raw, revision, _box_count in entries:
                handle = handles[directory]
                current_raw, validated = _read_detection_row(handle, path)
                try:
                    current_fingerprint = _fingerprint(path, current_raw, validated)
                except OSError as exc:
                    raise ValueError(f"{path.name} 已移动或不可读，无法撤销") from exc
                if current_fingerprint != revision:
                    raise ValueError(
                        f"{path.name} 已有新的标注，请先撤销更新的操作"
                    )
                original_data = json.loads(original_raw)
                mutations.append(
                    _Mutation(
                        path=path,
                        directory=directory,
                        original_raw=current_raw,
                        new_raw=original_raw,
                        validated=validated,
                        revision=revision,
                    )
                )
                notifications.append((path, original_data, validated))

            for mutation in mutations:
                _replace_detection(
                    handles[mutation.directory],
                    mutation.path,
                    mutation.new_raw,
                    mutation.original_raw,
                )
            conn.execute(
                f"DELETE FROM {_BATCH_TABLE} WHERE operation_id = ?",
                (operation_id,),
            )
            if not attached:
                compensations: dict[Path, list[tuple[Path, str, str]]] = {}
                for mutation in mutations:
                    compensations.setdefault(mutation.directory, []).append(
                        (mutation.path, mutation.original_raw, mutation.new_raw)
                    )
                _commit_standalone(
                    handles,
                    compensations,
                    "整批撤销写入失败，已恢复原标注",
                )

            paths = [str(mutation.path) for mutation in mutations]
            return {
                "operation_id": operation_id,
                "paths": paths,
                "items": _saved_items(notifications),
                "restored_count": sum(entry[4] for entry in entries),
                "affected_species": [],
            }
