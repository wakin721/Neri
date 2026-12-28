"""Atomic, reversible cluster labeling for rejected DINOv3 detection boxes."""
from __future__ import annotations

from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import cached_property
from hashlib import sha256
import json
import logging
from pathlib import Path
import re
import sqlite3
import time
from typing import Any, Mapping

from system.detection_db import get_db_path
from system.dinov3.observation_support import (
    _UNKNOWN_SPECIES,
    _box_bbox,
    _index_requested_boxes,
    _locate_raw_box_index,
    _same_observation_bbox,
    decode_saved_box_id,
    parse_dinov3_observation_id,
)
from . import batch_learning, dinov3_learning as learning
from .annotation_review import review_issue, review_snapshot
from .cluster_recovery import ClusterRecoveryJournal, RecoveryIntentRef
from .dino_feedback_service import _path_identity, _recompute_detection_summary


_BATCH_TABLE = "cluster_review_batches"
_RECEIPT_TABLE = "cluster_review_receipts"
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
    "保留原识别",
}
_OFFLINE_CAMERA_MESSAGE = "当前机位没有可写的本地识别记录"
_NO_SCOPED_REVIEW = object()

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _ModelInfo:
    path: Path
    identity: str
    fingerprints: frozenset[str]
    has_partzoom: bool
    declared_recipe: str
    supports_local_tgef: bool = False


@dataclass(frozen=True)
class _CameraHandle:
    connection: sqlite3.Connection
    prefix: str
    standalone: bool
    stored_names: dict[Path, tuple[str, str]] = field(default_factory=dict, compare=False)

    @cached_property
    def confirmed_filenames(self) -> set[str]:
        from .camera_records import _filename_key

        # Only the fallback for a missing exact flag needs this. Resolve
        # case-only renames once per camera transaction, not once per file.
        return {
            _filename_key(name)
            for (name,) in self.connection.execute(
                f"SELECT image_filename FROM {self.prefix}validation WHERE is_validated != 0"
            )
            if isinstance(name, str)
        }


@dataclass(frozen=True)
class _Mutation:
    path: Path
    directory: Path
    original_raw: str
    new_raw: str
    validated: int | None
    revision: str
    box_count: int = 1
    file_stamp: tuple[int, int] | None = None


def _ensure_batch_table(conn: sqlite3.Connection) -> None:
    conn.execute("CREATE INDEX IF NOT EXISTS idx_operations_by_operation ON operations(operation)")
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
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {_RECEIPT_TABLE}(
            operation_id TEXT PRIMARY KEY,
            apply_kind TEXT,
            apply_fingerprint TEXT,
            apply_result TEXT,
            reverted INTEGER NOT NULL DEFAULT 0,
            revert_fingerprint TEXT,
            revert_result TEXT,
            cleanup_token TEXT,
            updated_at TEXT NOT NULL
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


def _file_stamp(path: Path) -> tuple[int, int]:
    info = path.stat()
    return info.st_size, info.st_mtime_ns


def _journal_path() -> Path:
    return learning._state_root() / "cluster_review_recovery.sqlite3"


def _recovery_journal() -> ClusterRecoveryJournal:
    return ClusterRecoveryJournal(_journal_path())


def _batch_changes(mutations: list[_Mutation]) -> list[dict[str, Any]]:
    return [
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


def _request_fingerprint(action: str, **fields: Any) -> str:
    payload = {"action": action, **fields}
    try:
        canonical = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("请求参数格式无效，请刷新") from exc
    return sha256(canonical.encode("utf-8")).hexdigest()


def _apply_request_fingerprint(
    *,
    kind: str,
    cluster_id: str | None,
    operation_id: str,
    input_path: str,
    model_path: str,
    observation_ids: list[str],
    previous_boxes: Mapping[str, list[Any]],
    label: str,
    expected_feature_space: str | None = None,
    expected_feature_dimension: int | None = None,
) -> str:
    # Preserve pre-upgrade receipt identities for clients without a search snapshot.
    scope = {}
    if expected_feature_space is not None:
        scope["expected_feature_space"] = expected_feature_space
    if expected_feature_dimension is not None:
        scope["expected_feature_dimension"] = expected_feature_dimension
    return _request_fingerprint(
        kind,
        cluster_id=cluster_id,
        operation_id=operation_id,
        input_path=_path_identity(input_path),
        model_path=_path_identity(model_path) if model_path else "",
        observation_ids=observation_ids,
        previous_boxes=[
            [identifier, previous_boxes[identifier]]
            for identifier in sorted(previous_boxes)
        ],
        species_name=label,
        **scope,
    )


def _revert_request_fingerprint(
    operation_id: str,
    model_request: Any,
) -> str:
    model_text = str(model_request or "").strip()
    return _request_fingerprint(
        "revert",
        operation_id=operation_id,
        model_path=_path_identity(model_text) if model_text else "",
    )


def _receipt_row(
    conn: sqlite3.Connection,
    operation_id: str,
) -> sqlite3.Row | None:
    return conn.execute(
        f"SELECT operation_id, apply_kind, apply_fingerprint, apply_result, "
        f"reverted, revert_fingerprint, revert_result "
        f"FROM {_RECEIPT_TABLE} WHERE operation_id = ?",
        (operation_id,),
    ).fetchone()


def _encode_receipt_result(result: Mapping[str, Any]) -> str:
    # Store the acknowledgement, not a second copy of every detection and
    # candidate. A retry must not put stale boxes back into the client cache.
    return json.dumps(
        {key: value for key, value in result.items() if key != "items"},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _decode_receipt_result(raw: Any) -> dict[str, Any]:
    try:
        result = json.loads(str(raw))
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("批量标注回执损坏") from exc
    if not isinstance(result, dict) or not isinstance(result.get("paths"), list):
        raise ValueError("批量标注回执损坏")
    grouped: dict[Path, list[Path]] = {}
    for value in result["paths"]:
        if not isinstance(value, str):
            raise ValueError("批量标注回执损坏")
        path = Path(value)
        grouped.setdefault(path.parent, []).append(path)
    current: dict[str, Any] = {}
    for directory, paths in grouped.items():
        try:
            uri = _camera_db(directory).as_uri() + "?mode=ro"
            with closing(sqlite3.connect(uri, uri=True)) as db:
                handle = _CameraHandle(db, "", True)
                for path in paths:
                    detection, validated = _read_detection_row(handle, path)
                    data = json.loads(detection)
                    if isinstance(data, dict):
                        current[str(path)] = _saved_items([(path, data, validated)])[0]
        except (OSError, sqlite3.Error, ValueError) as exc:
            # The batch was already committed. An offline camera must not
            # turn a successful operation into an error on retry.
            logger.warning("Cannot reload reviewed items from %s: %s", directory, exc)
    result["items"] = [current[path] for path in result["paths"] if path in current]
    return result


def _store_apply_receipt(
    conn: sqlite3.Connection,
    operation_id: str,
    *,
    kind: str,
    fingerprint: str,
    result: Mapping[str, Any],
) -> None:
    existing = _receipt_row(conn, operation_id)
    if (
        existing is not None
        and existing["apply_fingerprint"]
        and existing["apply_fingerprint"] != fingerprint
    ):
        raise ValueError("该批次操作号已使用，请勿用于其他请求")
    if (
        existing is not None
        and existing["apply_fingerprint"] == fingerprint
        and existing["apply_result"]
    ):
        return
    payload = _encode_receipt_result(result)
    now = datetime.now(timezone.utc).isoformat()
    if existing is None:
        conn.execute(
            f"INSERT INTO {_RECEIPT_TABLE}("
            "operation_id, apply_kind, apply_fingerprint, apply_result, "
            "reverted, revert_fingerprint, revert_result, updated_at"
            ") VALUES(?,?,?,?,0,?,?,?)",
            (operation_id, kind, fingerprint, payload, None, None, now),
        )
    else:
        conn.execute(
            f"UPDATE {_RECEIPT_TABLE} SET apply_kind=?, apply_fingerprint=?, "
            "apply_result=?, updated_at=? WHERE operation_id=?",
            (kind, fingerprint, payload, now, operation_id),
        )


def _store_revert_receipt(
    conn: sqlite3.Connection,
    operation_id: str,
    *,
    fingerprint: str,
    result: Mapping[str, Any],
) -> None:
    payload = _encode_receipt_result(result)
    now = datetime.now(timezone.utc).isoformat()
    existing = _receipt_row(conn, operation_id)
    if existing is None:
        conn.execute(
            f"INSERT INTO {_RECEIPT_TABLE}("
            "operation_id, apply_kind, apply_fingerprint, apply_result, "
            "reverted, revert_fingerprint, revert_result, updated_at"
            ") VALUES(?,?,?,?,1,?,?,?)",
            (operation_id, None, None, None, fingerprint, payload, now),
        )
    else:
        conn.execute(
            f"UPDATE {_RECEIPT_TABLE} SET reverted=1, revert_fingerprint=?, "
            "revert_result=?, updated_at=? WHERE operation_id=?",
            (fingerprint, payload, now, operation_id),
        )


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
    from . import job_manager

    raw_path = Path(str(model_path or "")).expanduser()
    resolved = raw_path.resolve() if raw_path.is_file() else None
    if resolved is None:
        resolved = job_manager._resolve_classification_model_path(str(model_path or ""))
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
    supports_local_tgef = False
    if payload.get("inference_recipe") == "tgef":
        from .tgef_adaptation import supported

        supports_local_tgef = supported(payload)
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
        supports_local_tgef=supports_local_tgef,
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
        # Local TGEF fitting can change after inference. Compare the base model
        # for ownership, but keep the exact snapshot for batch checks and undo.
        if fingerprint not in model.fingerprints:
            base, _, digest = fingerprint.partition(":local:")
            if not (
                model.supports_local_tgef
                and base in model.fingerprints
                and re.fullmatch(r"[0-9a-f]{64}", digest)
            ):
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


def _validate_rejected_box(box: Mapping[str, Any]) -> None:
    if box.get("sequence_pending") is True:
        raise ValueError("该检测框的序列结果尚未完成，请刷新")
    if box.get("accepted") is True:
        raise ValueError("模型已接纳的检测框不属于拒识批量标注范围")
    if box.get("false_positive_protected") or box.get("false_positive"):
        raise ValueError("该检测框受误检保护，不能批量覆盖")
    if box.get("label_source") == "image_annotation":
        raise ValueError("该检测框已有整图人工标注，请刷新")
    feedback_status = str(box.get("feedback_status") or "").strip().casefold()
    if feedback_status not in {"", "unverified"}:
        raise ValueError("该检测框已有人工标注，请刷新后再操作")
    if _box_species(box) not in _REJECTED_BOX_SPECIES:
        raise ValueError("该检测框已有人工标注或不是拒识框")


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

    _validate_rejected_box(box)
    fingerprint = _model_matches_cluster(model, cluster, box)
    return fingerprint, run_id


def _is_whole_image_manual(data: Mapping[str, Any]) -> bool:
    return (
        data.get("最低置信度") == "人工校验"
        or isinstance(data.get("image_annotation"), Mapping)
    )


def _read_detection_row(handle: _CameraHandle, path: Path) -> tuple[str, int | None]:
    from .camera_records import _case_insensitive_paths, _filename_key, _install_filename_key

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
        if not _case_insensitive_paths():
            raise ValueError("检测结果已变更，请刷新")
        # A camera database may predate a case-only rename. Resolve its
        # original keys once and use them for the guarded update/rollback.
        _install_filename_key(handle.connection)
        matches = handle.connection.execute(
            f"SELECT base_name, image_filename, detection_json FROM {handle.prefix}detections "
            "WHERE neri_filename_key(base_name)=? AND neri_filename_key(image_filename)=? LIMIT 2",
            (_filename_key(path.stem), _filename_key(path.name)),
        ).fetchall()
        if len(matches) != 1:
            raise ValueError("检测结果已变更，请刷新")
        base_name, filename, raw = matches[0]
        handle.stored_names[path] = (base_name, filename)
        row = (raw, None)
    raw, validated = row[0], row[1]
    if validated is None and _case_insensitive_paths() and _filename_key(path.name) in handle.confirmed_filenames:
        validated = 1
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
    stored = handle.stored_names.get(path, (path.stem, path.name))
    parameters: list[Any] = [raw, int(time.time()), *stored]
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
    *,
    force_standalone: bool = False,
):
    directories = sorted({directory.expanduser().resolve() for directory in directories})
    handles: dict[Path, _CameraHandle] = {}
    standalone: list[sqlite3.Connection] = []
    try:
        if not force_standalone and len(directories) <= _MAX_ATTACHED_CAMERAS:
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
            camera_conn.execute("PRAGMA synchronous=FULL")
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
    from . import job_manager

    items = []
    for path, data, validated in notifications:
        item = job_manager._build_fast_metadata_item(path)
        if validated is not None:
            item = item.model_copy(update={"validated": bool(validated)})
        items.append(job_manager._apply_detection_data(item, dict(data)))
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


def _validated_flag(value: Any) -> int | None:
    if value is None:
        return None
    if value in (0, 1, False, True):
        return int(bool(value))
    raise ValueError("批量标注恢复记录损坏")


def _parse_recovery_changes(
    payload: Mapping[str, Any],
    *,
    state_key: str,
) -> list[dict[str, Any]]:
    changes = payload.get("changes")
    if not isinstance(changes, list) or not changes:
        raise ValueError("批量标注恢复记录损坏")
    entries = []
    seen_paths: set[str] = set()
    for change in changes:
        if not isinstance(change, Mapping):
            raise ValueError("批量标注恢复记录损坏")
        path = Path(str(change.get("path") or "")).expanduser().resolve()
        directory = Path(str(change.get("directory") or "")).expanduser().resolve()
        if path.parent != directory or _path_identity(path) in seen_paths:
            raise ValueError("批量标注恢复记录损坏")
        original = change.get("original")
        state_raw = change.get(state_key)
        stamp = change.get("file_stamp")
        if (
            not isinstance(original, str)
            or not isinstance(state_raw, str)
            or not isinstance(stamp, (list, tuple))
            or len(stamp) != 2
            or any(isinstance(value, bool) or not isinstance(value, int) for value in stamp)
        ):
            raise ValueError("批量标注恢复记录损坏")
        try:
            original_data = json.loads(original)
            state_data = json.loads(state_raw)
        except json.JSONDecodeError as exc:
            raise ValueError("批量标注恢复记录损坏") from exc
        if not isinstance(original_data, dict) or not isinstance(state_data, dict):
            raise ValueError("批量标注恢复记录损坏")
        box_count = change.get("box_count", 1)
        if (
            isinstance(box_count, bool)
            or not isinstance(box_count, int)
            or box_count <= 0
        ):
            raise ValueError("批量标注恢复记录损坏")
        seen_paths.add(_path_identity(path))
        entries.append(
            {
                "path": path,
                "directory": directory,
                "base_name": path.stem,
                "name": path.name,
                "original": original,
                "state": state_raw,
                "file_stamp": (stamp[0], stamp[1]),
                "validated": _validated_flag(change.get("validated")),
                "box_count": box_count,
            }
        )
    return entries


def _unavailable_recovery_directories(
    directories: list[Path],
) -> list[Path]:
    unavailable: list[Path] = []
    for directory in sorted(
        {directory.expanduser().resolve() for directory in directories}
    ):
        try:
            if not directory.is_dir():
                raise OSError("机位目录不可用")
            db_path = _camera_db(directory)
            with closing(
                sqlite3.connect(
                    db_path.as_uri() + "?mode=rw",
                    uri=True,
                    timeout=0.5,
                )
            ) as db:
                db.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        except (ValueError, OSError, sqlite3.Error):
            unavailable.append(directory)
    return unavailable


def _offline_warning(
    operation_id: str,
    directories: list[Path],
) -> str:
    names = "、".join(str(directory) for directory in directories[:3])
    if len(directories) > 3:
        names += f" 等 {len(directories)} 个机位"
    return f"上次批量标注 {operation_id} 的机位暂不可用，已保留待恢复记录：{names}"


def _recovery_result(
    operation_id: str,
    entries: list[dict[str, Any]],
    *,
    count_key: str,
) -> dict[str, Any]:
    return {
        "operation_id": operation_id,
        "paths": [str(entry["path"]) for entry in entries],
        count_key: sum(entry["box_count"] for entry in entries),
        "affected_species": [],
    }


def _store_recovered_apply_receipt(
    conn: sqlite3.Connection,
    operation_id: str,
    payload: Mapping[str, Any],
    entries: list[dict[str, Any]],
) -> None:
    fingerprint = payload.get("request_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        return
    existing = _receipt_row(conn, operation_id)
    if (
        existing is not None
        and existing["apply_fingerprint"] == fingerprint
        and existing["apply_result"]
    ):
        return
    kind = str(payload.get("request_kind") or "recovery")
    result = _recovery_result(
        operation_id,
        entries,
        count_key="count",
    )
    _store_apply_receipt(
        conn,
        operation_id,
        kind=kind,
        fingerprint=fingerprint,
        result=result,
    )


def _store_recovered_revert_receipt(
    conn: sqlite3.Connection,
    operation_id: str,
    payload: Mapping[str, Any],
    entries: list[dict[str, Any]],
) -> None:
    fingerprint = payload.get("request_fingerprint")
    if not isinstance(fingerprint, str) or not fingerprint:
        return
    existing = _receipt_row(conn, operation_id)
    if (
        existing is not None
        and existing["revert_fingerprint"] == fingerprint
        and existing["revert_result"]
    ):
        return
    result = _recovery_result(
        operation_id,
        entries,
        count_key="restored_count",
    )
    _store_revert_receipt(
        conn,
        operation_id,
        fingerprint=fingerprint,
        result=result,
    )


def _cleanup_intent(journal: ClusterRecoveryJournal, ref: RecoveryIntentRef) -> None:
    try:
        journal.delete(ref)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not clean committed review intent %s: %s", ref.operation_id, exc)
        # Commit has returned, so this particular intent must only be
        # removed, never replayed over a later edit. The journal itself
        # might be locked; record the token in the separate receipt DB.
        try:
            with learning._write_lock(durable=True) as conn:
                conn.execute(
                    f"UPDATE {_RECEIPT_TABLE} SET cleanup_token=? WHERE operation_id=?",
                    (ref.token, ref.operation_id),
                )
        except Exception:  # noqa: BLE001
            logger.exception("Cannot record pending cleanup for %s", ref.operation_id)


def _cleanup_recovered_intents(
    journal: ClusterRecoveryJournal,
    recovered: list[dict[str, Any]],
) -> None:
    for item in recovered:
        if item.get("token"):
            _cleanup_intent(journal, RecoveryIntentRef(item["operation_id"], item["token"]))
        batch_learning.notify(item["payload"].get("learning_model"))


def _current_file_stamp(path: Path) -> tuple[int, int] | None:
    if path.is_symlink() or not path.is_file():
        return None
    try:
        return _file_stamp(path)
    except OSError:
        return None


def _conflict_warning(
    operation_id: str,
    message: str,
    paths: list[Path],
) -> str:
    names = "、".join(path.name for path in paths[:3])
    if len(paths) > 3:
        names += f" 等 {len(paths)} 个文件"
    return f"上次批量标注 {operation_id} {message}：{names}"


def _recovery_batch_entry(
    entry: Mapping[str, Any],
    *,
    revision: str,
    conflict: str = "",
) -> dict[str, Any]:
    result = {
        "path": str(entry["path"]),
        "directory": str(entry["directory"]),
        "base_name": str(entry["base_name"]),
        "name": str(entry["name"]),
        "original": entry["original"],
        "revision": revision,
        "validated": entry["validated"],
        "box_count": entry["box_count"],
    }
    if conflict:
        result["conflict"] = conflict
    return result


def _existing_batch_changes(
    row: sqlite3.Row | None,
) -> dict[str, dict[str, Any]]:
    if row is None:
        return {}
    try:
        changes = json.loads(row["changes"])
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("簇标注记录损坏") from exc
    if not isinstance(changes, list):
        raise ValueError("簇标注记录损坏")
    result: dict[str, dict[str, Any]] = {}
    for change in changes:
        if not isinstance(change, Mapping):
            raise ValueError("簇标注记录损坏")
        raw_path = change.get("path")
        if not isinstance(raw_path, str) or not raw_path:
            raise ValueError("簇标注记录损坏")
        path = Path(raw_path).expanduser().resolve()
        result[_path_identity(path)] = dict(change)
    return result


def _recover_apply_intent(
    conn: sqlite3.Connection,
    operation_id: str,
    payload: Mapping[str, Any],
) -> str:
    batch_exists = conn.execute(
        f"SELECT 1 FROM {_BATCH_TABLE} WHERE operation_id = ?",
        (operation_id,),
    ).fetchone() is not None
    entries = _parse_recovery_changes(payload, state_key="new")
    directories = [entry["directory"] for entry in entries]
    with _open_camera_handles(conn, directories, force_standalone=True) as (handles, _):
        states: list[tuple[str, dict[str, Any]]] = []
        blocked: list[Path] = []
        for entry in entries:
            path = entry["path"]
            try:
                current_raw, validated = _read_detection_row(handles[path.parent], path)
            except (ValueError, OSError):
                states.append(("conflict", entry))
                blocked.append(path)
                continue
            stamp_matches = _current_file_stamp(path) == entry["file_stamp"]
            preimage = (
                current_raw == entry["original"]
                and validated == entry["validated"]
            )
            applied = (
                current_raw == entry["state"]
                and validated == entry["validated"]
            )
            if preimage and stamp_matches:
                states.append(("pending", entry))
            elif applied and stamp_matches:
                states.append(("applied", entry))
            elif current_raw == entry["state"]:
                # The raw payload is this operation's write. Revert only that
                # database row while preserving validation and file changes.
                states.append(("rollback", entry))
                blocked.append(path)
            else:
                states.append(("conflict", entry))
                blocked.append(path)

        if not blocked and not batch_exists and not any(
            state == "applied" for state, _entry in states
        ):
            return ""

        compensations: dict[Path, list[tuple[Path, str, str]]] = {}
        if blocked:
            for state, entry in states:
                if state not in {"applied", "rollback"}:
                    continue
                path = entry["path"]
                _replace_detection(
                    handles[path.parent],
                    path,
                    entry["original"],
                    entry["state"],
                )
                compensations.setdefault(path.parent, []).append(
                    (path, entry["state"], entry["original"])
                )
            _commit_standalone(
                handles,
                compensations,
                "批量标注恢复回滚失败",
            )
            if batch_exists:
                batch_learning.revert(conn, operation_id, recovery=True)
                conn.execute(
                    f"DELETE FROM {_BATCH_TABLE} WHERE operation_id = ?",
                    (operation_id,),
                )
            # The main DB might have committed before the attached cameras.
            # A compensated operation must not keep a success receipt.
            conn.execute(
                f"DELETE FROM {_RECEIPT_TABLE} WHERE operation_id=? AND reverted=0",
                (operation_id,),
            )
            return _conflict_warning(
                operation_id,
                "遇到其他修改，已保留并撤回可恢复项",
                blocked,
            )

        for state, entry in states:
            if state != "pending":
                continue
            path = entry["path"]
            _replace_detection(
                handles[path.parent],
                path,
                entry["state"],
                entry["original"],
            )
            compensations.setdefault(path.parent, []).append(
                (path, entry["original"], entry["state"])
            )
        _commit_standalone(
            handles,
            compensations,
            "批量标注恢复提交失败",
        )

    if not batch_exists:
        manifest = payload.get("learning_model")
        if manifest and Path(manifest).is_file() and learning._key(manifest) == payload.get("learning_key"):
            batch_learning.stage(
                conn, manifest, payload["input_path"], operation_id,
                ((entry["path"], json.loads(entry["state"]), entry["validated"]) for entry in entries),
            )
        batch_changes = [
            _recovery_batch_entry(
                entry,
                revision=_fingerprint(
                    entry["path"],
                    entry["state"],
                    entry["validated"],
                    entry["file_stamp"],
                ),
            )
            for entry in entries
        ]
        conn.execute(
            f"INSERT INTO {_BATCH_TABLE}("
            "operation_id, model, model_fingerprint, input_path, changes, created_at"
            ") VALUES(?,?,?,?,?,?)",
            (
                operation_id,
                str(payload.get("model") or ""),
                str(payload.get("model_fingerprint") or ""),
                str(payload.get("input_path") or ""),
                json.dumps(batch_changes, ensure_ascii=False),
                str(
                    payload.get("created_at")
                    or datetime.now(timezone.utc).isoformat()
                ),
            ),
        )
    _store_recovered_apply_receipt(conn, operation_id, payload, entries)
    return ""


def _recover_revert_intent(
    conn: sqlite3.Connection,
    operation_id: str,
    payload: Mapping[str, Any],
) -> str:
    batch_row = conn.execute(
        f"SELECT model, model_fingerprint, input_path, changes, created_at "
        f"FROM {_BATCH_TABLE} WHERE operation_id = ?",
        (operation_id,),
    ).fetchone()
    existing_changes = _existing_batch_changes(batch_row)
    entries = _parse_recovery_changes(payload, state_key="applied")
    directories = [entry["directory"] for entry in entries]
    conflicts: list[Path] = []
    retained_changes: list[dict[str, Any]] = []
    compensations: dict[Path, list[tuple[Path, str, str]]] = {}
    with _open_camera_handles(conn, directories, force_standalone=True) as (handles, _):
        for entry in entries:
            path = entry["path"]
            try:
                current_raw, validated = _read_detection_row(handles[path.parent], path)
            except (ValueError, OSError):
                conflicts.append(path)
                existing = existing_changes.get(_path_identity(path))
                if existing is not None:
                    retained = dict(existing)
                    retained["conflict"] = "unavailable"
                else:
                    retained = _recovery_batch_entry(
                        entry,
                        revision=_fingerprint(
                            path,
                            entry["state"],
                            entry["validated"],
                            entry["file_stamp"],
                        ),
                        conflict="unavailable",
                    )
                retained_changes.append(retained)
                continue
            if current_raw == entry["original"]:
                continue
            current_stamp = _current_file_stamp(path)
            stamp_matches = current_stamp == entry["file_stamp"]
            if (
                current_raw == entry["state"]
                and validated == entry["validated"]
                and stamp_matches
            ):
                _replace_detection(
                    handles[path.parent],
                    path,
                    entry["original"],
                    entry["state"],
                )
                compensations.setdefault(path.parent, []).append(
                    (path, entry["state"], entry["original"])
                )
                continue
            existing = existing_changes.get(_path_identity(path))
            if (
                current_raw == entry["state"]
                and validated == entry["validated"]
                and current_stamp is not None
            ):
                retained = _recovery_batch_entry(
                    entry,
                    revision=_fingerprint(
                        path,
                        entry["state"],
                        entry["validated"],
                        current_stamp,
                    ),
                    conflict="file_changed",
                )
            elif existing is not None:
                retained = dict(existing)
                retained["conflict"] = "detection_changed"
            else:
                retained = _recovery_batch_entry(
                    entry,
                    revision=_fingerprint(
                        path,
                        entry["state"],
                        entry["validated"],
                        entry["file_stamp"],
                    ),
                    conflict="detection_changed",
                )
            conflicts.append(path)
            retained_changes.append(retained)
        _commit_standalone(
            handles,
            compensations,
            "批量撤销恢复失败",
        )
    # Do not keep supervision from a rolled-back or conflicted review.
    batch_learning.revert(conn, operation_id, recovery=True)
    if retained_changes:
        conn.execute(
            f"UPDATE {_RECEIPT_TABLE} SET reverted=0, revert_fingerprint=NULL, "
            "revert_result=NULL WHERE operation_id=?",
            (operation_id,),
        )
        if batch_row is None:
            conn.execute(
                f"INSERT INTO {_BATCH_TABLE}("
                "operation_id, model, model_fingerprint, input_path, changes, created_at"
                ") VALUES(?,?,?,?,?,?)",
                (
                    operation_id,
                    str(payload.get("model") or ""),
                    str(payload.get("model_fingerprint") or ""),
                    str(payload.get("input_path") or ""),
                    json.dumps(retained_changes, ensure_ascii=False),
                    str(
                        payload.get("created_at")
                        or datetime.now(timezone.utc).isoformat()
                    ),
                ),
            )
        else:
            conn.execute(
                f"UPDATE {_BATCH_TABLE} SET changes = ? WHERE operation_id = ?",
                (
                    json.dumps(retained_changes, ensure_ascii=False),
                    operation_id,
                ),
            )
    else:
        conn.execute(
            f"DELETE FROM {_BATCH_TABLE} WHERE operation_id = ?",
            (operation_id,),
        )
        _store_recovered_revert_receipt(conn, operation_id, payload, entries)
    if conflicts:
        return _conflict_warning(
            operation_id,
            "撤销时遇到其他修改，已保留冲突条目",
            conflicts,
        )
    return ""


def _recover_pending_locked(
    conn: sqlite3.Connection,
    journal: ClusterRecoveryJournal,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    recovered: list[dict[str, Any]] = []
    deferred: list[dict[str, Any]] = []
    for intent in journal.pending():
        operation_id = intent["operation_id"]
        kind = intent["kind"]
        payload = intent["payload"]
        if conn.execute(
            f"SELECT 1 FROM {_RECEIPT_TABLE} WHERE operation_id=? AND cleanup_token=?",
            (operation_id, intent["token"]),
        ).fetchone():
            recovered.append({**intent, "warning": ""})
            continue
        if kind not in {"apply", "revert"}:
            raise ValueError("批量标注恢复记录损坏")
        entries = _parse_recovery_changes(
            payload,
            state_key="new" if kind == "apply" else "applied",
        )
        directories = sorted(
            {entry["directory"] for entry in entries}
        )
        unavailable = _unavailable_recovery_directories(directories)
        if unavailable:
            warning = _offline_warning(operation_id, unavailable)
            logger.warning("%s", warning)
            deferred.append(
                {
                    **intent,
                    "warning": warning,
                    "directories": directories,
                    "unavailable": unavailable,
                }
            )
            continue
        conn.execute("SAVEPOINT cluster_review_recovery_intent")
        try:
            if kind == "apply":
                warning = _recover_apply_intent(conn, operation_id, payload)
            else:
                warning = _recover_revert_intent(conn, operation_id, payload)
        except (OSError, sqlite3.Error) as exc:
            conn.execute("ROLLBACK TO cluster_review_recovery_intent")
            conn.execute("RELEASE cluster_review_recovery_intent")
            warning = (
                f"上次批量标注 {operation_id} 的机位暂不可用，"
                f"已保留待恢复记录：{exc}"
            )
            logger.warning("%s", warning)
            deferred.append(
                {
                    **intent,
                    "warning": warning,
                    "directories": directories,
                    "unavailable": directories,
                }
            )
            continue
        except ValueError as exc:
            conn.execute("ROLLBACK TO cluster_review_recovery_intent")
            conn.execute("RELEASE cluster_review_recovery_intent")
            if str(exc) != _OFFLINE_CAMERA_MESSAGE:
                raise
            warning = _offline_warning(operation_id, directories)
            logger.warning("%s", warning)
            deferred.append(
                {
                    **intent,
                    "warning": warning,
                    "directories": directories,
                    "unavailable": directories,
                }
            )
            continue
        except BaseException:
            conn.execute("ROLLBACK TO cluster_review_recovery_intent")
            conn.execute("RELEASE cluster_review_recovery_intent")
            raise
        else:
            conn.execute("RELEASE cluster_review_recovery_intent")
        recovered.append({**intent, "warning": warning})
    return recovered, deferred


def _recover_before_mutation(
    conn: sqlite3.Connection,
    journal: ClusterRecoveryJournal,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    recovered, deferred = _recover_pending_locked(conn, journal)
    if recovered:
        conn.commit()
        _cleanup_recovered_intents(journal, recovered)
        warnings = [item["warning"] for item in recovered if item["warning"]]
        if warnings:
            raise ValueError("；".join(warnings))
        conn.execute("BEGIN IMMEDIATE")
    return recovered, deferred


def _raise_if_deferred_blocks(
    deferred: list[dict[str, Any]],
    operation_id: str,
    directories: list[Path],
) -> None:
    if not deferred:
        return
    targets = {directory.expanduser().resolve() for directory in set(directories)}
    for item in deferred:
        if item["operation_id"] == operation_id:
            raise ValueError(
                f"上次批量标注 {operation_id} 尚未恢复，请等待机位恢复后重试"
            )
        overlap = targets.intersection(item["directories"])
        if overlap:
            names = "、".join(str(path) for path in sorted(overlap)[:3])
            if len(overlap) > 3:
                names += f" 等 {len(overlap)} 个机位"
            raise ValueError(
                f"上次批量标注 {item['operation_id']} 尚未恢复，"
                f"当前机位暂不可写入：{names}"
            )


def recover_pending_reviews() -> dict[str, Any]:
    """Finish interrupted cluster reviews before accepting another change."""
    if not ClusterRecoveryJournal.has_pending(_journal_path()):
        return {"recovered": []}
    journal = _recovery_journal()
    with learning._write_lock(durable=True) as conn:
        _ensure_batch_table(conn)
        recovered, deferred = _recover_pending_locked(conn, journal)
    _cleanup_recovered_intents(journal, recovered)
    result: dict[str, Any] = {
        "recovered": [
            {
                "operation_id": item["operation_id"],
                "kind": item["kind"],
                "warning": item["warning"],
            }
            for item in recovered
        ]
    }
    if deferred:
        result["deferred"] = [
            {
                "operation_id": item["operation_id"],
                "kind": item["kind"],
                "warning": item["warning"],
                "unavailable_directories": [
                    str(directory) for directory in item["unavailable"]
                ],
            }
            for item in deferred
        ]
    return result


def apply_cluster_review(request: Any) -> dict[str, Any]:
    """Label selected rejected boxes in one cluster and journal the whole batch."""
    cluster_id = str(getattr(request, "cluster_id", "") or "").strip()
    if not cluster_id:
        raise ValueError("cluster_id 不能为空")
    return _apply_review_batch(request, cluster_id=cluster_id)


def apply_similar_review(request: Any) -> dict[str, Any]:
    """Atomically label rejected boxes selected from similar-rejection search (multi-cluster + noise)."""
    return _apply_review_batch(request, cluster_id=None)


def apply_scoped_review(request: Any) -> dict[str, Any]:
    """Atomically apply one explicit manual-review scope."""
    return _apply_review_batch(
        request,
        cluster_id=None,
        scoped_scope=getattr(request, "scope", None),
    )


def _apply_review_batch(
    request: Any,
    *,
    cluster_id: str | None,
    scoped_scope: Any = _NO_SCOPED_REVIEW,
) -> dict[str, Any]:
    from . import job_manager

    operation_id = _operation_id(getattr(request, "feedback_operation_id", None))
    scoped_requested = scoped_scope is not _NO_SCOPED_REVIEW
    label = (
        ""
        if scoped_requested
        else _normalize_label(getattr(request, "species_name", None))
    )
    root_text = str(getattr(request, "input_path", "") or "").strip()
    model_path = str(
        getattr(request, "classification_model_path", None) or ""
    ).strip()

    raw_ids = list(getattr(request, "observation_ids", None) or [])
    if not raw_ids:
        raise ValueError("请选择要标注的检测框")
    raw_previous = getattr(request, "previous_boxes", None)
    if raw_previous is None:
        previous_boxes: dict[str, list[Any]] = {}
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
    ordered_ids: list[str] = []
    for raw_id in raw_ids:
        identifier = str(raw_id or "").strip()
        if not identifier:
            raise ValueError("检测框标识不能为空")
        if identifier in seen_ids:
            raise ValueError("检测框列表包含重复项，请刷新后重试")
        seen_ids.add(identifier)
        ordered_ids.append(identifier)

    # A retained label and explicit same-frame discards share validation,
    # transaction, undo snapshot and retry identity.
    raw_empty = list(getattr(request, "empty_observation_ids", None) or [])
    empty_ids = set(raw_empty)
    if empty_ids and (
        len(empty_ids) != len(raw_empty) or not empty_ids < seen_ids
        or (scoped_requested and scoped_scope not in {"animals", "rejected"})
    ):
        raise ValueError("重叠框标空范围无效，请重新核对")
    scoped = None
    scoped_policy = None
    if scoped_requested:
        from . import scoped_review as scoped_policy

        scoped = scoped_policy.parse_request(
            request,
            ordered_ids,
            previous_boxes=previous_boxes,
        )
        previous_boxes = scoped.previous_boxes
        label = scoped.label

    if cluster_id is not None:
        kind = "cluster_review"
        label_source = "cluster_review"
    elif scoped is not None:
        kind = "scoped_review"
        label_source = "scoped_review"
    else:
        kind = "similar_review"
        label_source = "similar_review"

    if scoped is not None:
        request_fingerprint = _request_fingerprint(
            "scoped_review",
            cluster_id=None,
            operation_id=operation_id,
            input_path=_path_identity(root_text),
            model_path=_path_identity(model_path) if model_path else "",
            observation_ids=ordered_ids,
            previous_boxes=[
                [identifier, previous_boxes[identifier]]
                for identifier in sorted(previous_boxes)
            ],
            previous_species=[
                [identifier, scoped.previous_species[identifier]]
                for identifier in sorted(scoped.previous_species)
            ],
            previous_tracks=[
                [identifier, scoped.previous_tracks[identifier]]
                for identifier in sorted(scoped.previous_tracks)
            ],
            species_name=label,
            scope=scoped.scope,
        )
    else:
        request_fingerprint = _apply_request_fingerprint(
            kind=kind,
            cluster_id=cluster_id,
            operation_id=operation_id,
            input_path=root_text,
            model_path=model_path,
            observation_ids=ordered_ids,
            previous_boxes=previous_boxes,
            label=label,
            expected_feature_space=getattr(request, "expected_feature_space", None),
            expected_feature_dimension=getattr(request, "expected_feature_dimension", None),
        )

    if empty_ids:
        if label == "空":
            raise ValueError("重叠框需要明确的保留物种")
        request_fingerprint = _request_fingerprint(
            "overlap", batch=request_fingerprint, empty_ids=sorted(empty_ids)
        )
    journal = _recovery_journal()
    intent_ref: RecoveryIntentRef | None = None
    with learning._write_lock(durable=True) as conn:
        _ensure_batch_table(conn)
        _recovered, deferred = _recover_before_mutation(conn, journal)
        _raise_if_deferred_blocks(deferred, operation_id, [])
        receipt = _receipt_row(conn, operation_id)
        if receipt is not None:
            if receipt["apply_fingerprint"] == request_fingerprint:
                if receipt["reverted"]:
                    raise ValueError("该批次操作已撤销，请刷新")
                if not receipt["apply_result"]:
                    raise ValueError("批量标注回执损坏")
                return _decode_receipt_result(receipt["apply_result"])
            raise ValueError("该批次操作号已使用，请勿用于其他请求")
        if _duplicate_operation(conn, operation_id):
            raise ValueError("该批次操作号已使用，请勿重复提交")

        decoded_targets: list[
            tuple[str, tuple[Path, int, list[float]]]
        ] = []
        resolved_paths: dict[str, Path] = {}
        for identifier in ordered_ids:
            try:
                decode = decode_saved_box_id if cluster_id is None else parse_dinov3_observation_id
                decoded = decode(identifier, resolved_paths=resolved_paths)
                if decoded is None:
                    raise KeyError(identifier)
            except KeyError as exc:
                raise ValueError("检测框标识无效，请刷新后重试") from exc
            decoded_targets.append((identifier, decoded))
        _raise_if_deferred_blocks(
            deferred,
            operation_id,
            [decoded[0].parent for _identifier, decoded in decoded_targets],
        )

        root = Path(root_text).expanduser().resolve()
        if not root.exists():
            raise ValueError(f"输入路径不存在: {root}")
        seen_locations: set[tuple[str, int, tuple[float, ...] | None]] = set()
        targets_by_file: dict[Path, list[tuple[str, tuple[Path, int, list[float]]]]] = {}
        identities: dict[Path, str] = {}
        single_input = root.is_file()
        if not single_input and not root.is_dir():
            raise ValueError("输入路径无效")
        for identifier, decoded in decoded_targets:
            path, box_index, bbox = decoded
            if path not in identities:
                identities[path] = _path_identity(path)
                if single_input:
                    if identities[path] != _path_identity(root):
                        raise ValueError("检测目标不在当前文件")
                elif not path.is_relative_to(root):
                    raise ValueError("检测目标已移出当前目录")
                if not path.is_file() or path.is_symlink():
                    raise ValueError(f"检测目标文件不存在: {path}")
            bbox_key = tuple(round(float(value), 2) for value in bbox) if len(bbox) == 4 else None
            location = (identities[path], box_index, bbox_key)
            if location in seen_locations:
                raise ValueError("检测框列表包含重复框，请刷新后重试")
            seen_locations.add(location)
            targets_by_file.setdefault(path, []).append((identifier, decoded))

        model = _load_model(model_path) if model_path else None
        learning_model = model.path if model and model.supports_local_tgef else None
        from .camera_records import (
            insert_review_copy, prepare_review_rows, review_snapshot_rows, upgrade_review_schema,
        )

        upgrades: set[Path] = set()
        copies = prepare_review_rows(targets_by_file, upgrades=upgrades)
        directories = [path.parent for path in targets_by_file]
        history = review_snapshot()
        snapshot = review_snapshot_rows(targets_by_file, copies) if upgrades else None

        def open_for_write(stack):
            handles, attached = stack.enter_context(_open_camera_handles(conn, directories))
            for directory in upgrades:
                handle = handles[directory]
                upgrade_review_schema(handle.connection, handle.prefix)
            for path, raw in copies.items():
                handle = handles[path.parent]
                insert_review_copy(handle.connection, handle.prefix, path, raw)
            return handles, attached

        with ExitStack() as stack:
            if snapshot is None:
                handles, attached = open_for_write(stack)
            mutations: list[_Mutation] = []
            notifications: list[tuple[Path, Mapping[str, Any], int | None]] = []
            seen_model_fingerprints: set[str] = set()
            seen_run_ids: set[str] = set()
            prepared_files: list[
                tuple[
                    Path,
                    str,
                    dict[str, Any],
                    int | None,
                    list[tuple[str, dict[str, Any]]],
                    tuple[int, int],
                ]
            ] = []
            selected_boxes: dict[str, dict[str, Any]] = {}
            selected_records: dict[str, tuple[dict[str, Any], int]] = {}
            scoped_targets: dict[str, str] = {}
            scoped_track_paths: set[Path] = set()
            scoped_tracks: set[str] = set()

            for path, targets in sorted(targets_by_file.items(), key=lambda item: str(item[0])):
                raw, validated = (snapshot[path] if snapshot is not None
                                  else _read_detection_row(handles[path.parent], path))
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
                selected_for_file: list[tuple[str, dict[str, Any]]] = []
                positions = _index_requested_boxes(boxes, {identifier for identifier, _ in targets})
                for identifier, decoded in targets:
                    try:
                        index = _locate_raw_box_index(
                            boxes, identifier, decoded, positions, allow_opaque_legacy=cluster_id is None,
                        )
                    except (KeyError, ValueError) as exc:
                        raise ValueError("检测框不存在或已过期，请刷新") from exc
                    if index in targeted_indexes:
                        raise ValueError("检测框列表包含重复或无效目标，请刷新")
                    box = boxes[index]
                    targeted_indexes.add(index)
                    if scoped is not None:
                        scoped_targets[identifier] = scoped_policy.validate_box(
                            scoped,
                            identifier,
                            box,
                            path=path,
                        )
                        if scoped.scope == "track":
                            scoped_track_paths.add(path)
                            scoped_tracks.add(scoped_policy.box_track_id(box))
                    else:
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
                        if cluster_id is not None:
                            fingerprint, run_id = _validate_cluster_box(box, cluster_id, model)
                            seen_model_fingerprints.add(fingerprint)
                            if run_id:
                                seen_run_ids.add(run_id)
                        else:
                            _validate_rejected_box(box)
                            cluster_meta = box.get("rejection_cluster")
                            cluster_fp = cluster_meta.get("model_fingerprint") if isinstance(cluster_meta, Mapping) else None
                            fp = str(cluster_fp or box.get("model_fingerprint") or "").strip()
                            if fp:
                                seen_model_fingerprints.add(fp)
                            selected_boxes[identifier] = box
                            selected_records[identifier] = (data, index)
                    selected_for_file.append((identifier, box))

                if scoped is not None and scoped.scope == "complete":
                    scoped_policy.validate_complete_file(data, targeted_indexes)
                prepared_files.append(
                    (path, raw, data, validated, selected_for_file, _file_stamp(path))
                )

            if empty_ids:
                frames = {(box.get("frame_index"), box.get("timestamp") if box.get("frame_index") is None else None)
                          for _, _, _, _, entries, _ in prepared_files for _, box in entries}
                if len(prepared_files) != 1 or len(frames) != 1:
                    raise ValueError("重叠框必须在同一文件的同一帧")
            if cluster_id is not None and (
                len(seen_model_fingerprints) > 1 or len(seen_run_ids) > 1
            ):
                raise ValueError("所选检测框不属于同一聚类运行，请刷新")
            if scoped is not None and scoped.scope == "track":
                scoped_policy.validate_track_selection(scoped_track_paths, scoped_tracks)
            if cluster_id is None and scoped is None:
                from . import rejection_search

                rejection_search.validate_similar_selection(
                    request,
                    [selected_boxes[identifier] for identifier in ordered_ids],
                    records=selected_records,
                )

            if snapshot is not None:
                # Only a fully validated request may create a canonical DB.
                # Recheck its rows under the same locks used for mutation.
                from system.detection_db import init_db
                for directory in upgrades:
                    db = Path(get_db_path(str(directory)))
                    if not db.is_file():
                        init_db(str(db))
                handles, attached = open_for_write(stack)
                for path, before in snapshot.items():
                    if _read_detection_row(handles[path.parent], path) != before:
                        raise ValueError("检测结果已变更，请刷新")

            for path, raw, data, validated, selected_for_file, stamp in prepared_files:
                for identifier, box in selected_for_file:
                    target_species = scoped_targets[identifier] if scoped is not None else label
                    if identifier in empty_ids:
                        target_species = "空"
                    if target_species == "空":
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
                    box["物种"] = target_species
                    box["feedback_status"] = "confirmed"
                    box["label_source"] = label_source
                    box["cluster_review_operation"] = operation_id
                    box["learning_eligible"] = learning_model is not None and batch_learning.eligible(path, box)
                    if box["learning_eligible"] and not box.get("observation_id"):
                        box["observation_id"] = identifier
                _recompute_detection_summary(data)
                new_raw = json.dumps(data, ensure_ascii=False)
                mutations.append(
                    _Mutation(
                        path=path,
                        directory=path.parent,
                        original_raw=raw,
                        new_raw=new_raw,
                        validated=validated,
                        revision=_fingerprint(path, new_raw, validated, stamp),
                        box_count=len(selected_for_file),
                        file_stamp=stamp,
                    )
                )
                notifications.append((path, data, validated))

            if learning_model and not batch_learning.stage(
                conn, learning_model, root, operation_id, notifications,
            ):
                learning_model = None
            changes = _batch_changes(mutations)
            model_identity = model.identity if model is not None else ""
            model_fingerprint = (
                sorted(seen_model_fingerprints)[0] if seen_model_fingerprints else ""
            )
            created_at = datetime.now(timezone.utc).isoformat()
            intent_token = journal.put(
                operation_id,
                "apply",
                {
                    "model": model_identity,
                    "learning_model": str(learning_model) if learning_model else None,
                    "learning_key": learning._key(learning_model) if learning_model else None,
                    "model_fingerprint": model_fingerprint,
                    "input_path": str(root),
                    "created_at": created_at,
                    "request_kind": kind,
                    "request_fingerprint": request_fingerprint,
                    "changes": [
                        {
                            **change,
                            "new": mutation.new_raw,
                            "file_stamp": list(mutation.file_stamp or ()),
                        }
                        for change, mutation in zip(changes, mutations)
                    ],
                },
            )
            if not intent_token:
                intent_token = journal.last_token(operation_id)
            intent_ref = RecoveryIntentRef(operation_id, intent_token)
            for mutation in mutations:
                _replace_detection(
                    handles[mutation.directory],
                    mutation.path,
                    mutation.new_raw,
                    mutation.original_raw,
                )
            if not attached:
                compensations: dict[Path, list[tuple[Path, str, str]]] = {}
                for mutation in mutations:
                    compensations.setdefault(mutation.directory, []).append(
                        (mutation.path, mutation.original_raw, mutation.new_raw)
                    )
                _commit_standalone(handles, compensations, "批量簇标注写入失败")
            conn.execute(
                f"INSERT INTO {_BATCH_TABLE}("
                "operation_id, model, model_fingerprint, input_path, changes, created_at"
                ") VALUES(?,?,?,?,?,?)",
                (
                    operation_id,
                    model_identity,
                    model_fingerprint,
                    str(root),
                    json.dumps(changes, ensure_ascii=False),
                    created_at,
                ),
            )
            paths = [str(mutation.path) for mutation in mutations]
            result = {
                "operation_id": operation_id,
                "paths": paths,
                "count": sum(mutation.box_count for mutation in mutations),
                "items": _saved_items(notifications),
                "affected_species": [],
            }
            _store_apply_receipt(
                conn,
                operation_id,
                kind=kind,
                fingerprint=request_fingerprint,
                result=result,
            )
    if intent_ref:
        _cleanup_intent(journal, intent_ref)
    batch_learning.notify(learning_model)
    return result


def _model_matches_request(model_request: Any, stored_identity: str) -> bool:
    from . import job_manager

    text = str(model_request or "").strip()
    if not text:
        return False
    candidates = {_path_identity(text)}
    raw_path = Path(text).expanduser()
    if raw_path.is_file():
        candidates.add(_path_identity(raw_path))
    else:
        resolved = job_manager._resolve_classification_model_path(text)
        if resolved is not None:
            candidates.add(_path_identity(resolved))
    return stored_identity in candidates


def _revert_result_from_payload(
    operation_id: str,
    payload: Mapping[str, Any],
) -> dict[str, Any]:
    entries = _parse_recovery_changes(payload, state_key="applied")
    notifications = [
        (entry["path"], json.loads(entry["original"]), entry["validated"])
        for entry in entries
    ]
    return {
        "operation_id": operation_id,
        "paths": [str(entry["path"]) for entry in entries],
        "items": _saved_items(notifications),
        "restored_count": sum(entry["box_count"] for entry in entries),
        "affected_species": [],
    }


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

    revert_fingerprint = _revert_request_fingerprint(operation_id, model_request)
    journal = _recovery_journal()
    intent_ref: RecoveryIntentRef | None = None
    with learning._write_lock(durable=True) as conn:
        _ensure_batch_table(conn)
        recovered, deferred = _recover_before_mutation(conn, journal)
        _raise_if_deferred_blocks(deferred, operation_id, [])
        receipt = _receipt_row(conn, operation_id)
        if receipt is not None and receipt["revert_fingerprint"]:
            if receipt["revert_fingerprint"] == revert_fingerprint:
                if not receipt["revert_result"]:
                    raise ValueError("批量标注回执损坏")
                return _decode_receipt_result(receipt["revert_result"])
            raise ValueError("该批次操作号已使用，请勿用于其他请求")
        for item in recovered:
            if item["operation_id"] == operation_id and item["kind"] == "revert":
                legacy_result = _revert_result_from_payload(
                    operation_id,
                    item["payload"],
                )
                _store_revert_receipt(
                    conn,
                    operation_id,
                    fingerprint=revert_fingerprint,
                    result=legacy_result,
                )
                return legacy_result
        row = conn.execute(
            f"SELECT model, model_fingerprint, input_path, changes, created_at "
            f"FROM {_BATCH_TABLE} WHERE operation_id = ?",
            (operation_id,),
        ).fetchone()
        if row is None:
            raise ValueError("该簇标注记录不存在或已撤销")
        (
            stored_model,
            stored_model_fingerprint,
            stored_input_path,
            changes_json,
            stored_created_at,
        ) = row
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
        _raise_if_deferred_blocks(deferred, operation_id, directories)
        with _open_camera_handles(conn, directories) as (handles, attached):
            mutations: list[_Mutation] = []
            notifications: list[tuple[Path, Mapping[str, Any], int | None]] = []
            revert_changes: list[dict[str, Any]] = []
            for path, directory, original_raw, revision, box_count in entries:
                handle = handles[directory]
                current_raw, validated = _read_detection_row(handle, path)
                try:
                    stamp = _file_stamp(path)
                    current_fingerprint = _fingerprint(
                        path,
                        current_raw,
                        validated,
                        stamp,
                    )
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
                        file_stamp=stamp,
                    )
                )
                notifications.append((path, original_data, validated))
                revert_changes.append(
                    {
                        "path": str(path),
                        "directory": str(directory),
                        "base_name": path.stem,
                        "name": path.name,
                        "original": original_raw,
                        "applied": current_raw,
                        "file_stamp": list(stamp),
                        "validated": validated,
                        "box_count": box_count,
                    }
                )

            learning_model = batch_learning.revert(conn, operation_id)
            intent_token = journal.put(
                operation_id,
                "revert",
                {
                    "model": stored_model,
                    "learning_model": learning_model,
                    "model_fingerprint": stored_model_fingerprint,
                    "input_path": stored_input_path,
                    "created_at": stored_created_at,
                    "request_fingerprint": revert_fingerprint,
                    "changes": revert_changes,
                },
            )
            if not intent_token:
                intent_token = journal.last_token(operation_id)
            intent_ref = RecoveryIntentRef(operation_id, intent_token)
            for mutation in mutations:
                _replace_detection(
                    handles[mutation.directory],
                    mutation.path,
                    mutation.new_raw,
                    mutation.original_raw,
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
            conn.execute(
                f"DELETE FROM {_BATCH_TABLE} WHERE operation_id = ?",
                (operation_id,),
            )

            paths = [str(mutation.path) for mutation in mutations]
            result = {
                "operation_id": operation_id,
                "paths": paths,
                "items": _saved_items(notifications),
                "restored_count": sum(entry[4] for entry in entries),
                "affected_species": [],
            }
            _store_revert_receipt(
                conn,
                operation_id,
                fingerprint=revert_fingerprint,
                result=result,
            )
    if intent_ref:
        _cleanup_intent(journal, intent_ref)
    batch_learning.notify(learning_model)
    return result
