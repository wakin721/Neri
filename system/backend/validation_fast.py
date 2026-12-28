"""Indexed and batched validation helpers for DINOv3 joint models."""
from __future__ import annotations

import logging
import json
from pathlib import Path
import time
from typing import Any, Sequence
import uuid
from contextlib import nullcontext

logger = logging.getLogger(__name__)


def _is_joint_model(classification_model_path) -> bool:
    """Identify a joint-model deployment for explicit reviewed supplements."""
    from system.dinov3.runtime import CANDIDATE_MEMORY_MODE

    try:
        path = Path(classification_model_path)
        if not path.name.endswith(".neri.json"):
            return False
        payload = json.loads(path.read_text(encoding="utf8"))
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError):
        return False
    return (
        isinstance(payload, dict)
        and payload.get("backend") == "dinov3"
        and (
            payload.get("head_type") in {"ridge_within", "ridge_within_experiment"}
            or (
                payload.get("head_type") in {"partzoom_hybrid_with_history", "tgef"}
                and payload.get("local_learning_mode") == CANDIDATE_MEMORY_MODE
            )
        )
    )


def _has_joint_detection_boxes(data: dict[str, Any]) -> bool:
    from system.dinov3.observation_support import is_dinov3_box_mapping

    boxes = data.get("检测框")
    return isinstance(boxes, list) and any(
        isinstance(box, dict) and is_dinov3_box_mapping(box, data)
        for box in boxes
    )


def _has_image_annotated_boxes(data: dict[str, Any]) -> bool:
    boxes = data.get("检测框")
    return isinstance(boxes, list) and any(
        isinstance(box, dict) and box.get("label_source") == "image_annotation"
        for box in boxes
    )


def _preserve_partial_review(
    path: Path, data: dict[str, Any], action: str, operation_id: str, history,
) -> tuple[dict[str, Any], bool | None] | None:
    """Confirm a resolved mixed file without relabelling any of its boxes."""
    from .annotation_review import REVIEW_PARTIAL, REVIEW_REVIEW, review_status
    from .semantics import UNKNOWN_SPECIES

    annotation = data.get("image_annotation")
    if isinstance(annotation, dict) and annotation.get("source") == "human":
        previous = annotation.get("before_partial_confirmation")
        if isinstance(previous, dict) and action == "correct":
            # A double submission must not replace the original undo snapshot.
            return data, True
        if isinstance(previous, dict) and action == "unverified":
            restored = dict(data)
            restored.pop("image_annotation")
            for key in ("物种名称", "物种数量", "最低置信度"):
                if key in previous:
                    restored[key] = previous[key]
                else:
                    restored.pop(key, None)
            return restored, None

    if action != "correct" or annotation or data.get("最低置信度") == "人工校验":
        return None
    boxes = data.get("检测框")
    if not isinstance(boxes, list) or not any(
        isinstance(b, dict) and b.get("feedback_status") in {"confirmed", "image_label"}
        for b in boxes
    ):
        return None
    status = review_status(path, data, history=history)
    if status == REVIEW_REVIEW:
        raise ValueError(f"{path.name} 仍有标注冲突或风险，请先审核")
    if status != REVIEW_PARTIAL:
        return None

    from .dino_feedback_service import _recompute_detection_summary
    from .scoped_review import _box_species, _is_complete_eligible, _looks_rejected_species

    if data.get("sequence_pending") or data.get("error"):
        raise ValueError(f"{path.name} 检测结果尚未就绪，请刷新后核对")
    summary_boxes = []
    for box in boxes:
        if not isinstance(box, dict):
            raise ValueError(f"{path.name} 检测框无效，请重新核对")
        label = _box_species(box)
        # Keep the original box records unchanged, including legacy key names.
        summary_boxes.append({"物种": label, "frame_index": box.get("frame_index")})
        if label == "空" and box.get("feedback_status") in {"confirmed", "image_label"}:
            continue
        if (label.casefold() in UNKNOWN_SPECIES or _looks_rejected_species(label)
                or box.get("sequence_pending") or box.get("false_positive_protected")):
            raise ValueError(f"{path.name} 仍有需审核的框，未覆盖原有标注")
        if box.get("feedback_status") not in {"confirmed", "image_label"} and (
            box.get("accepted") is False or box.get("false_positive") or not _is_complete_eligible(box)
        ):
            raise ValueError(f"{path.name} 仍有未确认或受保护的框，请先审核")

    summary = {"检测框": summary_boxes}
    _recompute_detection_summary(summary)
    updated = {**data, "物种名称": summary["物种名称"], "物种数量": summary["物种数量"]}
    updated["最低置信度"] = "人工校验"
    updated["image_annotation"] = {
        "source": "human", "operation_id": operation_id,
        "species": updated["物种名称"], "count": updated["物种数量"],
        "before_partial_confirmation": {
            key: data[key] for key in ("物种名称", "物种数量", "最低置信度") if key in data
        },
    }
    return updated, True


def make_mark_validation_items(services_module: Any):
    """Build the common batched annotation path, with learning for supported models."""

    def mark_validation_items(request):
        model_path = str(getattr(request, "classification_model_path", None) or "").strip()
        from .dinov3_learning import _is_fixed_dual_evidence
        frozen_model = model_path.endswith(".neri.json") and _is_fixed_dual_evidence(model_path)
        joint_model = bool(model_path) and not frozen_model and _is_joint_model(model_path)

        started = time.perf_counter()
        input_path = Path(request.input_path).expanduser().resolve()
        if not input_path.exists():
            raise ValueError(f"输入路径不存在: {input_path}")

        paths: list[Path] = []
        seen_paths: set[Path] = set()
        for raw_path in request.file_paths:
            path = Path(raw_path).expanduser().resolve()
            if path in seen_paths:
                continue
            if not path.is_file():
                raise ValueError(f"文件不存在: {path}")
            seen_paths.add(path)
            paths.append(path)
        if not paths:
            return []

        detection_indexes: dict[Path, dict[str, dict[str, Any]]] = {}
        filenames_by_dir: dict[Path, set[str]] = {}
        for path in paths:
            filenames_by_dir.setdefault(path.parent, set()).add(path.name)

        def detection_data_for(path: Path) -> dict[str, Any]:
            directory = path.parent
            if directory not in detection_indexes:
                detection_indexes[directory] = services_module._load_detection_index(
                    [directory], recursive=False, filenames=filenames_by_dir[directory],
                )
            data = detection_indexes[directory].get(path.stem)
            return dict(data) if isinstance(data, dict) else {}

        from .annotation_review import review_snapshot
        from .video_learning import is_video, video_metadata

        operation_id = request.feedback_operation_id or uuid.uuid4().hex
        label_all_boxes = request.action == "label_all_boxes"
        label_all_plans: dict[Path, dict[str, Any]] = {}
        staged_boxes = []
        ids_by_path = {}
        preserved_paths = set()
        updates: list[tuple[Path, dict[str, Any], bool | None]] = []
        updated_items = []
        species_database_updates: set[tuple[str, str]] = set()
        validation_flags = services_module._validation_flags_by_directory(paths)
        review_history = review_snapshot()
        for path in paths:
            item = services_module._build_fast_metadata_item(path)
            raw_detection_data = detection_data_for(path)
            preserved = _preserve_partial_review(
                path, raw_detection_data, request.action, operation_id, review_history,
            )
            if preserved is not None:
                detection_data, validated = preserved
                preserved_paths.add(path)
            else:
                detection_data, validated = services_module._build_validation_update(
                    request,
                    path,
                    raw_detection_data,
                    validation_flags=validation_flags,
                    metadata_item=item,
                    review_history=review_history,
                    label_all_plans=label_all_plans,
                )
            if preserved is None and (
                label_all_boxes
                or joint_model
                or frozen_model
                or _has_image_annotated_boxes(detection_data)
                or (not model_path and _has_joint_detection_boxes(detection_data))
            ):
                from .dinov3_image_feedback import prepare_image_feedback
                for box, queue_action in prepare_image_feedback(
                    detection_data, path, request.action, operation_id,
                    allow_learning=joint_model, label_all_plan=label_all_plans.pop(path, None),
                ):
                    ids_by_path.setdefault(path, set()).add(box["observation_id"])
                    video = None
                    if is_video(path):
                        try:
                            video = video_metadata(path, detection_data, box)
                        except ValueError:
                            # Save the annotation, but never learn an unidentified frame.
                            continue
                    staged_boxes.append((path, box, queue_action, video))
            updates.append((path, detection_data, validated))

            item = item.model_copy(update={"validated": validated})
            if detection_data:
                item = services_module._apply_detection_data(item, detection_data, review_history=review_history)
            updated_items.append(item)

            if request.species_type is not None:
                species_type = request.species_type.strip()
                species_name = str(detection_data.get("物种名称") or "").strip()
                if species_name and species_type:
                    species_database_updates.add((species_name, species_type))

        persistence_started = time.perf_counter()
        from .dinov3_learning import (
            _write_lock,
            reconcile_image_samples,
            reconcile_image_samples_batch,
            stage_feedback,
            stage_feedback_batch,
        )
        withdrawn = 0
        with (_write_lock() if joint_model else nullcontext()) as connection:
            learning_paths = [path for path, _, _ in updates if path not in preserved_paths]
            if joint_model and learning_paths:
                if len(learning_paths) == 1:
                    path = learning_paths[0]
                    withdrawn += reconcile_image_samples(
                        model_path, input_path, path, ids_by_path.get(path, set()),
                        operation_id, connection=connection,
                    )
                else:
                    withdrawn += reconcile_image_samples_batch(
                        model_path,
                        input_path,
                        {
                            path: ids_by_path.get(path, set())
                            for path in learning_paths
                        },
                        operation_id,
                        connection=connection,
                    )
            if len(staged_boxes) == 1:
                path, box, queue_action, video = staged_boxes[0]
                stage_feedback(
                    model_path, input_path, path, box, queue_action, operation_id,
                    connection=connection, video=video,
                )
            elif staged_boxes:
                stage_feedback_batch(
                    model_path, input_path, staged_boxes, operation_id,
                    connection=connection,
                )
            services_module._persist_validation_updates(updates, input_path)
        if staged_boxes or withdrawn:
            from .dinov3_learning import schedule_learning
            schedule_learning(model_path)
        for species_name, species_type in species_database_updates:
            services_module._update_species_database(species_name, species_type)
        persisted_elapsed = time.perf_counter() - persistence_started

        try:
            from system.training import get_queue

            contribution_queue = get_queue()
            enqueue_many_async = getattr(contribution_queue, "enqueue_many_async", None)
            if callable(enqueue_many_async):
                enqueue_many_async(
                    (path, detection_data, validated is True)
                    for path, detection_data, validated in updates
                )
            else:
                for path, detection_data, validated in updates:
                    contribution_queue.enqueue(
                        path,
                        detection_data,
                        validated=validated is True,
                    )
        except Exception as error:
            logger.warning("Training queue unavailable (%s)", type(error).__name__)

        logger.info(
            (
                "Validation mark timing: targets=%d persisted=%.3fs "
                "model=%s total=%.3fs operation_id=%s"
            ),
            len(paths),
            persisted_elapsed,
            "dinov3" if joint_model or frozen_model else "other",
            time.perf_counter() - started,
            operation_id,
        )
        return updated_items

    setattr(mark_validation_items, "_neri_batched_dino_feedback", True)
    return mark_validation_items
