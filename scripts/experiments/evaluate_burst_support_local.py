"""Independent C/E validation of frozen burst-support proposals on LOCAL data."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import sqlite3
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.experiments.compare_local_dinov3_protocols import query, read, rows_read
from scripts.experiments.diagnose_burst_support import (
    MAX_BOX_DEFICIT,
    MAX_SECONDS,
    MIN_COSINE,
    MIN_IOU,
    propose_support,
)
from system.dinov3.experiment import row_zscore
from system.dinov3.model import (
    DinoV3RidgeWithinModel,
    WithinReferenceUpdater,
    adaptive_sequence_fuse,
)
from system.dinov3.species_feature_cache_ridge_head import SpeciesFeatureCacheRidgeHead

DEFAULT_TARGET_MANIFEST = REPO / "res/model/cls/user/dinov3-target-trial.neri.json"
DEFAULT_OLD_DIR = REPO / "runs/dinov3_reviewed_20261107"
DEFAULT_LOCAL_DIR = REPO / "runs/local_protocol_comparison_20261114"
DEFAULT_BASELINE_DIR = REPO / "runs/target_recipe_comparison_20261116/local"
DEFAULT_STRESS_JSON = REPO / "runs/burst-consistency-20261116/local-spatial-unconstrained-stress.json"
DEFAULT_DATA_DIR = Path("F:/files/python/Neri_plus/data")
DEFAULT_OUT_DIR = REPO / "runs/burst_support_validation_20261116/local"

RECROP_FILES = (
    "recovered_crops.jsonl",
    "saved_recovered_crops.jsonl",
    "retry_recovered_crops.jsonl",
    "uncertain_recovered_crops.jsonl",
)


def file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_frozen_target_model(manifest_path: Path) -> tuple[DinoV3RidgeWithinModel, dict[str, Any]]:
    """Load frozen dinov3-target-trial checkpoint without mutating repo code."""
    manifest_path = manifest_path.resolve()
    manifest_payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    checkpoint_path = (manifest_path.parent / manifest_payload["checkpoint"]).resolve()
    calibration_path = (manifest_path.parent / manifest_payload["calibration"]).resolve()
    encoder_path = (manifest_path.parent / manifest_payload["encoder_weights"]).resolve()

    actual_checkpoint_sha = file_sha256(checkpoint_path)
    actual_calibration_sha = file_sha256(calibration_path)
    actual_encoder_sha = file_sha256(encoder_path)
    if actual_checkpoint_sha != manifest_payload["checkpoint_sha256"]:
        raise ValueError("Target checkpoint SHA-256 mismatch")
    if actual_calibration_sha != manifest_payload["calibration_sha256"]:
        raise ValueError("Target calibration SHA-256 mismatch")
    if actual_encoder_sha != manifest_payload["encoder_sha256"]:
        raise ValueError("Target encoder SHA-256 mismatch")

    with zipfile.ZipFile(checkpoint_path, mode="r") as archive:
        model_manifest = json.loads(archive.read("manifest.json").decode("utf-8"))
        if model_manifest.get("head_type") != "ridge_within_target":
            raise ValueError(f"Unexpected head_type: {model_manifest.get('head_type')}")
        if model_manifest.get("inference_recipe") != "experiment_target":
            raise ValueError(f"Unexpected inference_recipe: {model_manifest.get('inference_recipe')}")
        if not model_manifest.get("is_calibrated"):
            raise ValueError("Target checkpoint is not calibrated")

        model = DinoV3RidgeWithinModel(
            ridge=model_manifest["ridge"],
            weighting=model_manifest["weighting"],
            tau=model_manifest.get("tau", 0.5),
            consensus_boost=model_manifest.get("consensus_boost", True),
            target_recall=model_manifest.get("target_recall", 0.90),
            metadata=model_manifest.get("metadata", {}),
            inference_recipe="production_dual",
        )
        model.feature_dim_ = int(model_manifest["dimension"])

        with np.load(io.BytesIO(archive.read("geometry.npz")), allow_pickle=False) as geo:
            model.origin_ = geo["origin"].astype(np.float64)
            model.transform_ = geo["transform"].astype(np.float64)

        model.ridge_head = SpeciesFeatureCacheRidgeHead.load(
            io.BytesIO(archive.read("ridge_head.npz"))
        )
        model.classes_ = model.ridge_head.classes_
        if model_manifest.get("classes") != list(map(str, model.classes_)):
            raise ValueError("Model manifest classes mismatch ridge_head")

        with np.load(io.BytesIO(archive.read("within_updater.npz")), allow_pickle=False) as u_data:
            updater = WithinReferenceUpdater(model.origin_, model.transform_)
            u_labels = u_data["labels"]
            u_cameras = u_data["cameras"]
            u_sequences = u_data["sequences"]
            u_counts = u_data["counts"]
            u_totals = u_data["totals"]
            for idx in range(len(u_labels)):
                key = (str(u_labels[idx]), str(u_cameras[idx]), str(u_sequences[idx]))
                updater.groups[key] = (int(u_counts[idx]), u_totals[idx].astype(np.float64))
            model.within_updater = updater

        cal_data = json.loads(archive.read("calibration.json").decode("utf-8"))
        model._threshold = float(cal_data["threshold"])
        model._box_threshold = float(cal_data["box_threshold"])
        model._calibration = cal_data
        model.is_calibrated = True

    provenance = {
        "target_manifest": str(manifest_path),
        "target_manifest_sha256": file_sha256(manifest_path),
        "target_checkpoint": str(checkpoint_path),
        "target_checkpoint_sha256": actual_checkpoint_sha,
        "target_calibration": str(calibration_path),
        "target_calibration_sha256": actual_calibration_sha,
        "target_encoder_sha256": actual_encoder_sha,
        "model_head_type": model_manifest.get("head_type"),
        "model_inference_recipe": model_manifest.get("inference_recipe"),
    }
    return model, provenance


def predict_experiment_target(
    model: DinoV3RidgeWithinModel,
    q: dict[str, Any],
) -> dict[str, Any]:
    """Run frozen experiment_target prediction (dual gate + blended Within/Ridge fusion)."""
    dual = model.predict(
        q["raw"],
        q["cameras"],
        q["sequences"],
        contents=q["contents"],
        adapted_features=q["adapted"],
    )
    within, ridge, _, support_labels, support_cameras = model._prediction_evidence(
        q["raw"], q["adapted"]
    )
    counts = np.asarray(
        [len(np.unique(support_cameras[support_labels == cls])) for cls in model.classes_],
        dtype=np.float64,
    )
    bias = 0.02 * np.log(np.maximum(counts, 1.0) / 3.0)
    blended = 0.55 * row_zscore(within - bias[None, :]) + 0.45 * row_zscore(ridge)
    fused_target = adaptive_sequence_fuse(
        blended,
        q["cameras"],
        dual["resolved_tracks"],
        q["contents"],
        tau=0.5,
        consensus_boost=True,
    )
    classes = model.classes_
    order = np.argsort(-fused_target, axis=1, kind="stable")
    ranked_species = [list(classes[row_order]) for row_order in order]
    predictions = classes[fused_target.argmax(axis=1)]
    return {
        "classes": classes,
        "predictions": predictions,
        "accepted": np.asarray(dual["accepted"], dtype=bool),
        "box_accepted": np.asarray(dual["box_accepted"], dtype=bool),
        "sequence_accepted": np.asarray(dual["sequence_accepted"], dtype=bool),
        "known_score": np.asarray(dual["known_score"], dtype=np.float64),
        "box_known_score": np.asarray(dual["box_known_score"], dtype=np.float64),
        "box_threshold": float(dual["box_threshold"]),
        "sequence_threshold": float(dual["sequence_threshold"]),
        "resolved_tracks": np.asarray(dual["resolved_tracks"]),
        "fused_scores": fused_target,
        "ranked_species": ranked_species,
    }


def _valid_xywh_bbox(bbox: Any) -> list[float] | None:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        return None
    try:
        vals = [float(v) for v in bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in vals):
        return None
    x, y, w, h = vals
    if w <= 0.0 or h <= 0.0:
        return None
    return [x, y, x + w, y + h]


def recover_ce_geometry(
    rows: list[dict[str, Any]],
    ce_indices: np.ndarray,
    data_dir: Path,
) -> tuple[dict[int, list[float]], dict[int, str], dict[str, Any]]:
    """Recover verified normalized xyxy bboxes for C/E rows from read-only source catalogs."""
    main_db = data_dir / "catalog.sqlite"
    zech_db = data_dir / "import_zech_2023_20261001" / "catalog.sqlite"
    recrop_dir = data_dir / "recover_unentered_20261006"

    ce_rows = [(int(idx), rows[int(idx)]) for idx in ce_indices]

    recrop_map: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    recrop_hashes: dict[str, str] = {}
    if any(r["id"].startswith("recrop20261006_") for _, r in ce_rows):
        for fname in RECROP_FILES:
            fpath = recrop_dir / fname
            if not fpath.exists():
                continue
            recrop_hashes[str(fpath)] = file_sha256(fpath)
            with fpath.open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    cid = obj.get("id") or obj.get("crop_id")
                    if cid:
                        recrop_map[str(cid)].append((fname, obj))

    main_ids = sorted(
        {
            int(r["image_id"])
            for _, r in ce_rows
            if not r["id"].startswith("recrop20261006_") and str(r.get("image_id", "")).isdigit()
        }
    )
    zech_ids = sorted(
        {
            int(str(r["image_id"]).split("_", 1)[1])
            for _, r in ce_rows
            if not r["id"].startswith("recrop20261006_")
            and str(r.get("image_id", "")).startswith("zech2023_")
        }
    )

    def query_db(db_path: Path, image_ids: list[int], prefix: str = "") -> dict[str, tuple[str, dict[str, Any]]]:
        out: dict[str, tuple[str, dict[str, Any]]] = {}
        if not image_ids:
            return out
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True, timeout=5.0)
        try:
            for start in range(0, len(image_ids), 900):
                chunk = image_ids[start : start + 900]
                placeholders = ",".join("?" * len(chunk))
                sql = (
                    "SELECT d.image_id, i.sha256, d.result "
                    "FROM detections d JOIN images i ON i.id = d.image_id "
                    f"WHERE d.image_id IN ({placeholders})"
                )
                for iid, sha, res_text in con.execute(sql, chunk):
                    key = f"{prefix}{iid}" if prefix else str(iid)
                    if key in out:
                        raise ValueError(f"Duplicate detection row for {key} in {db_path}")
                    out[key] = (str(sha), json.loads(res_text))
        finally:
            con.close()
        return out

    main_det = query_db(main_db, main_ids)
    zech_det = query_db(zech_db, zech_ids, prefix="zech2023_")

    boxes_by_idx: dict[int, list[float]] = {}
    sources_by_idx: dict[int, str] = {}
    audit_counts: Counter[str] = Counter()
    rejected_rows: list[dict[str, Any]] = []

    for idx, row in ce_rows:
        cid = str(row["id"])
        iid = str(row.get("image_id", ""))
        expected_sha = str(row.get("source_sha256") or "")

        if cid.startswith("recrop20261006_"):
            hits = recrop_map.get(cid, [])
            if not hits:
                audit_counts["missing_recrop"] += 1
                sources_by_idx[idx] = "missing_recrop"
                rejected_rows.append({"row_index": idx, "id": cid, "reason": "missing_recrop"})
                continue
            xyxy_set = {tuple(_valid_xywh_bbox(obj.get("bbox")) or ()) for _, obj in hits}
            sha_set = {str(obj.get("source_sha256") or "") for _, obj in hits}
            if len(xyxy_set) != 1 or () in xyxy_set or len(sha_set) != 1:
                audit_counts["ambiguous_or_invalid_recrop"] += 1
                sources_by_idx[idx] = "ambiguous_or_invalid_recrop"
                rejected_rows.append({"row_index": idx, "id": cid, "reason": "ambiguous_or_invalid_recrop"})
                continue
            rec_sha = next(iter(sha_set))
            if expected_sha and rec_sha != expected_sha:
                audit_counts["sha_mismatch_recrop"] += 1
                sources_by_idx[idx] = "sha_mismatch_recrop"
                rejected_rows.append({"row_index": idx, "id": cid, "reason": "sha_mismatch_recrop"})
                continue
            boxes_by_idx[idx] = list(next(iter(xyxy_set)))
            sources_by_idx[idx] = f"recover_unentered_20261006:{hits[0][0]}"
            audit_counts["verified_recrop"] += 1
            continue

        src_name = "catalog.sqlite" if iid.isdigit() else "import_zech_2023_20261001/catalog.sqlite"
        det_entry = main_det.get(iid) if iid.isdigit() else zech_det.get(iid)
        if det_entry is None:
            audit_counts["missing_detection"] += 1
            sources_by_idx[idx] = f"missing_detection:{src_name}"
            rejected_rows.append({"row_index": idx, "id": cid, "reason": "missing_detection"})
            continue
        db_sha, res_obj = det_entry
        if expected_sha and db_sha != expected_sha:
            audit_counts["sha_mismatch_db"] += 1
            sources_by_idx[idx] = f"sha_mismatch:{src_name}"
            rejected_rows.append({"row_index": idx, "id": cid, "reason": "sha_mismatch_db"})
            continue

        candidates = res_obj.get("candidates", [])
        matches = [c for c in candidates if c.get("id") == cid]
        if not matches and iid.startswith("zech2023_"):
            suffix = cid.rsplit("_", 1)[-1]
            num_id = int(iid.split("_", 1)[1])
            expected_cid = f"{num_id:08d}_{suffix}"
            matches = [c for c in candidates if c.get("id") == expected_cid]
        if len(matches) != 1:
            audit_counts["missing_or_ambiguous_candidate"] += 1
            sources_by_idx[idx] = f"missing_or_ambiguous_candidate:{src_name}"
            rejected_rows.append({"row_index": idx, "id": cid, "reason": "missing_or_ambiguous_candidate"})
            continue
        xyxy = _valid_xywh_bbox(matches[0].get("bbox"))
        if xyxy is None:
            audit_counts["invalid_bbox_db"] += 1
            sources_by_idx[idx] = f"invalid_bbox:{src_name}"
            rejected_rows.append({"row_index": idx, "id": cid, "reason": "invalid_bbox_db"})
            continue
        boxes_by_idx[idx] = xyxy
        sources_by_idx[idx] = src_name
        audit_counts[f"verified_{src_name}"] += 1

    audit_summary = {
        "total_ce_rows": len(ce_rows),
        "verified_geometry_rows": len(boxes_by_idx),
        "rejected_or_missing_rows": len(rejected_rows),
        "coverage_fraction": len(boxes_by_idx) / len(ce_rows) if ce_rows else 0.0,
        "counts_by_status": dict(audit_counts),
        "rejected_samples": rejected_rows[:20],
        "bbox_coordinate_convention": "normalized_xyxy_from_catalog_xywh",
        "source_databases": {
            "main_catalog": str(main_db),
            "main_catalog_sha256": file_sha256(main_db) if main_db.exists() else None,
            "zech2023_catalog": str(zech_db),
            "zech2023_catalog_sha256": file_sha256(zech_db) if zech_db.exists() else None,
            "recover_unentered_20261006_sha256": recrop_hashes,
        },
    }
    return boxes_by_idx, sources_by_idx, audit_summary


def compute_metrics(
    truth: np.ndarray,
    pred: np.ndarray,
    accepted: np.ndarray,
    classes: np.ndarray,
) -> dict[str, Any]:
    """Compute open-set macro/micro accuracy, coverage, precision, and unknown rejection."""
    truth_arr = np.asarray(truth, dtype=str)
    pred_arr = np.asarray(pred, dtype=str)
    acc_arr = np.asarray(accepted, dtype=bool)
    cls_arr = np.asarray(classes, dtype=str)

    known = np.isin(truth_arr, cls_arr)
    unknown = ~known
    correct = pred_arr == truth_arr

    def macro(mask_val: np.ndarray, denom_mask: np.ndarray) -> float | None:
        if not denom_mask.any():
            return None
        vals = [
            float(mask_val[denom_mask & (truth_arr == sp)].mean())
            for sp in np.unique(truth_arr[denom_mask])
        ]
        return float(np.mean(vals))

    def micro(mask_val: np.ndarray, denom_mask: np.ndarray) -> float | None:
        return float(mask_val[denom_mask].mean()) if denom_mask.any() else None

    acc_known_species = [
        sp for sp in np.unique(truth_arr[known]) if (known & acc_arr & (truth_arr == sp)).any()
    ]
    acc_known_prec_macro = (
        float(np.mean([correct[known & acc_arr & (truth_arr == sp)].mean() for sp in acc_known_species]))
        if acc_known_species
        else None
    )

    return {
        "images": int(len(truth_arr)),
        "known_images": int(known.sum()),
        "unknown_images": int(unknown.sum()),
        "known_species": int(len(np.unique(truth_arr[known]))),
        "unknown_species": int(len(np.unique(truth_arr[unknown]))),
        "known_closed_correct": int((known & correct).sum()),
        "known_accepted": int((known & acc_arr).sum()),
        "all_accepted": int(acc_arr.sum()),
        "known_correct_accepted": int((known & acc_arr & correct).sum()),
        "known_wrong_accepted": int((known & acc_arr & ~correct).sum()),
        "known_rejected": int((known & ~acc_arr).sum()),
        "unknown_rejected": int((unknown & ~acc_arr).sum()),
        "unknown_false_accepted": int((unknown & acc_arr).sum()),
        "known_closed_accuracy_macro": macro(correct, known),
        "known_correct_acceptance_macro": macro(correct & acc_arr, known),
        "known_wrong_acceptance_macro": macro(~correct & acc_arr, known),
        "known_false_rejection_macro": macro(~acc_arr, known),
        "known_correct_but_rejected_macro": macro(correct & ~acc_arr, known),
        "known_coverage_macro": macro(acc_arr, known),
        "accepted_known_precision_macro": acc_known_prec_macro,
        "accepted_known_species_count": int(len(acc_known_species)),
        "unknown_rejection_macro": macro(~acc_arr, unknown),
        "unknown_false_acceptance_macro": macro(acc_arr, unknown),
        "known_closed_accuracy_micro": micro(correct, known),
        "known_correct_acceptance_micro": micro(correct & acc_arr, known),
        "known_wrong_acceptance_micro": micro(~correct & acc_arr, known),
        "known_false_rejection_micro": micro(~acc_arr, known),
        "known_correct_but_rejected_micro": micro(correct & ~acc_arr, known),
        "known_coverage_micro": micro(acc_arr, known),
        "overall_coverage_micro": float(acc_arr.mean()) if len(truth_arr) else None,
        "accepted_known_precision_micro": micro(correct, known & acc_arr),
        "accepted_known_accuracy_micro": micro(correct, known & acc_arr),
        "overall_accepted_label_accuracy_micro": micro(known & correct, acc_arr),
        "overall_accepted_precision_micro": micro(known & correct, acc_arr),
        "unknown_rejection_micro": micro(~acc_arr, unknown),
        "unknown_false_acceptance_micro": micro(acc_arr, unknown),
    }


def metric_deltas(after: dict[str, Any], before: dict[str, Any]) -> dict[str, Any]:
    """Compute numeric differences (after - before) for shared keys."""
    deltas: dict[str, Any] = {}
    for key, val in after.items():
        prev = before.get(key)
        if isinstance(val, (int, float)) and isinstance(prev, (int, float)):
            deltas[key] = val - prev
    return deltas


def build_subset_masks(
    truth: np.ndarray,
    cameras: np.ndarray,
    sequences: np.ndarray,
    classes: np.ndarray,
) -> dict[str, np.ndarray]:
    """Build sheep and mixed-event evaluation subset masks."""
    known = np.isin(truth, classes)
    sheep = truth == "家羊"
    non_sheep_known = known & ~sheep

    event_species: dict[tuple[str, str], set[str]] = defaultdict(set)
    for cam, seq, sp in zip(cameras, sequences, truth):
        event_species[(str(cam), str(seq))].add(str(sp))
    mixed_event = np.asarray(
        [len(event_species[(str(cam), str(seq))]) > 1 for cam, seq in zip(cameras, sequences)],
        dtype=bool,
    )
    single_species_event = ~mixed_event
    return {
        "sheep_jiayang": sheep,
        "non_sheep_known": non_sheep_known,
        "mixed_species_event": mixed_event,
        "single_species_event": single_species_event,
    }


def evaluate_split(
    split_name: str,
    rows: list[dict[str, Any]],
    indices: np.ndarray,
    q: dict[str, Any],
    pred_out: dict[str, Any],
    boxes_by_idx: dict[int, list[float]],
    sources_by_idx: dict[int, str],
) -> dict[str, Any]:
    """Evaluate baseline and burst-supported predictions independently on one split."""
    classes = pred_out["classes"]
    truth = np.asarray(q["labels"], dtype=str)
    baseline_pred = np.asarray(pred_out["predictions"], dtype=str)
    baseline_acc = np.asarray(pred_out["accepted"], dtype=bool)
    box_scores = np.asarray(pred_out["box_known_score"], dtype=np.float64)
    box_threshold = float(pred_out["box_threshold"])

    times = [rows[int(i)]["datetime"] for i in indices]
    frames = [str(rows[int(i)]["image_id"]) for i in indices]
    boxes = [boxes_by_idx.get(int(i), [float("nan")] * 4) for i in indices]
    geom_ok = np.asarray([int(i) in boxes_by_idx for i in indices], dtype=bool)

    proposals = propose_support(
        features=q["raw"],
        cameras=q["cameras"],
        times=times,
        frames=frames,
        boxes=boxes,
        accepted=baseline_acc,
        species=baseline_pred,
        box_scores=box_scores,
        box_threshold=box_threshold,
        ranked_species=pred_out["ranked_species"],
    )

    # Apply proposals strictly to baseline-rejected rows; preserve all accepted labels.
    final_pred = baseline_pred.copy()
    final_acc = baseline_acc.copy()
    for local_pos, info in proposals.items():
        if baseline_acc[local_pos]:
            raise AssertionError("propose_support returned an already-accepted row")
        final_pred[local_pos] = str(info["species"])
        final_acc[local_pos] = True

    proposal_rows: list[dict[str, Any]] = []
    prop_known_correct = 0
    prop_known_wrong = 0
    prop_unknown = 0
    pair_geom_verified = 0
    for local_pos in sorted(proposals):
        info = proposals[local_pos]
        anchor_pos = int(info["anchor"])
        q_global = int(indices[local_pos])
        a_global = int(indices[anchor_pos])
        q_true = str(truth[local_pos])
        sugg_sp = str(info["species"])
        q_is_known = bool(q_true in classes)
        is_correct = bool(q_is_known and sugg_sp == q_true)
        if not q_is_known:
            prop_unknown += 1
        elif is_correct:
            prop_known_correct += 1
        else:
            prop_known_wrong += 1
        pair_ok = bool(geom_ok[local_pos] and geom_ok[anchor_pos])
        if pair_ok:
            pair_geom_verified += 1
        proposal_rows.append(
            {
                "split": split_name,
                "local_pos": int(local_pos),
                "row_index": q_global,
                "id": str(rows[q_global]["id"]),
                "anchor_local_pos": anchor_pos,
                "anchor_row_index": a_global,
                "anchor_id": str(rows[a_global]["id"]),
                "camera": str(q["cameras"][local_pos]),
                "sequence": str(q["sequences"][local_pos]),
                "frame": str(frames[local_pos]),
                "anchor_frame": str(frames[anchor_pos]),
                "truth": q_true,
                "truth_is_known": q_is_known,
                "baseline_pred": str(baseline_pred[local_pos]),
                "suggested_species": sugg_sp,
                "correct": is_correct,
                "anchor_truth": str(truth[anchor_pos]),
                "anchor_baseline_pred": str(baseline_pred[anchor_pos]),
                "cosine": float(info["cosine"]),
                "iou": float(info["iou"]),
                "seconds": float(info["seconds"]),
                "original_box_score": float(info["original_box_score"]),
                "original_box_threshold": float(info["original_box_threshold"]),
                "query_geometry_source": sources_by_idx.get(q_global, "missing"),
                "anchor_geometry_source": sources_by_idx.get(a_global, "missing"),
                "pair_geometry_verified": pair_ok,
            }
        )

    baseline_metrics = compute_metrics(truth, baseline_pred, baseline_acc, classes)
    burst_metrics = compute_metrics(truth, final_pred, final_acc, classes)

    subset_masks = build_subset_masks(truth, q["cameras"], q["sequences"], classes)
    subsets_summary: dict[str, Any] = {}
    for sub_name, mask in subset_masks.items():
        sub_props = [p for p in proposal_rows if mask[p["local_pos"]]]
        sub_corr = sum(1 for p in sub_props if p["correct"])
        sub_wrong = sum(1 for p in sub_props if p["truth_is_known"] and not p["correct"])
        sub_unk = sum(1 for p in sub_props if not p["truth_is_known"])
        sub_base = compute_metrics(truth[mask], baseline_pred[mask], baseline_acc[mask], classes)
        sub_burst = compute_metrics(truth[mask], final_pred[mask], final_acc[mask], classes)
        subsets_summary[sub_name] = {
            "rows": int(mask.sum()),
            "proposals_total": len(sub_props),
            "proposals_known_correct": sub_corr,
            "proposals_known_wrong": sub_wrong,
            "proposals_unknown": sub_unk,
            "proposal_precision": (sub_corr / len(sub_props)) if sub_props else None,
            "baseline": sub_base,
            "burst_supported": sub_burst,
            "delta": metric_deltas(sub_burst, sub_base),
        }

    prop_total = len(proposal_rows)
    return {
        "split": split_name,
        "indices": indices,
        "truth": truth,
        "classes": classes,
        "cameras": np.asarray(q["cameras"], dtype=str),
        "sequences": np.asarray(q["sequences"], dtype=str),
        "frames": np.asarray(frames, dtype=str),
        "boxes": np.asarray(boxes, dtype=np.float64),
        "geometry_verified": geom_ok,
        "baseline_pred": baseline_pred,
        "baseline_accepted": baseline_acc,
        "baseline_box_accepted": np.asarray(pred_out["box_accepted"], dtype=bool),
        "baseline_sequence_accepted": np.asarray(pred_out["sequence_accepted"], dtype=bool),
        "baseline_known_score": np.asarray(pred_out["known_score"], dtype=np.float64),
        "baseline_box_known_score": box_scores,
        "box_threshold": box_threshold,
        "final_pred": final_pred,
        "final_accepted": final_acc,
        "proposals": proposals,
        "proposal_rows": proposal_rows,
        "geometry_coverage": {
            "split_rows": int(len(indices)),
            "split_geometry_verified": int(geom_ok.sum()),
            "split_geometry_coverage": float(geom_ok.mean()) if len(indices) else 0.0,
            "proposal_pairs_total": prop_total,
            "proposal_pairs_geometry_verified": pair_geom_verified,
            "proposal_pairs_geometry_coverage": (pair_geom_verified / prop_total) if prop_total else 1.0,
        },
        "proposal_summary": {
            "proposals_total": prop_total,
            "proposals_known_correct": prop_known_correct,
            "proposals_known_wrong": prop_known_wrong,
            "proposals_unknown": prop_unknown,
            "proposal_precision": (prop_known_correct / prop_total) if prop_total else None,
        },
        "baseline_metrics": baseline_metrics,
        "burst_supported_metrics": burst_metrics,
        "delta": metric_deltas(burst_metrics, baseline_metrics),
        "subsets": subsets_summary,
    }


def check_baseline_parity(
    baseline_dir: Path,
    c_eval: dict[str, Any],
    e_eval: dict[str, Any],
) -> dict[str, Any]:
    """Verify exact baseline replay against saved NPZ and summary.json."""
    ref_npz_path = baseline_dir / "paired_predictions.npz"
    ref_summary_path = baseline_dir / "summary.json"
    with np.load(ref_npz_path, allow_pickle=True) as ref:
        e_indices_exact = bool(np.array_equal(e_eval["indices"], ref["e_indices"]))
        e_truth_exact = bool(np.array_equal(e_eval["truth"], ref["truth"]))
        e_classes_exact = bool(np.array_equal(e_eval["classes"], ref["classes"]))
        e_pred_exact = bool(np.array_equal(e_eval["baseline_pred"], ref["experiment_target_pred"]))
        e_acc_exact = bool(np.array_equal(e_eval["baseline_accepted"], ref["experiment_target_accepted"]))
        e_box_acc_exact = bool(
            np.array_equal(e_eval["baseline_box_accepted"], ref["experiment_target_box_accepted"])
        )
        e_seq_acc_exact = bool(
            np.array_equal(e_eval["baseline_sequence_accepted"], ref["experiment_target_sequence_accepted"])
        )
        e_score_max_abs_diff = float(
            np.max(np.abs(e_eval["baseline_known_score"] - ref["experiment_target_score"]))
        )

    ref_summary = json.loads(ref_summary_path.read_text(encoding="utf-8"))
    ref_c = ref_summary["calibration_metrics"]["experiment_target"]
    ref_e = ref_summary["evaluation_metrics"]["experiment_target"]

    def max_metric_diff(actual: dict[str, Any], wanted: dict[str, Any]) -> float:
        diffs = [
            abs(float(actual[k]) - float(wanted[k]))
            for k in wanted
            if actual.get(k) is not None and wanted.get(k) is not None
        ]
        return max(diffs) if diffs else 0.0

    c_metrics_max_diff = max_metric_diff(c_eval["baseline_metrics"], ref_c)
    e_metrics_max_diff = max_metric_diff(e_eval["baseline_metrics"], ref_e)
    passed = (
        e_indices_exact
        and e_truth_exact
        and e_classes_exact
        and e_pred_exact
        and e_acc_exact
        and e_box_acc_exact
        and e_seq_acc_exact
        and e_score_max_abs_diff < 1e-5
        and c_metrics_max_diff < 1e-12
        and e_metrics_max_diff < 1e-12
    )
    if not passed:
        raise ValueError("Baseline replay parity check failed")
    return {
        "passed": True,
        "baseline_npz": str(ref_npz_path),
        "baseline_npz_sha256": file_sha256(ref_npz_path),
        "baseline_summary": str(ref_summary_path),
        "baseline_summary_sha256": file_sha256(ref_summary_path),
        "e_indices_exact": e_indices_exact,
        "e_truth_exact": e_truth_exact,
        "e_classes_exact": e_classes_exact,
        "e_predictions_exact": e_pred_exact,
        "e_accepted_exact": e_acc_exact,
        "e_box_accepted_exact": e_box_acc_exact,
        "e_sequence_accepted_exact": e_seq_acc_exact,
        "e_score_max_abs_diff": e_score_max_abs_diff,
        "c_summary_metrics_max_abs_diff": c_metrics_max_diff,
        "e_summary_metrics_max_abs_diff": e_metrics_max_diff,
    }


def write_paired_csv(
    path: Path,
    rows: list[dict[str, Any]],
    res: dict[str, Any],
    sources_by_idx: dict[int, str],
) -> None:
    """Write per-crop paired baseline vs burst-supported predictions CSV."""
    fieldnames = [
        "row_index",
        "id",
        "image_id",
        "camera",
        "sequence",
        "datetime",
        "truth",
        "is_known",
        "geometry_verified",
        "geometry_source",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "baseline_pred",
        "baseline_accepted",
        "baseline_box_accepted",
        "baseline_sequence_accepted",
        "baseline_known_score",
        "baseline_box_known_score",
        "burst_suggested",
        "burst_anchor_row_index",
        "burst_anchor_id",
        "burst_suggested_species",
        "burst_cosine",
        "burst_iou",
        "burst_seconds",
        "final_pred",
        "final_accepted",
    ]
    classes_set = set(map(str, res["classes"]))
    proposals = res["proposals"]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for local_pos, global_idx in enumerate(res["indices"]):
            gi = int(global_idx)
            row = rows[gi]
            prop = proposals.get(local_pos)
            anchor_global = int(res["indices"][prop["anchor"]]) if prop is not None else ""
            anchor_id = str(rows[anchor_global]["id"]) if prop is not None else ""
            box = res["boxes"][local_pos]
            writer.writerow(
                {
                    "row_index": gi,
                    "id": str(row["id"]),
                    "image_id": str(row["image_id"]),
                    "camera": str(res["cameras"][local_pos]),
                    "sequence": str(res["sequences"][local_pos]),
                    "datetime": str(row["datetime"]),
                    "truth": str(res["truth"][local_pos]),
                    "is_known": bool(str(res["truth"][local_pos]) in classes_set),
                    "geometry_verified": bool(res["geometry_verified"][local_pos]),
                    "geometry_source": sources_by_idx.get(gi, "missing"),
                    "bbox_x1": float(box[0]),
                    "bbox_y1": float(box[1]),
                    "bbox_x2": float(box[2]),
                    "bbox_y2": float(box[3]),
                    "baseline_pred": str(res["baseline_pred"][local_pos]),
                    "baseline_accepted": bool(res["baseline_accepted"][local_pos]),
                    "baseline_box_accepted": bool(res["baseline_box_accepted"][local_pos]),
                    "baseline_sequence_accepted": bool(res["baseline_sequence_accepted"][local_pos]),
                    "baseline_known_score": float(res["baseline_known_score"][local_pos]),
                    "baseline_box_known_score": float(res["baseline_box_known_score"][local_pos]),
                    "burst_suggested": prop is not None,
                    "burst_anchor_row_index": anchor_global,
                    "burst_anchor_id": anchor_id,
                    "burst_suggested_species": str(prop["species"]) if prop is not None else "",
                    "burst_cosine": float(prop["cosine"]) if prop is not None else "",
                    "burst_iou": float(prop["iou"]) if prop is not None else "",
                    "burst_seconds": float(prop["seconds"]) if prop is not None else "",
                    "final_pred": str(res["final_pred"][local_pos]),
                    "final_accepted": bool(res["final_accepted"][local_pos]),
                }
            )


def write_proposals_csv(path: Path, proposal_rows: list[dict[str, Any]]) -> None:
    """Write row-level proposal audit CSV."""
    fieldnames = [
        "split",
        "local_pos",
        "row_index",
        "id",
        "anchor_local_pos",
        "anchor_row_index",
        "anchor_id",
        "camera",
        "sequence",
        "frame",
        "anchor_frame",
        "truth",
        "truth_is_known",
        "baseline_pred",
        "suggested_species",
        "correct",
        "anchor_truth",
        "anchor_baseline_pred",
        "cosine",
        "iou",
        "seconds",
        "original_box_score",
        "original_box_threshold",
        "query_geometry_source",
        "anchor_geometry_source",
        "pair_geometry_verified",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in proposal_rows:
            writer.writerow(row)


def verify_from_saved_artifacts(
    out_dir: Path,
    summary: dict[str, Any],
    classes: np.ndarray,
) -> dict[str, Any]:
    """Recompute all C and E metrics and subsets directly from saved CSV and NPZ files."""
    checks: dict[str, Any] = {}
    with np.load(out_dir / "paired_predictions.npz", allow_pickle=False) as npz_data:
        npz_classes = np.asarray(npz_data["classes"], dtype=str)
        if not np.array_equal(npz_classes, classes):
            raise ValueError("Saved NPZ classes mismatch")
        for split_key, csv_name in (("C", "paired_predictions_C.csv"), ("E", "paired_predictions.csv")):
            prefix = split_key.lower()
            csv_rows = list(csv.DictReader((out_dir / csv_name).open("r", encoding="utf-8")))
            truth_csv = np.asarray([r["truth"] for r in csv_rows], dtype=str)
            cam_csv = np.asarray([r["camera"] for r in csv_rows], dtype=str)
            seq_csv = np.asarray([r["sequence"] for r in csv_rows], dtype=str)
            base_pred_csv = np.asarray([r["baseline_pred"] for r in csv_rows], dtype=str)
            base_acc_csv = np.asarray([r["baseline_accepted"] == "True" for r in csv_rows], dtype=bool)
            final_pred_csv = np.asarray([r["final_pred"] for r in csv_rows], dtype=str)
            final_acc_csv = np.asarray([r["final_accepted"] == "True" for r in csv_rows], dtype=bool)
            sugg_csv = np.asarray([r["burst_suggested"] == "True" for r in csv_rows], dtype=bool)

            # Parity between CSV and NPZ
            np.testing.assert_array_equal(truth_csv, npz_data[f"{prefix}_truth"])
            np.testing.assert_array_equal(base_pred_csv, npz_data[f"{prefix}_baseline_pred"])
            np.testing.assert_array_equal(base_acc_csv, npz_data[f"{prefix}_baseline_accepted"])
            np.testing.assert_array_equal(final_pred_csv, npz_data[f"{prefix}_final_pred"])
            np.testing.assert_array_equal(final_acc_csv, npz_data[f"{prefix}_final_accepted"])
            np.testing.assert_array_equal(sugg_csv, npz_data[f"{prefix}_burst_suggested"])

            # Accepted baseline labels must be strictly preserved
            if not np.all(final_acc_csv[base_acc_csv]):
                raise AssertionError(f"{split_key}: baseline accepted row became rejected")
            if not np.array_equal(final_pred_csv[base_acc_csv], base_pred_csv[base_acc_csv]):
                raise AssertionError(f"{split_key}: baseline accepted label was altered")
            if np.any(sugg_csv & base_acc_csv):
                raise AssertionError(f"{split_key}: suggestion applied to baseline accepted row")

            re_base = compute_metrics(truth_csv, base_pred_csv, base_acc_csv, npz_classes)
            re_burst = compute_metrics(truth_csv, final_pred_csv, final_acc_csv, npz_classes)
            expected_split = summary["scopes"][split_key]

            for label, actual, expected in (
                ("baseline", re_base, expected_split["baseline"]),
                ("burst_supported", re_burst, expected_split["burst_supported"]),
            ):
                for k, v in expected.items():
                    if v is None:
                        assert actual[k] is None, f"{split_key}.{label}.{k}"
                    elif isinstance(v, float):
                        assert abs(actual[k] - v) <= 1e-12, f"{split_key}.{label}.{k}"
                    else:
                        assert actual[k] == v, f"{split_key}.{label}.{k}"

            # Recompute proposal summary from CSV
            sugg_known = np.isin(truth_csv[sugg_csv], npz_classes)
            sugg_corr = int((sugg_known & (final_pred_csv[sugg_csv] == truth_csv[sugg_csv])).sum())
            sugg_wrong = int((sugg_known & (final_pred_csv[sugg_csv] != truth_csv[sugg_csv])).sum())
            sugg_unk = int((~sugg_known).sum())
            assert int(sugg_csv.sum()) == expected_split["proposals"]["proposals_total"]
            assert sugg_corr == expected_split["proposals"]["proposals_known_correct"]
            assert sugg_wrong == expected_split["proposals"]["proposals_known_wrong"]
            assert sugg_unk == expected_split["proposals"]["proposals_unknown"]

            # Recompute subsets from CSV
            sub_masks = build_subset_masks(truth_csv, cam_csv, seq_csv, npz_classes)
            for sub_name, mask in sub_masks.items():
                sub_exp = expected_split["subsets"][sub_name]
                assert int(mask.sum()) == sub_exp["rows"]
                sub_base = compute_metrics(
                    truth_csv[mask], base_pred_csv[mask], base_acc_csv[mask], npz_classes
                )
                sub_burst = compute_metrics(
                    truth_csv[mask], final_pred_csv[mask], final_acc_csv[mask], npz_classes
                )
                for label, actual, expected in (
                    ("baseline", sub_base, sub_exp["baseline"]),
                    ("burst_supported", sub_burst, sub_exp["burst_supported"]),
                ):
                    for k, v in expected.items():
                        if v is None:
                            assert actual[k] is None, f"{split_key}.{sub_name}.{label}.{k}"
                        elif isinstance(v, float):
                            assert abs(actual[k] - v) <= 1e-12, f"{split_key}.{sub_name}.{label}.{k}"
                        else:
                            assert actual[k] == v, f"{split_key}.{sub_name}.{label}.{k}"

            checks[split_key] = {
                "csv_file": csv_name,
                "rows_verified": len(csv_rows),
                "baseline_metrics_exact": True,
                "burst_metrics_exact": True,
                "proposal_counts_exact": True,
                "subset_metrics_exact": True,
                "accepted_baseline_preserved": True,
            }
    return {
        "passed": True,
        "artifact_sha256": {
            "paired_predictions.csv": file_sha256(out_dir / "paired_predictions.csv"),
            "paired_predictions_C.csv": file_sha256(out_dir / "paired_predictions_C.csv"),
            "paired_predictions.npz": file_sha256(out_dir / "paired_predictions.npz"),
            "proposals_C.csv": file_sha256(out_dir / "proposals_C.csv"),
            "proposals_E.csv": file_sha256(out_dir / "proposals_E.csv"),
            "summary.json": file_sha256(out_dir / "summary.json"),
        },
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_TARGET_MANIFEST)
    parser.add_argument("--old-dir", type=Path, default=DEFAULT_OLD_DIR)
    parser.add_argument("--local-dir", type=Path, default=DEFAULT_LOCAL_DIR)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE_DIR)
    parser.add_argument("--stress-json", type=Path, default=DEFAULT_STRESS_JSON)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    with threadpool_limits(limits=4):
        model, model_prov = load_frozen_target_model(args.manifest)
        rows = rows_read(args.local_dir / "current_reviewed.jsonl")
        protocol = read(args.local_dir / "partition.json")
        assignments = {int(k): v for k, v in protocol["assignments"].items()}

        features_path = args.old_dir / "features.npy"
        raw_cache = np.load(features_path, allow_pickle=False, mmap_mode="r")
        raw = raw_cache[[r["feature_index"] for r in rows]]

        def choose(names: set[str]) -> np.ndarray:
            return np.asarray(sorted(i for i, p in assignments.items() if p in names), dtype=np.int64)

        c_indices = choose({"calibration", "calibration_unknown"})
        e_indices = choose({"evaluation", "evaluation_unknown"})
        ce_indices = np.sort(np.concatenate([c_indices, e_indices]))

        boxes_by_idx, sources_by_idx, geom_audit = recover_ce_geometry(
            rows, ce_indices, args.data_dir
        )

        cq = query(rows, raw, c_indices)
        eq = query(rows, raw, e_indices)
        c_pred = predict_experiment_target(model, cq)
        e_pred = predict_experiment_target(model, eq)

        c_eval = evaluate_split("C", rows, c_indices, cq, c_pred, boxes_by_idx, sources_by_idx)
        e_eval = evaluate_split("E", rows, e_indices, eq, e_pred, boxes_by_idx, sources_by_idx)

        parity = check_baseline_parity(args.baseline_dir, c_eval, e_eval)

    helper_path = REPO / "scripts/experiments/diagnose_burst_support.py"
    stress_ref = None
    if args.stress_json.exists():
        stress_data = json.loads(args.stress_json.read_text(encoding="utf-8"))
        stress_ref = {
            "artifact": str(args.stress_json),
            "artifact_sha256": file_sha256(args.stress_json),
            "diagnostic_only": True,
            "spatial_metadata_missing_in_stress": True,
            "C_suggestions": stress_data["scopes"]["C"]["suggestions"],
            "C_correct": stress_data["scopes"]["C"]["suggested_known_correct"],
            "C_wrong": stress_data["scopes"]["C"]["suggested_known_wrong"],
            "E_suggestions": stress_data["scopes"]["E"]["suggestions"],
            "E_correct": stress_data["scopes"]["E"]["suggested_known_correct"],
            "E_wrong": stress_data["scopes"]["E"]["suggested_known_wrong"],
        }

    write_paired_csv(args.out_dir / "paired_predictions.csv", rows, e_eval, sources_by_idx)
    write_paired_csv(args.out_dir / "paired_predictions_C.csv", rows, c_eval, sources_by_idx)
    write_proposals_csv(args.out_dir / "proposals_C.csv", c_eval["proposal_rows"])
    write_proposals_csv(args.out_dir / "proposals_E.csv", e_eval["proposal_rows"])

    np.savez(
        args.out_dir / "paired_predictions.npz",
        classes=e_eval["classes"],
        c_indices=c_eval["indices"],
        c_truth=c_eval["truth"],
        c_cameras=c_eval["cameras"],
        c_sequences=c_eval["sequences"],
        c_frames=c_eval["frames"],
        c_boxes=c_eval["boxes"],
        c_geometry_verified=c_eval["geometry_verified"],
        c_baseline_pred=c_eval["baseline_pred"],
        c_baseline_accepted=c_eval["baseline_accepted"],
        c_baseline_box_accepted=c_eval["baseline_box_accepted"],
        c_baseline_sequence_accepted=c_eval["baseline_sequence_accepted"],
        c_baseline_known_score=c_eval["baseline_known_score"],
        c_baseline_box_known_score=c_eval["baseline_box_known_score"],
        c_burst_suggested=np.asarray(
            [i in c_eval["proposals"] for i in range(len(c_indices))], dtype=bool
        ),
        c_final_pred=c_eval["final_pred"],
        c_final_accepted=c_eval["final_accepted"],
        e_indices=e_eval["indices"],
        e_truth=e_eval["truth"],
        e_cameras=e_eval["cameras"],
        e_sequences=e_eval["sequences"],
        e_frames=e_eval["frames"],
        e_boxes=e_eval["boxes"],
        e_geometry_verified=e_eval["geometry_verified"],
        e_baseline_pred=e_eval["baseline_pred"],
        e_baseline_accepted=e_eval["baseline_accepted"],
        e_baseline_box_accepted=e_eval["baseline_box_accepted"],
        e_baseline_sequence_accepted=e_eval["baseline_sequence_accepted"],
        e_baseline_known_score=e_eval["baseline_known_score"],
        e_baseline_box_known_score=e_eval["baseline_box_known_score"],
        e_burst_suggested=np.asarray(
            [i in e_eval["proposals"] for i in range(len(e_indices))], dtype=bool
        ),
        e_final_pred=e_eval["final_pred"],
        e_final_accepted=e_eval["final_accepted"],
    )

    summary = {
        "protocol": {
            "dataset": "LOCAL",
            "split": "camera_split (frozen 2026-11-14)",
            "frozen_rules": {
                "max_seconds": MAX_SECONDS,
                "max_box_deficit": MAX_BOX_DEFICIT,
                "min_cosine": MIN_COSINE,
                "min_iou": MIN_IOU,
                "anchors": "original_accepted_only",
                "candidate_support": "own_top3_from_fused_scores",
                "conflict_handling": "abstain_on_conflicting_anchors",
                "preserve_accepted_baseline_labels": True,
                "feature_input": "raw_dinov3_crop_embeddings",
                "frame_input": "image_id",
                "box_input": "normalized_xyxy_from_catalog_bbox",
            },
            "limitations": [
                "Previously exposed camera-held-out diagnostic on historical reviewed photos; explicitly NOT a new blind test.",
                "Unknown evaluation split contains only 28 images across 21 species (calibration unknown: 27 images across 18 species).",
                "Burst-support proposals remain uncalibrated suggestions applied only to baseline-rejected crops; thresholds were not re-calibrated.",
            ],
        },
        "provenance": {
            **model_prov,
            "helper_file": str(helper_path),
            "helper_sha256": file_sha256(helper_path),
            "eval_script": str(Path(__file__).resolve()),
            "eval_script_sha256": file_sha256(Path(__file__).resolve()),
            "features_npy": str(features_path),
            "features_sha256": file_sha256(features_path),
            "current_reviewed_jsonl": str(args.local_dir / "current_reviewed.jsonl"),
            "current_reviewed_sha256": file_sha256(args.local_dir / "current_reviewed.jsonl"),
            "partition_json": str(args.local_dir / "partition.json"),
            "partition_sha256": file_sha256(args.local_dir / "partition.json"),
            "compare_protocols_py": str(REPO / "scripts/experiments/compare_local_dinov3_protocols.py"),
            "compare_protocols_sha256": file_sha256(REPO / "scripts/experiments/compare_local_dinov3_protocols.py"),
        },
        "baseline_replay_parity": parity,
        "geometry_coverage": {
            "overall_ce": geom_audit,
            "C": c_eval["geometry_coverage"],
            "E": e_eval["geometry_coverage"],
        },
        "spatial_unconstrained_stress_diagnostic_ref": stress_ref,
        "scopes": {
            "C": {
                "proposals": c_eval["proposal_summary"],
                "baseline": c_eval["baseline_metrics"],
                "burst_supported": c_eval["burst_supported_metrics"],
                "delta": c_eval["delta"],
                "subsets": c_eval["subsets"],
            },
            "E": {
                "proposals": e_eval["proposal_summary"],
                "baseline": e_eval["baseline_metrics"],
                "burst_supported": e_eval["burst_supported_metrics"],
                "delta": e_eval["delta"],
                "subsets": e_eval["subsets"],
            },
        },
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    verification = verify_from_saved_artifacts(args.out_dir, summary, e_eval["classes"])
    (args.out_dir / "verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        json.dumps(
            {
                "out_dir": str(args.out_dir),
                "geometry_verified": f"{geom_audit['verified_geometry_rows']}/{geom_audit['total_ce_rows']}",
                "baseline_parity": parity["passed"],
                "verification_passed": verification["passed"],
                "C_proposals": c_eval["proposal_summary"],
                "E_proposals": e_eval["proposal_summary"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
