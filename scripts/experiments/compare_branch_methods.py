"""Frozen crop-level benchmark: current photo pipeline, target trial, plain Ridge.

No image/model/settings writes. Historical E is exposed, never used for tuning.
Current method means dirty working-tree photo finalization, not merely branch HEAD.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import time
import zipfile

import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from scripts.experiments.compare_local_dinov3_protocols import query, read, rows_read
from scripts.experiments.evaluate_burst_support_local import (
    compute_metrics, load_frozen_target_model, predict_experiment_target,
    recover_ce_geometry,
)
from system.dinov3.context import FastCausalHistoryIndex, HistoryConfig, group_job_events
from system.dinov3.experiment import EXPERIMENT_RECIPE, PRODUCTION_RECIPE
from system.dinov3.history_acceleration import adapt_history_for_job
from system.dinov3.model import DinoV3RidgeWithinModel, unit

ENCODER = "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
METHODS = (
    "ridge_raw_uniform", "ridge_same_head_only", "target_trial",
    "current_experiment", "current_production",
)
NAMES = {
    "ridge_raw_uniform": "纯 Ridge（原始特征、样本等权）",
    "ridge_same_head_only": "原模型 Ridge 头单独分类（保留训练白化与分层权重）",
    "target_trial": "目标拒识试验 experiment_target",
    "current_experiment": "当前工作区 experiment_full（目标轨迹）",
    "current_production": "当前工作区 production_dual（目标轨迹）",
}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8")


def csvwrite(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def load(path):
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k].copy() for k in f.files}


def log(message):
    print(time.strftime("%H:%M:%S"), message, flush=True)


class Audit:
    def __init__(self):
        self.files = {}

    def checked(self, path, expected=None):
        path = Path(path).resolve()
        actual = digest(path)
        if expected is not None and actual != expected:
            raise ValueError(f"Frozen input hash mismatch: {path}")
        self.files[str(path)] = actual
        return path


def fit_plain_ridge(features, labels, ridge=0.01):
    """Ordinary equal-sample multiclass Ridge, mean squared loss, free intercept.

    Fixed lambda, no C/E selection, no class/camera/sequence weights or whitening.
    """
    x = np.asarray(features, np.float64)
    labels = np.asarray(labels)
    if x.ndim != 2 or len(x) != len(labels) or len(x) < 2 or not np.isfinite(x).all():
        raise ValueError("Ridge requires finite aligned training rows")
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Ridge lambda must be positive")
    classes, inverse = np.unique(labels, return_inverse=True)
    if len(classes) < 2:
        raise ValueError("At least two training classes required")
    n, d = x.shape
    xm = x.mean(0)
    ym = np.bincount(inverse, minlength=len(classes)) / n
    gram = x.T @ x / n - np.outer(xm, xm)
    gram.flat[::d + 1] += ridge
    cross = np.stack([x[inverse == k].sum(0) / n for k in range(len(classes))], axis=1)
    cross -= xm[:, None] * ym[None, :]
    coef = np.linalg.solve(gram, cross)
    residual = float(np.max(np.abs(gram @ coef - cross)))
    if residual > 1e-9:
        raise ValueError("Ridge solve failed normal-equation verification")
    return dict(classes=classes, coef=coef, intercept=ym - xm @ coef,
                ridge=float(ridge), solve_residual=residual, samples=n)


def plain_predict(head, raw):
    scores = np.asarray(raw, np.float64) @ head["coef"] + head["intercept"]
    return dict(predictions=head["classes"][scores.argmax(1)],
                accepted=np.ones(len(raw), dtype=bool), fused_scores=scores)


def current_query(q, boxes):
    """Numerical adapter of processor.finalize_photo_job's grouping/history calls.

    No labels used. Original frame identity + detector slot, real bbox, raw features.
    Caller supplies one split at a time, never borrowing C/E history across splits.
    """
    if len(boxes) != len(q["raw"]) or not all(b is not None for b in boxes):
        raise ValueError("Every current-pipeline row needs a verified bbox")
    records = []
    for i in range(len(q["raw"])):
        records.append(dict(crop_idx=i, camera_id=str(q["cameras"][i]),
                            date_taken=str(q["dates"][i]), path=str(q["frames"][i]),
                            content_hash=str(q["contents"][i]), box_index=int(q["slots"][i]),
                            raw_embedding=q["raw"][i], bbox=list(boxes[i]),
                            detector_category=None))
    grouped = group_job_events(records, gap_seconds=1800)
    by_row = {r["crop_idx"]: r for r in grouped}
    if set(by_row) != set(range(len(records))):
        raise ValueError("Grouping lost/duplicated rows")
    grouped = [by_row[i] for i in range(len(records))]
    history_rows = [dict(camera_id=r["camera_id"], seq_id=r["event_id"],
                         datetime=r["datetime"], content_hash=r["content_hash"],
                         content_id=r["content_hash"]) for r in grouped]
    config = HistoryConfig(days=7.0, max_history=64, short_term=0, seed=20261105)
    index = FastCausalHistoryIndex(history_rows, config=config)
    history = np.full((len(records), config.max_history), -1, dtype=np.int64)
    for begin in range(0, len(records), 256):
        history[begin:begin + 256] = index.build(range(begin, min(begin + 256, len(records)))).indices
    for i, row in enumerate(history):
        valid = row[row >= 0]
        if not len(valid):
            continue
        query_row = history_rows[i]
        for j in valid:
            other = history_rows[int(j)]
            if (other["camera_id"] != query_row["camera_id"]
                    or other["datetime"] >= query_row["datetime"]
                    or other["seq_id"] == query_row["seq_id"]
                    or other["content_id"] == query_row["content_id"]):
                raise ValueError("Invalid causal history")
    result = dict(q)
    result.update(adapted=adapt_history_for_job(q["raw"], history, device="cpu"),
                  sequences=np.asarray([r["track_id"] for r in grouped]),
                  events=np.asarray([r["event_id"] for r in grouped]),
                  sites=np.asarray(q["cameras"]), history=history)
    # Same-frame targets must never merge, except actual duplicate crop slots.
    seen = {}
    for i, frame in enumerate(q["frames"]):
        key = (str(q["cameras"][i]), str(frame), str(result["sequences"][i]))
        slot = int(q["slots"][i])
        if key in seen and seen[key] != slot:
            raise ValueError("Same-frame distinct boxes shared one track")
        seen[key] = slot
    return result, dict(events=len(np.unique(result["events"])),
                        tracks=len(np.unique(result["sequences"])),
                        rows_with_history=int((history >= 0).any(1).sum()),
                        causal_and_same_frame_checks_passed=True,
                        detector_category_metadata_available=False)


def predict(model, q):
    return model.predict(q["raw"], q["cameras"], q["sequences"],
                         contents=q["contents"], sites=q.get("sites", q["cameras"]),
                         adapted_features=q["adapted"])


def calibrate(model, q):
    return model.calibrate(q["raw"], q["labels"], q["cameras"], q["sequences"],
                           contents=q["contents"], sites=q.get("sites", q["cameras"]),
                           adapted_features=q["adapted"])


def isolation_check(groups, keys):
    audit = {}
    for a, b in (("B", "C"), ("B", "E"), ("C", "E")):
        for key in keys:
            overlap = np.intersect1d(groups[a][key], groups[b][key])
            audit[f"{a}_{b}_{key}"] = len(overlap)
            if len(overlap):
                raise ValueError(f"Leakage {a}/{b}/{key}: {overlap[:3]}")
    return audit


def local_data(audit, out):
    folder = REPO / "runs/local_protocol_comparison_20261114"
    prior = read(REPO / "runs/target_recipe_comparison_20261116/local/summary.json")
    prov = prior["provenance"]
    rows = rows_read(audit.checked(folder / "current_reviewed.jsonl", prov["current_reviewed_sha256"]))
    partition = read(audit.checked(folder / "partition.json", prov["partition_sha256"]))
    raw_all = np.load(audit.checked(REPO / "runs/dinov3_reviewed_20261107/features.npy",
                                   prov["features_sha256"]), mmap_mode="r", allow_pickle=False)
    raw = raw_all[[r["feature_index"] for r in rows]]
    assigns = partition["assignments"]
    ids = {scope: np.asarray(sorted(int(k) for k, v in assigns.items() if v in names))
           for scope, names in (("B", {"bank"}),
                                ("C", {"calibration", "calibration_unknown"}),
                                ("E", {"evaluation", "evaluation_unknown"}))}
    # Confirm the frozen Bank, not the reserve/previous training split.
    bank_rows = rows_read(audit.checked(folder / "bank.jsonl"))
    np.testing.assert_array_equal(ids["B"], [r["row_index"] for r in bank_rows])
    groups = {s: {"camera": np.asarray([rows[i]["camera"] for i in ii]),
                  "source": np.asarray([rows[i]["source_sha256"] or rows[i]["sha256"] for i in ii]),
                  "crop": np.asarray([rows[i]["sha256"] for i in ii])} for s, ii in ids.items()}
    isolation = isolation_check(groups, ("camera", "source", "crop"))
    ce = np.sort(np.r_[ids["C"], ids["E"]])
    boxes, _, geometry = recover_ce_geometry(rows, ce, Path("F:/files/python/Neri_plus/data"))
    if len(boxes) != len(ce):
        raise ValueError("Incomplete local geometry")
    write(out / "local_geometry_audit.json", geometry)
    queries = {}
    for scope in ("C", "E"):
        ii = ids[scope]
        log(f"LOCAL historical query {scope} n={len(ii)}")
        q = query(rows, raw, ii)
        q.update(dates=np.asarray([rows[i]["datetime"] or "" for i in ii]),
                 frames=groups[scope]["source"],
                 slots=np.asarray([int(str(rows[i]["id"]).rsplit("_", 1)[-1])
                                   if str(rows[i]["id"]).rsplit("_", 1)[-1].isdigit() else 0 for i in ii]),
                 sites=q["cameras"])
        queries[scope] = q
    base = DinoV3RidgeWithinModel.load(audit.checked(prov["frozen_dual_model"], prov["frozen_dual_sha256"]))
    target, target_prov = load_frozen_target_model(REPO / "res/model/cls/user/dinov3-target-trial.neri.json")
    for key in ("target_checkpoint", "target_calibration"):
        audit.checked(target_prov[key], target_prov[key + "_sha256"])
    np.testing.assert_array_equal(base.ridge_head.coef_, target.ridge_head.coef_)
    np.testing.assert_array_equal(base.ridge_head.intercept_, target.ridge_head.intercept_)
    np.testing.assert_array_equal(base.classes_, target.classes_)
    np.testing.assert_array_equal(base.origin_, target.origin_)
    np.testing.assert_array_equal(base.transform_, target.transform_)
    # Check the fitted bank is unchanged from the declared training rows.
    refit = DinoV3RidgeWithinModel(ridge=base.ridge, weighting=base.weighting).fit(
        raw[ids["B"]], [rows[i]["species"] for i in ids["B"]], groups["B"]["camera"],
        [rows[i]["sequence"] for i in ids["B"]], origin=base.origin_, transform=base.transform_)
    np.testing.assert_allclose(refit.ridge_head.coef_, base.ridge_head.coef_, atol=1e-10, rtol=0)
    bank = dict(raw=raw[ids["B"]], labels=np.asarray([rows[i]["species"] for i in ids["B"]]))
    return bank, queries, {s: [boxes[int(i)] for i in ids[s]] for s in ("C", "E")}, base, target, isolation


def historical_adapt(raw, indices, history):
    """Frozen float32 iWildCam attention arithmetic; verified against saved scores."""
    output = raw[indices].copy()
    for begin in range(0, len(indices), 128):
        hh = history[begin:begin + 128]
        valid = hh >= 0
        active = valid.any(1)
        if not active.any():
            continue
        q = raw[indices[begin:begin + len(hh)]][active]
        h = raw[hh[active].clip(min=0)].copy()
        mask = valid[active]
        h[~mask] = 0
        logits = np.einsum("bd,bmd->bm", unit(q), unit(h)) / .1
        logits[~mask] = -np.inf
        weights = np.exp(logits - logits.max(1, keepdims=True))
        weights /= weights.sum(1, keepdims=True)
        pooled = np.einsum("bm,bmd->bd", weights, h)
        output[begin + np.flatnonzero(active)] = unit(.9 * q + .1 * pooled)
    return output


def iwildcam_data(audit, source):
    frozen_folder = REPO / "runs/target_recipe_comparison_20261116/iwildcam_verified"
    hashes = read(frozen_folder / "source_hashes.json")
    # Verify every frozen input/reference from the prior paired study.
    for path, expected in hashes.items():
        audit.checked(path, expected)
    prior = source / "runs/dinov3_context_comparison_20261107"
    replay = source / "runs/dinov3_macro400_replay_20261107"
    ledger = source / "runs/review_quality_macro_20261105"
    rows = read(source / "runs/iwildcam_initial_human_tests_20260930/features/dinov2/manifest.json")["rows"]
    parts = load(ledger / "partition.npz")
    raw = np.zeros((len(rows), 768), dtype=np.float32)
    present = np.zeros(len(rows), dtype=bool)
    for folder in (prior / "dinov3_features", replay / "dinov3_features"):
        verification = read(folder / "verification.json")
        features = np.load(audit.checked(folder / "features_subset.npy", verification["features_sha256"]), allow_pickle=False)
        indices = np.load(audit.checked(folder / "indices.npy", verification["indices_sha256"]), allow_pickle=False)
        if present[indices].any():
            np.testing.assert_array_equal(raw[indices[present[indices]]], features[present[indices]])
        raw[indices] = features
        present[indices] = True
    if read(prior / "dinov3_features/protocol.json")["weight_sha256"] != ENCODER:
        raise ValueError("Wrong iWildCam encoder")
    raw = unit(raw)
    meta = {k: np.asarray([str(r[k]) for r in rows]) for k in
            ("species", "camera_component", "location", "seq_id", "jpeg_md5", "image_id", "datetime")}
    pool_ids = {"B": parts["bank"], "C": parts["val"], "E": parts["evaluation"]}
    groups = {s: {k: v[ii] for k, v in meta.items()} for s, ii in pool_ids.items()}
    isolation = isolation_check(groups, ("camera_component", "image_id", "jpeg_md5"))
    geometry = load(prior / "dinov3/geometry.npz")
    queries, boxes = {}, {}
    for scope, key, name in (("C", "val", "validation"), ("E", "evaluation", "evaluation")):
        ii = parts[key]
        if not present[ii].all():
            raise ValueError("Missing evaluation features")
        history = load(ledger / f"numeric/history_{name}.npz")
        np.testing.assert_array_equal(ii, history["indices"])
        hi = history["history"][history["history"] >= 0]
        if not present[hi].all() or not np.isin(hi, ii).all():
            raise ValueError("Missing/cross-split historical features")
        log(f"IWILDCAM historical query {scope} n={len(ii)}")
        adapted = historical_adapt(raw, ii, history["history"])
        queries[scope] = dict(indices=ii, raw=raw[ii], adapted=adapted,
                             labels=meta["species"][ii], cameras=meta["camera_component"][ii],
                             sites=meta["location"][ii], sequences=meta["seq_id"][ii],
                             contents=meta["jpeg_md5"][ii], frames=meta["image_id"][ii],
                             dates=meta["datetime"][ii], slots=np.zeros(len(ii), dtype=int))
        boxes[scope] = []
        for i in ii:
            box = rows[int(i)]["bbox_norm"]
            if len(box) != 4 or not np.isfinite(box).all() or min(box[2:]) <= 0:
                raise ValueError("Invalid iWildCam original bbox")
            x, y, w, h = box
            boxes[scope].append([x, y, x + w, y + h])
    return raw, present, meta, geometry, queries, boxes, isolation


def check_target_parity(dataset, scope, q, result, classes):
    if dataset == "local":
        folder = REPO / "runs/target_recipe_comparison_20261116/local"
        if scope == "E":
            saved = load(folder / "paired_predictions.npz")
            np.testing.assert_array_equal(q["indices"], saved["e_indices"])
            np.testing.assert_array_equal(classes, saved["classes"])
            for key, saved_key in (("predictions", "experiment_target_pred"),
                                   ("accepted", "experiment_target_accepted"),
                                   ("box_accepted", "experiment_target_box_accepted"),
                                   ("sequence_accepted", "experiment_target_sequence_accepted")):
                np.testing.assert_array_equal(result[key], saved[saved_key])
            error = float(np.max(abs(result["known_score"] - saved["experiment_target_score"])))
            np.testing.assert_allclose(result["known_score"], saved["experiment_target_score"], atol=1e-10, rtol=0)
        else:
            prior = read(folder / "summary.json")["calibration_metrics"]["experiment_target"]
            actual = compute_metrics(q["labels"], result["predictions"], result["accepted"], classes)
            for k, v in prior.items():
                if k in actual and v is not None:
                    np.testing.assert_allclose(actual[k], v, atol=1e-12, rtol=0)
            error = None
    else:
        state = dataset.split("_")[-1]
        saved = load(REPO / "runs/target_recipe_comparison_20261116/iwildcam_verified" / state / f"experiment_target_{scope}.npz")
        np.testing.assert_array_equal(q["indices"], saved["indices"])
        np.testing.assert_array_equal(classes, saved["classes"])
        for key in ("predictions", "accepted", "box_accepted"):
            np.testing.assert_array_equal(result[key], saved[key])
        error = float(np.max(abs(result["known_score"] - saved["known_score"])))
        np.testing.assert_allclose(result["known_score"], saved["known_score"], atol=3e-6, rtol=0)
    return dict(decisions_equal=True, max_gate_error=error)


def evaluate(dataset, bank, queries, boxes, base, target, out, isolation):
    out = out / dataset
    out.mkdir()
    write(out / "isolation.json", isolation)
    log(f"{dataset} fit plain Ridge: {len(bank['raw'])} training crops")
    plain = fit_plain_ridge(bank["raw"], bank["labels"], ridge=base.ridge)
    np.testing.assert_array_equal(plain["classes"], base.classes_)
    np.savez_compressed(out / "ridge_raw_uniform_head.npz", **plain)
    current, grouping = {}, {}
    for scope in ("C", "E"):
        log(f"{dataset} rebuild CURRENT grouping/history {scope}")
        current[scope], grouping[scope] = current_query(queries[scope], boxes[scope])
        np.savez_compressed(out / f"current_query_{scope}.npz", indices=queries[scope]["indices"],
                            cameras=current[scope]["cameras"], events=current[scope]["events"],
                            sequences=current[scope]["sequences"], history=current[scope]["history"])
    write(out / "grouping_audit.json", grouping)
    experiment = deepcopy(base)
    experiment.inference_recipe, experiment.tau = EXPERIMENT_RECIPE, .5
    # Freeze original C calibration, matching installed policy: changed grouping
    # does not silently retrain thresholds using the new E behavior.
    log(f"{dataset} calibrate original C experiment recipe")
    calibrate(experiment, queries["C"])
    write(out / "calibration_current_experiment_original_C.json", experiment.calibration)
    write(out / "calibration_current_production_original_C.json", base.calibration)
    write(out / "calibration_target_trial_original_C.json", target.calibration)
    rows, per_species, parity, results = [], [], {}, {}
    for scope in ("C", "E"):
        q, cq = queries[scope], current[scope]
        for method in METHODS:
            log(f"{dataset} SCORE {scope} {method}")
            if method == "ridge_raw_uniform":
                result = plain_predict(plain, q["raw"])
            elif method == "ridge_same_head_only":
                scores = base.scores(q["raw"])
                result = dict(predictions=base.classes_[scores.argmax(1)],
                              accepted=np.ones(len(scores), bool), fused_scores=scores)
            elif method == "target_trial":
                result = predict_experiment_target(target, q)
                parity[scope] = check_target_parity(dataset, scope, q, result, base.classes_)
            else:
                result = predict(experiment if method == "current_experiment" else base, cq)
            path = out / f"{method}_{scope}.npz"
            keep = {k: result[k] for k in ("predictions", "accepted", "known_score", "box_accepted",
                    "sequence_accepted", "box_known_score", "sequence_known_score", "resolved_tracks") if k in result}
            np.savez_compressed(path, indices=q["indices"], labels=q["labels"], cameras=q["cameras"],
                                frames=q["frames"], classes=base.classes_, **keep)
            record = dict(dataset=dataset, scope=scope, method=method,
                          **compute_metrics(q["labels"], result["predictions"], result["accepted"], base.classes_))
            rows.append(record)
            for species in np.unique(q["labels"]):
                mask = q["labels"] == species
                correct = result["predictions"][mask] == species
                accepted = result["accepted"][mask]
                per_species.append(dict(dataset=dataset, scope=scope, method=method, species=species,
                                        known=bool(species in base.classes_), crops=int(mask.sum()),
                                        closed_correct=int(correct.sum()), accepted=int(accepted.sum()),
                                        correct_accepted=int((correct & accepted).sum())))
            if scope == "E":
                results[method] = {k: result[k] for k in ("predictions", "accepted")}
    csvwrite(out / "per_species.csv", per_species)
    q = queries["E"]
    csvwrite(out / "paired_predictions_E.csv", (
        dict(index=int(q["indices"][i]), truth=str(q["labels"][i]), camera=str(q["cameras"][i]),
             **{f"{method}_{key}": (bool(result[key][i]) if key == "accepted" else str(result[key][i]))
                for method, result in results.items() for key in ("predictions", "accepted")})
        for i in range(len(q["raw"]))
    ))
    # Independent reload of each decision file: recalculate all metrics.
    for row in rows:
        saved = load(out / f"{row['method']}_{row['scope']}.npz")
        actual = compute_metrics(saved["labels"], saved["predictions"], saved["accepted"], saved["classes"])
        for k, v in actual.items():
            if v is None:
                if row[k] is not None:
                    raise ValueError("Saved metric mismatch")
            else:
                np.testing.assert_allclose(row[k], v, atol=1e-12, rtol=0)
        if row["method"].startswith("ridge_") and not saved["accepted"].all():
            raise ValueError("Plain heads must have no rejection")
    verification = dict(passed=True, all_saved_metrics_recomputed=True, target_frozen_parity=parity,
                        source_camera_content_isolation=True, same_training_classes=True,
                        plain_ridge_solve_residual=plain["solve_residual"],
                        current_threshold_policy="original C thresholds, no regrouped C/E threshold refit",
                        current_no_evidence_weights=True, labels_not_used_for_grouping=True)
    write(out / "verification.json", verification)
    write(out / "metrics.json", rows)
    csvwrite(out / "metrics.csv", rows)
    return rows


def report(out, rows):
    def pct(v):
        return "—" if v is None else f"{100 * v:.2f}%"
    lines = ["# 两分支方法与纯 Ridge：固定裁图基准", "", "2026-11-17。当前方法为本次保存的工作区代码，包含尚未提交的目标轨迹修复。",
             "", "## 方法与冻结条件", "",
             "- 相同 DINOv3-B/16 编码器与原始特征缓存；同一域内完全相同的 Bank/C/E 与训练支持。",
             "- 纯 Ridge：原始单位化特征，样本等权普通 Ridge，带自由截距；lambda 沿用模型固定值 0.01，不调参。无白化、历史、融合、拒识或 Within。",
             "- Ridge 头单独分类：保留原模型训练时的白化和分层权重，仅逐裁图打分；无查询历史、融合和拒识。此项用于隔离推理后处理收益。",
             "- 目标试验：历史 experiment_target，使用原 C 拟合双门控、原历史输入和目标关联；决策与历史保存结果逐项核对。",
             "- 当前方法：直接调用工作区的真实事件/轨迹分组、因果历史、model.predict；分别报告 experiment_full 与 production_dual。",
             "- 当前门限按实际更新政策保留原 C 校准，不因重分组默默重校准；C 上的指标也完整保存，不保证重分组后仍满足 Macro90。",
             "- iWildCam N=0、N=400 为固定历史支持账本；N=400 不等于额外训练 400 张。跨状态已知类不同，不作因果收益比较。",
             "", "## E 结果", "",
             "闭集准确率：只对当前已知物种评分，不考虑是否拒识。正确接纳率：分类正确且通过拒识。宏平均对物种等权，微平均对裁图等权。", ""]
    for dataset in dict.fromkeys(r["dataset"] for r in rows):
        sample = next(r for r in rows if r["dataset"] == dataset and r["scope"] == "E")
        lines.extend([f"### {dataset}", "",
                      f"E 共 {sample['images']:,} 个裁图，已知 {sample['known_images']:,} 个／{sample['known_species']} 类，未知 {sample['unknown_images']:,} 个／{sample['unknown_species']} 类。", "",
                      "|方法|已知闭集准确率·宏|已知闭集准确率·微|正确接纳·宏|已知误拒·宏|未知拒识·宏|全部接纳标签精度·微|",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for r in rows:
            if r["dataset"] != dataset or r["scope"] != "E":
                continue
            keys = ("known_closed_accuracy_macro", "known_closed_accuracy_micro", "known_correct_acceptance_macro",
                    "known_false_rejection_macro", "unknown_rejection_macro", "overall_accepted_label_accuracy_micro")
            lines.append("|" + NAMES[r["method"]] + "|" + "|".join(pct(r[k]) for k in keys) + "|")
        lines.append("")
    lines.extend(["## 验证范围与限制", "",
                  "- 是重新运行的冻结特征裁图分类比较；不是重新提取全部图像特征，也不是端到端探测误检率评估。",
                  "- 两数据集为已研究过的历史留出数据，不是全新盲测；本地未知只有 28 个裁图，不能据此宣称倒木排除率。",
                  "- 当前照片分组用原图身份、真实归一化框和特征；数据不含可核验的通用探测类别元数据，因此不按物种真值伪造 person/vehicle 类别。此项新修复不在本基准覆盖范围内。",
                  "- iWildCam 每张原图只有一个选定目标裁图；两套缓存不含视频，本结果不能评价视频跟踪/播放或全部同帧多目标。",
                  "- Ridge 不拒识，未知拒识固定 0%；其闭集分类精度与带拒识方法的接纳后精度不可直接等同。",
                  "- 当前方法的轨迹、历史及门控与历史目标试验并非同一推理条件；这是整套方法比较，不能将差值归因于单一修改。",
                  "", "`metrics.csv` 含完整 C/E 指标；各数据集目录含逐裁图决策、逐物种统计、分组与泄漏审计、验证记录。`source_hashes.json` 和 `runtime-snapshot.zip` 固定本次代码与输入身份。", ""])
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf8")


def snapshot(out):
    paths = [Path(__file__), *sorted((REPO / "system/dinov3").glob("*.py")),
             REPO / "scripts/experiments/compare_local_dinov3_protocols.py",
             REPO / "scripts/experiments/evaluate_burst_support_local.py"]
    hashes = {str(p): digest(p) for p in paths}
    with zipfile.ZipFile(out / "runtime-snapshot.zip", "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in paths:
            z.write(p, p.relative_to(REPO).as_posix())
    write(out / "runtime_hashes.json", hashes)
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("F:/files/python/Neri_plus"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=("local", "iwildcam", "all"), default="all")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        raise FileExistsError("Use a fresh output folder")
    out.mkdir(parents=True)
    hashes = snapshot(out)
    write(out / "protocol.json", dict(methods=METHODS, encoder_sha256=ENCODER,
          ridge_lambda=.01, ridge_raw_sample_weighting="uniform", states=[0, 400],
          primary_current_recipe=EXPERIMENT_RECIPE, current_dirty_worktree=True,
          target_branch="codex/target-rejection-trial", target_commit="fc18c8160d8c512f368a76ab561b70cfa3dee1f8",
          E_used_for_tuning=False, historically_exposed_E=True, scope="cached still-image target crops",
          current_calibration="preserve original C calibration, no threshold refit after regrouping"))
    audit, all_rows = Audit(), []
    with threadpool_limits(limits=4):
        if args.dataset in ("local", "all"):
            log("LOAD local frozen inputs")
            data = local_data(audit, out)
            all_rows.extend(evaluate("local", *data[:5], out, data[5]))
            write(out / "metrics.json", all_rows)
        if args.dataset in ("iwildcam", "all"):
            log("LOAD iWildCam frozen inputs")
            raw, present, meta, geometry, queries, boxes, isolation = iwildcam_data(audit, args.source)
            reference = args.source / "runs/improved_head_gate_sizes_20261107/dinov3_B"
            for state in (0, 400):
                state_name = f"N{state:04d}"
                saved = load(reference / f"{state_name}_evaluation.npz")
                train = saved["train_indices"]
                if not present[train].all():
                    raise ValueError("Missing training features")
                if np.intersect1d(train, np.r_[queries["C"]["indices"], queries["E"]["indices"]]).size:
                    raise ValueError("Training rows leaked into C/E")
                log(f"FIT iWildCam fixed supports {state_name}: {len(train)}")
                base = DinoV3RidgeWithinModel().fit(raw[train], meta["species"][train],
                    meta["camera_component"][train], meta["seq_id"][train],
                    origin=geometry["within_origin"], transform=np.linalg.cholesky(geometry["within_precision"]))
                np.testing.assert_array_equal(base.classes_, saved["classes"])
                calibrate(base, queries["C"])
                target = deepcopy(base)
                target.tau = .5
                # Target rejection is exactly the production dual gate; classification
                # differs by the experiment blend. Independent replay verifies this.
                old_cal = read(REPO / "runs/target_recipe_comparison_20261116/iwildcam_verified" / state_name / "calibration_experiment_target.json")
                for k in ("threshold", "box_threshold"):
                    np.testing.assert_allclose(base.calibration[k], old_cal[k], atol=3e-6, rtol=0)
                bank = dict(raw=raw[train], labels=meta["species"][train])
                all_rows.extend(evaluate(f"iwildcam_{state_name}", bank, queries, boxes, base, target, out, isolation))
                write(out / "metrics.json", all_rows)
    changed = [p for p, h in hashes.items() if digest(p) != h]
    write(out / "source_hashes.json", audit.files)
    if changed:
        write(out / "verification.json", dict(passed=False, concurrently_changed_runtime=changed))
        raise ValueError(f"Runtime changed during benchmark: {changed}")
    csvwrite(out / "metrics.csv", all_rows)
    report(out, all_rows)
    write(out / "verification.json", dict(passed=True, runtime_unchanged_during_run=True,
          input_sha256_checked=True, source_files_checked=len(audit.files), methods=METHODS,
          datasets=list(dict.fromkeys(r["dataset"] for r in all_rows)),
          all_saved_metrics_recomputed=True, E_not_used_for_tuning=True))
    log(f"COMPLETE {out}")
    print(json.dumps([r for r in all_rows if r["scope"] == "E"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
