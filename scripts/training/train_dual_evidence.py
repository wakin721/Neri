"""Fit and export the paper's C1 model from a four-key isolated research split."""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
from pathlib import Path
import shutil
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from system.dinov3.dual_evidence import GEOMETRY_WEIGHTS, RECIPE, DualEvidenceModel, crop_sharpness
from system.dinov3.encoder import DinoV3Encoder, FEATURE_DIM, PREPROCESSING, sha256
from system.dinov3.runtime import read_manifest, resolve_manifest_asset


def robust_scale(values):
    center = np.median(values, axis=0)
    return np.stack((center, np.maximum(1.4826 * np.median(np.abs(values - center), axis=0), 1e-6)))


def fit_geometry(bank_x, bank_y, count):
    bases, centers, sizes = [], [], []
    for cls in range(count):
        values = bank_x[bank_y == cls]
        sizes.append(len(values))
        center = values.mean(axis=0)
        centers.append(center / np.linalg.norm(center))
        if len(values) == 1:
            bases.append(0.65)
            continue
        sim = values @ values.T
        np.fill_diagonal(sim, -2.0)
        k = min(2, len(values) - 1)
        bases.append(np.median(np.partition(sim, -k, axis=1)[:, -k:].mean(1)))
    counts = np.asarray(sizes, dtype=np.float32)
    fraction = counts / (counts + 4.0)
    bases = np.asarray(bases, dtype=np.float32)
    return fraction * bases + (1 - fraction) * np.median(bases), np.stack(centers)


def read_crop(row):
    with Image.open(BytesIO(Path(row["file"]).read_bytes())) as source:
        crop = source.convert("RGB")
    return crop, crop_sharpness(crop)


def extract(rows, indices, encoder, target):
    if target.is_file():
        with np.load(target, allow_pickle=False) as cache:
            if (np.array_equal(cache["indices"], indices)
                    and str(cache["encoder_sha256"].item()) == sha256(encoder.weights)):
                return cache["features"], cache["sharpness"]
        raise ValueError(f"Feature cache provenance differs: {target}")

    features = np.empty((len(indices), FEATURE_DIM), dtype=np.float32)
    sharpness = np.empty(len(indices), dtype=np.float32)
    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, len(indices), 128):
            stop = min(start + 128, len(indices))
            crops, scores = zip(*pool.map(read_crop, (rows[i] for i in indices[start:stop])))
            features[start:stop] = encoder.encode(crops)
            sharpness[start:stop] = scores
            if start % 1024 == 0 or stop == len(indices):
                print(f"Encoded {stop}/{len(indices)} crops", flush=True)
    temporary = target.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, indices=indices, features=features, sharpness=sharpness,
                 encoder_sha256=sha256(encoder.weights))
    temporary.replace(target)
    return features, sharpness


def fit_release(args, mb, split, encoder_manifest, encoder_payload):
    dataset = args.research / "runs/local_reviewed_48known_20261206"
    bench = args.research / "runs/local_reviewed_48known_bench_20261206"
    with (dataset / "merged_reviewed.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    partitions = dataset / mb.SPLIT_FILES[split]
    with partitions.open(encoding="utf-8-sig") as stream:
        uses = list(csv.DictReader(stream))
    known = set(json.loads((dataset / "resplit_v2_manifest.json").read_text("utf-8"))["known_species"])
    groups = mb.build_event_groups(rows, uses, known)
    added = [event for event in groups["reserve"] if event["species"] in mb.INCREMENTAL_12]
    if {event["species"] for event in added} != set(mb.INCREMENTAL_12):
        raise ValueError("The reserved split must cover all 12 new species.")

    digest = encoder_payload["encoder_sha256"]
    source_weights = resolve_manifest_asset(encoder_manifest, encoder_payload["encoder_weights"])
    source_code = resolve_manifest_asset(encoder_manifest, encoder_payload["encoder_code"])
    if sha256(source_weights) != digest:
        raise ValueError("Frozen encoder SHA-256 mismatch")
    if args.paper_cache:
        cache_file = bench / f"cache/views5_{split}_fp32.npz"
        with np.load(cache_file, allow_pickle=False) as cache:
            indices = cache["indices"]
            features = np.ascontiguousarray(cache["x5"][:, 0])
            sharpness = np.abs(cache["sharp"])
    else:
        indices = np.array(sorted({i for group in (groups["bank"], groups["cal"], groups["eval"], added)
                                   for event in group for i in event["take_3f"]}))
        encoder = DinoV3Encoder(source_weights, source_code, digest, device=args.device,
                                batch_size=args.batch_size)
        cache_file = args.output / f"global_{split}_fp32.npz"
        features, sharpness = extract(rows, indices, encoder, cache_file)
        del encoder

    lookup = {int(idx): pos for pos, idx in enumerate(indices)}
    for count, bank, classes in (
        (48, groups["bank"], np.array(sorted(known))),
        (60, groups["bank"] + added, np.array(sorted(known | set(mb.INCREMENTAL_12)))),
    ):
        bank_positions = [lookup[i] for event in bank for i in event["take_3f"]]
        bank_med = float(np.median(sharpness[bank_positions])) + 1e-6

        def pool(events, *, history):
            from system.dinov3.dual_evidence import pool_events

            picked, cameras, seqs, times, order, identities = [], [], [], [], [], []
            bounds = {}
            for n, event in enumerate(events):
                camera, sequence = event["camera"], event["sequence"]
                event_times = [rows[i].get("datetime") for i in event["all_rows"] if rows[i].get("datetime")]
                if event_times:
                    bounds[camera, sequence] = (min(event_times), max(event_times))
                for index in event["take_3f"]:
                    picked.append(lookup[index])
                    cameras.append(camera)
                    seqs.append(sequence if history else f"bank:{n}")
                    times.append(rows[index].get("datetime") if history else None)
                    order.append(rows[index]["id"])
                    identities.append(rows[index]["id"])

            pooled, owners = pool_events(
                features[picked], sharpness[picked], bank_med, cameras, seqs, identities, times, seqs,
                order, [history] * len(picked), known_bounds=bounds if history else None,
            )
            starts = np.cumsum([0] + [len(event["take_3f"]) for event in events[:-1]])
            return pooled[owners[starts]]

        print(f"Fitting C1 {split} {count} species from {len(bank)} events", flush=True)
        bank_x = pool(bank, history=False)
        calibration_x = pool(groups["cal"], history=True)
        evaluation_x = pool(groups["eval"], history=True)
        labels = np.array([event["species"] for event in bank])
        cal_label = np.array([event["species"] for event in groups["cal"]])
        eval_label = np.array([event["species"] for event in groups["eval"]])
        cal_known = np.isin(cal_label, classes)
        eval_known = np.isin(eval_label, classes)
        y = np.searchsorted(classes, labels)
        linear = LogisticRegression(C=5.0, class_weight="balanced", max_iter=1000).fit(bank_x, y)
        bases, centers = fit_geometry(bank_x, y, count)
        arrays = dict(classes=classes, bank_x=bank_x, bank_y=y, bases=bases, centers=centers,
                      coef=linear.coef_, intercept=linear.intercept_, geom_scale=[[0, 0, 0], [1, 1, 1]],
                      ml_scale=[0, 1], geo_scale=[0, 1], threshold=1.0,
                      bank_sharp_median=bank_med, encoder_sha256=digest)
        head = DualEvidenceModel(arrays)
        known_geometry = head.geometry(calibration_x[cal_known])
        geom_scale = robust_scale(known_geometry)
        known_geo = (((known_geometry - geom_scale[0]) / geom_scale[1]) * GEOMETRY_WEIGHTS).sum(axis=1)
        arrays.update(geom_scale=geom_scale, geo_scale=robust_scale(known_geo),
                      ml_scale=robust_scale(head.logits(calibration_x[cal_known]).max(axis=1)))
        head = DualEvidenceModel(arrays)
        _, _, _, cal_score = head.score(calibration_x)
        threshold, achieved = mb.fit_and_verify_threshold_f64(cal_score[~cal_known], cal_label[~cal_known], 0.90)
        arrays["threshold"] = np.float64(threshold)
        logits, _, _, scores = head.score(evaluation_x)
        prediction = classes[logits.argmax(axis=1)]
        accepted = scores >= threshold
        metrics = mb.compute_eval_metrics(prediction, accepted, scores, np.ones(len(scores), dtype=bool),
                                          eval_label, eval_known, np.ones(len(scores), dtype=bool))
        added_test = eval_known & ~np.isin(eval_label, sorted(known))
        matched = (prediction == eval_label) & accepted
        report = dict(split=split, classes=count, bank_events=len(bank), calibration_events=len(cal_label),
                      evaluation_events=len(eval_label), threshold=threshold, bank_sharp_median=bank_med,
                      calibration_unknown_macro_rejection=achieved, score_dtype=str(scores.dtype),
                      feature_source="research bfloat16 forward cache" if args.paper_cache else "desktop float32 forward",
                      encoder_sha256=digest, feature_cache_sha256=sha256(cache_file),
                      partition_sha256=sha256(partitions), metrics=metrics)
        if count == 60:
            report.update(reserved_support_events=len(added), new_species_events=int(added_test.sum()),
                          new_species_correct_acceptance=float(matched[added_test].mean()),
                          original_species_correct_acceptance=float(matched[eval_known & ~added_test].mean()))

        name = f"Neri-C1-{count}" if split == "split1" else f"Neri-C1-{count}-{split}"
        assets = args.output / "neri-c1-assets"
        assets.mkdir(exist_ok=True)
        if not (assets / "encoder.pth").exists():
            shutil.copyfile(source_weights, assets / "encoder.pth")
        if not (assets / "encoder-code").exists():
            shutil.copytree(source_code, assets / "encoder-code",
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", ".git"))
        if sha256(assets / "encoder.pth") != digest:
            raise ValueError("Packaged encoder SHA-256 mismatch")
        checkpoint = assets / f"c1-{split}-{count}.npz"
        np.savez(checkpoint, **arrays)
        payload = dict(schema_version=1, backend="dinov3", architecture="dinov3_vitb16",
                       head_type=RECIPE, inference_recipe=RECIPE, display_name=name,
                       feature_dim=FEATURE_DIM, preprocessing=PREPROCESSING,
                       event_aggregation="complete_sequence", requires_detector=True,
                       supports_video_all=False, supports_video_fast=True,
                       checkpoint=checkpoint.relative_to(args.output).as_posix(),
                       checkpoint_sha256=sha256(checkpoint),
                       encoder_sha256=digest,
                       encoder_precision="cuda_bfloat16" if args.paper_cache else "float32",
                       encoder_weights="neri-c1-assets/encoder.pth",
                       encoder_code="neri-c1-assets/encoder-code")
        manifest = args.output / f"{name}.neri.json"
        manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", "utf-8")
        read_manifest(manifest)
        (args.output / f"{name}.training.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", "utf-8")
        print(json.dumps(report, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--research", required=True, type=Path)
    parser.add_argument("--encoder-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", choices=["split1", "split2"], default="split1")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--paper-cache", action="store_true", help="Use the cached paper features for comparison")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sys.path.append(str(args.research.resolve()))
    from training import run_48known_main_benchmark as mb

    with threadpool_limits(limits=4):
        fit_release(args, mb, args.split, args.encoder_manifest, read_manifest(args.encoder_manifest))


if __name__ == "__main__":
    main()
