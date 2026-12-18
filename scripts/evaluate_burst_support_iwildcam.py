"""Paired iWildCam C/E validation of frozen bounded burst support, including true boxes."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
# Other chats may switch the shared checkout. Evaluate the preserved target
# runtime rather than modifying their branch or silently changing baselines.
SNAPSHOT = REPO/"runs/burst_support_validation_20261116/target-runtime"
if SNAPSHOT.is_dir():
    sys.path.insert(0, str(SNAPSHOT))
    # Import before legacy script helpers prepend the shared checkout again.
    import system.dinov3.model
from scripts.compare_local_dinov3_protocols import csvwrite, freeze, read, write
from scripts.compare_target_iwildcam import adapt, extended_metrics, load
from scripts.diagnose_burst_support import propose_support, MAX_SECONDS, MAX_BOX_DEFICIT, MIN_COSINE, MIN_IOU
from scripts.expand_dinov3_calibration import paired_interval
from system.dinov3.encoder import sha256
from system.dinov3.model import DinoV3RidgeWithinModel, unit
from system.dinov3.experiment import TARGET_RECIPE


def run(source, out):
    source, out = Path(source).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out/"summary.json").exists():
        raise FileExistsError("Use a fresh output directory")
    reference = REPO/"runs/target_recipe_comparison_20261116/iwildcam_verified"
    assert read(reference/"verification.json")["passed"]
    frozen_hashes = read(reference/"source_hashes.json")
    inputs = {}
    def checked(path):
        digest = sha256(path)
        if frozen_hashes.get(str(path)) != digest:
            raise ValueError(f"Source missing or changed: {path}")
        inputs[str(path)] = digest
        return path
    prior = source/"runs/dinov3_context_comparison_20261107"
    ledger = source/"runs/review_quality_macro_20261105"
    old = source/"runs/improved_head_gate_sizes_20261107/dinov3_B"
    rows = read(checked(source/"runs/iwildcam_initial_human_tests_20260930/features/dinov2/manifest.json"))["rows"]
    parts = load(checked(ledger/"partition.npz"))
    raw = np.zeros((len(rows), 768), np.float32)
    present = np.zeros(len(rows), bool)
    for folder in (prior/"dinov3_features", source/"runs/dinov3_macro400_replay_20261107/dinov3_features"):
        ii = np.load(checked(folder/"indices.npy"), allow_pickle=False)
        raw[ii] = np.load(checked(folder/"features_subset.npy"), allow_pickle=False)
        present[ii] = True
    raw = unit(raw)
    geometry = load(checked(prior/"dinov3/geometry.npz"))
    origin, transform = geometry["within_origin"], np.linalg.cholesky(geometry["within_precision"])
    y, cams, seq = (np.asarray([str(r[k]) for r in rows]) for k in ("species", "camera_component", "seq_id"))
    helper_hash = sha256(REPO/"scripts/diagnose_burst_support.py")
    freeze(out/"protocol.json", dict(states=[0,400], baseline=TARGET_RECIPE,
           proposal_rules=dict(max_seconds=MAX_SECONDS, max_box_deficit=MAX_BOX_DEFICIT,
                               min_cosine=MIN_COSINE, min_iou=MIN_IOU),
           helper_sha256=helper_hash, rule_selection_uses_E=False, no_model_refit_or_threshold_retuning=True,
           history="same frozen causal float32 attention", geometry="original normalized xywh -> xyxy",
           assumed_application="accept proposed species for originally rejected rows only",
           limitation="fixed historical crop/support-ledger evaluation; no fresh blind test or MOT identity ground truth"))
    queries = {}
    for scope, name, key in (("C","validation","val"),("E","evaluation","evaluation")):
        ii = parts[key]
        assert present[ii].all()
        history = load(checked(ledger/f"numeric/history_{name}.npz"))
        np.testing.assert_array_equal(history["indices"], ii)
        assert np.isin(history["history"][history["history"] >= 0], ii).all()
        boxes = []
        for i in ii:
            x, yy, w, h = rows[i]["bbox_norm"]
            boxes.append([x, yy, x+w, yy+h])
        boxes = np.asarray(boxes, float)
        valid = np.isfinite(boxes).all(1) & (boxes[:,2] > boxes[:,0]) & (boxes[:,3] > boxes[:,1])
        assert valid.all(), "Do not invent missing or invalid geometry"
        queries[scope] = dict(indices=ii, raw=raw[ii], adapted=adapt(raw,ii,history["history"]),
              truth=y[ii], cameras=cams[ii], sequences=seq[ii],
              sites=np.asarray([str(rows[i]["location"]) for i in ii]),
              frames=np.asarray([str(rows[i]["jpeg_md5"]) for i in ii]),
              dates=[rows[i]["datetime"] for i in ii], boxes=boxes)
    records, transitions, intervals, parity = [], [], [], []
    for state in [0,400]:
        train = load(checked(old/f"N{state:04d}_evaluation.npz"))["train_indices"]
        assert present[train].all()
        assert not np.intersect1d(train, np.r_[parts["val"],parts["evaluation"]]).size
        print("REBUILD FIXED TARGET HEAD", state, flush=True)
        model = DinoV3RidgeWithinModel(inference_recipe=TARGET_RECIPE).fit(
            raw[train],y[train],cams[train],seq[train],origin=origin,transform=transform)
        # Reuse frozen C-fitted thresholds; do not refit or select on current E.
        model._calibration = read(reference/f"N{state:04d}/calibration_experiment_target.json")
        model._threshold = float(model._calibration["threshold"])
        model._box_threshold = float(model._calibration["box_threshold"])
        model.is_calibrated = True
        for scope in ("C","E"):
            q=queries[scope]
            baseline=model.predict(q["raw"],q["cameras"],q["sequences"],sites=q["sites"],
                        contents=q["frames"],adapted_features=q["adapted"])
            saved=load(reference/f"N{state:04d}/experiment_target_{scope}.npz")
            np.testing.assert_array_equal(saved["indices"],q["indices"])
            np.testing.assert_array_equal(saved["predictions"],baseline["predictions"])
            np.testing.assert_array_equal(saved["accepted"],baseline["accepted"])
            error=float(np.max(abs(saved["known_score"]-baseline["known_score"])))
            np.testing.assert_allclose(saved["known_score"],baseline["known_score"],atol=3e-6,rtol=0)
            parity.append(dict(state=state,scope=scope,decisions_equal=True,max_score_error=error))
            ranking=[list(model.classes[o]) for o in np.argsort(baseline["fused_scores"],axis=1)[:,::-1][:,:3]]
            proposals=propose_support(q["raw"],q["cameras"],q["dates"],q["frames"],q["boxes"],
                        baseline["accepted"],baseline["predictions"],baseline["box_known_score"],
                        model.box_threshold,ranking)
            pred,acc=baseline["predictions"].copy(),baseline["accepted"].copy()
            for i,p in proposals.items(): pred[i]=p["species"];acc[i]=True
            revised=dict(predictions=pred,accepted=acc)
            known=np.isin(q["truth"],model.classes)
            correct=sum(bool(known[i] and p["species"]==q["truth"][i]) for i,p in proposals.items())
            wrong=sum(bool(known[i] and p["species"]!=q["truth"][i]) for i,p in proposals.items())
            unknown=sum(bool(not known[i]) for i in proposals)
            changes=dict(state=state,scope=scope,proposals=len(proposals),additional_known_correct=correct,
                         additional_known_wrong=wrong,additional_unknown_false_accepts=unknown,
                         proposal_precision=correct/len(proposals) if proposals else None)
            transitions.append(changes)
            for scheme,result in (("target_baseline",baseline),("burst_support",revised)):
                records.append(dict(state=state,scope=scope,scheme=scheme,
                                    **extended_metrics(q["truth"],result,model.classes)))
            folder=out/f"N{state:04d}"
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/f"paired_{scope}.npz", indices=q["indices"],truth=q["truth"],
                  classes=model.classes,cameras=q["cameras"],frames=q["frames"],boxes=q["boxes"],
                  baseline_pred=baseline["predictions"],baseline_accepted=baseline["accepted"],
                  revised_pred=pred,revised_accepted=acc)
            csvrows=[]
            for i,p in proposals.items():
                csvrows.append(dict(index=int(q["indices"][i]),anchor_index=int(q["indices"][p["anchor"]]),
                     truth=str(q["truth"][i]),candidate=p["species"],known=bool(known[i]),correct=bool(pred[i]==q["truth"][i]),
                     **{k:v for k,v in p.items() if k not in {"anchor","species"}}))
            csvwrite(folder/f"proposals_{scope}.csv",csvrows)
            if scope=="E":
                intervals.extend(dict(state=state,**r) for r in paired_interval(
                    q["truth"],q["cameras"],model.classes,baseline,revised,seed=20261116))
            print("PROPOSALS",changes,flush=True)
    write(out/"summary.json",dict(metrics=records,transitions=transitions,baseline_parity=parity,
                                 geometry_coverage_C=1.,geometry_coverage_E=1.,source_hashes=inputs,
                                 helper_sha256=helper_hash))
    csvwrite(out/"metrics.csv",records)
    csvwrite(out/"paired_camera_intervals.csv",intervals)
    for state in [0,400]:
        for scope in ["C","E"]:
            d=load(out/f"N{state:04d}/paired_{scope}.npz")
            assert not (d["baseline_accepted"] & ~d["revised_accepted"]).any()
            np.testing.assert_array_equal(d["baseline_pred"][d["baseline_accepted"]],
                                          d["revised_pred"][d["baseline_accepted"]])
            for scheme,prefix in (("target_baseline","baseline"),("burst_support","revised")):
                computed=extended_metrics(d["truth"],dict(predictions=d[prefix+"_pred"],accepted=d[prefix+"_accepted"]),d["classes"])
                row=next(r for r in records if r["state"]==state and r["scope"]==scope and r["scheme"]==scheme)
                for k,v in computed.items():
                    if v is None: assert row[k] is None
                    else: np.testing.assert_allclose(row[k],v,atol=1e-12,rtol=0)
    assert sha256(REPO/"scripts/diagnose_burst_support.py")==helper_hash
    write(out/"verification.json",dict(passed=True,true_geometry_all_C_E=True,baseline_replay_decisions_equal=True,
          saved_metrics_recomputed=True,no_installed_software_changes=True,rules_unchanged=True,
          evaluator_sha256=sha256(Path(__file__))))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=Path("F:/files/python/Neri_plus"))
    parser.add_argument("--out",type=Path,default=REPO/"runs/burst_support_validation_20261116/iwildcam")
    args=parser.parse_args()
    with threadpool_limits(limits=4):run(args.source,args.out)
