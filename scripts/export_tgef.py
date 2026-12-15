"""Package the local fixed01 TGEF head alongside an existing C1 encoder."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from system.dinov3.dual_evidence import RECIPE, TGEF_RECIPE
from system.dinov3.encoder import sha256
from system.dinov3.runtime import read_manifest, resolve_manifest_asset
from system.dinov3.tgef import TGEFModel


def density_mask(bank, labels):
    """Keep the densest 90% in each class, including ties and all small classes."""
    keep = np.ones(len(bank), dtype=bool)
    for label in np.unique(labels):
        ix = np.flatnonzero(labels == label)
        if len(ix) < 10:
            continue
        x = bank[ix]
        distance = np.sqrt(np.maximum(2.0 - 2.0 * (x @ x.T), 0.0))
        np.fill_diagonal(distance, 0.0)
        radius = np.partition(distance, 9, axis=1)[:, 9]
        keep[ix] = radius <= np.sort(radius)[int(np.ceil(0.9 * len(ix))) - 1]
    return keep


def verified(root, lock, relative):
    path = root / relative
    digest = json.loads((root / lock).read_bytes())["files"][relative]
    if sha256(path) != digest:
        raise ValueError(f"Frozen input differs from lock: {path}")
    return path


def export(root, encoder_manifest, output):
    payload = read_manifest(encoder_manifest)
    encoder = resolve_manifest_asset(encoder_manifest, payload["encoder_weights"])
    if (payload["inference_recipe"] != RECIPE or payload.get("encoder_precision") != "cuda_bfloat16"
            or payload["encoder_sha256"] != "73cec8be7427c8655ceced13ce62f6e20a1fa90d1b4d4a550df17a1144081a7c"
            or sha256(encoder) != payload["encoder_sha256"]):
        raise ValueError("Expected the frozen local C1 DINOv3 encoder")
    base = "runs/triage_v121/archive02"
    run = "runs/triage_tgef/fixed01"
    verified(root, f"{run}/cal.lock.json", f"{run}/design.lock.json")
    verified(root, f"{run}/design.lock.json", f"{base}/tune.lock.json")
    bank = verified(root, f"{base}/tune.lock.json", f"{base}/models/split1/bank_model.npz")
    cal = verified(root, f"{run}/cal.lock.json", f"{run}/split1/cal/00.json")
    data = json.loads(cal.read_bytes())
    scales = data["scales"]
    tau = data["methods"]["TGEF"]["routes"]["single"]
    if tau is None:
        raise ValueError("TGEF did not pass Guard")
    with np.load(bank, allow_pickle=False) as model:
        x, y = model["bank_features"], model["bank_labels"]
        if len(model["classes"]) != 48:
            raise ValueError("Expected the 48-class local reference bank")
        arrays = dict(classes=model["classes"], bank_x=x, bank_y=y, coef=model["coefficients"],
                      intercept=model["intercepts"], bank_sharp_median=model["median_sharp"].item(),
                      encoder_sha256=payload["encoder_sha256"], trust_keep=density_mask(x, y),
                      tgef_scales=[scales["trust"], scales["geometry"][1], scales["logit"]],
                      threshold=float.fromhex(tau))
    head = TGEFModel(arrays)
    name = "Neri-TGEF-48"
    checkpoint = output / "neri-tgef-assets/tgef-fixed01-split1.npz"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with checkpoint.open("xb") as stream:
        np.savez(stream, **arrays)
    payload.update(head_type=TGEF_RECIPE, inference_recipe=TGEF_RECIPE, display_name=name,
                   checkpoint=checkpoint.relative_to(output).as_posix(), checkpoint_sha256=sha256(checkpoint),
                   tgef_calibration=dict(run="fixed01", split="split1", route="single",
                                         bank_sha256=sha256(bank), calibration_sha256=sha256(cal)))
    with (output / f"{name}.neri.json").open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    print(name, len(x), int(arrays["trust_keep"].sum()), head.threshold, payload["checkpoint_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--research", type=Path, required=True)
    parser.add_argument("--encoder-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.research, args.encoder_manifest, args.output)
