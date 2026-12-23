"""Build a CPU component from clean TGEF and/or Part-Zoom PyTorch deployments."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys
import tempfile
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.distribution.publish_dinov3_litert_cloud import verify_release
from system.dinov3.component import dinov3_component_status
from system.dinov3.dual_evidence import TGEF_RECIPE
from system.dinov3.encoder import sha256
from system.dinov3.runtime import CANDIDATE_MEMORY_MODE, read_manifest, resolve_manifest_asset


def _checked(manifest, path, digest):
    source = resolve_manifest_asset(manifest, path)
    if sha256(source) != digest:
        raise ValueError(f"Source checksum mismatch: {path}")
    return source


def _export_head(manifest, payload, root, encoder_digest):
    name = payload["display_name"]
    partzoom = "partzoom" in payload
    pattern = r"Neri-PartZoom-[0-9]+" if partzoom else r"Neri-TGEF-[0-9]+"
    if not re.fullmatch(pattern, name) or (not partzoom and payload["inference_recipe"] != TGEF_RECIPE):
        raise ValueError("Expected a TGEF or Part-Zoom release")
    directory = root / name
    directory.mkdir()
    checkpoint = _checked(manifest, payload["checkpoint"], payload["checkpoint_sha256"])
    if partzoom:
        with zipfile.ZipFile(checkpoint) as archive:
            metadata = json.loads(archive.read("manifest.json")).get("metadata", {})
        if any(key.startswith("human_learning") for key in metadata):
            raise ValueError("Release requires a clean server checkpoint without personal feedback")
    target = directory / ("history.neri-model" if partzoom else "tgef.npz")
    shutil.copyfile(checkpoint, target)
    result = {k: payload[k] for k in (
        "schema_version", "backend", "architecture", "head_type", "inference_recipe",
        "display_name", "feature_dim", "preprocessing", "event_aggregation", "requires_detector",
        "supports_video_all", "supports_video_fast", "encoder_sha256", "checkpoint_sha256",
        "tgef_calibration",
    ) if k in payload}
    result.update(encoder_backend="litert", encoder_weights="encoder.tflite",
                  encoder_litert_sha256=encoder_digest, checkpoint=target.relative_to(root).as_posix(),
                  local_learning_mode=CANDIDATE_MEMORY_MODE)
    if partzoom:
        import torch

        result["partzoom"] = {}
        for key, entry in payload["partzoom"].items():
            source = _checked(manifest, entry["path"], entry["sha256"])
            target = directory / (key + ".npz")
            if key == "constants":
                shutil.copyfile(source, target)
            else:
                state = torch.load(source, map_location="cpu", weights_only=True)
                np.savez(target, **{k: v.detach().cpu().numpy() for k, v in state.items()})
            result["partzoom"][key] = dict(path=target.relative_to(root).as_posix(), sha256=sha256(target))
    out = root / (name + ".neri.json")
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8")
    return out.name


def package(manifests, destination):
    from scripts.training.export_dinov3_litert import build_dinov3_vitb16_tflite

    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(destination)
    sources = [(Path(path), read_manifest(path)) for path in manifests]
    if not sources:
        raise ValueError("At least one source manifest is required")
    first, base = sources[0]
    if any(p.get("encoder_backend", "pytorch") != "pytorch"
           or p["encoder_sha256"] != base["encoder_sha256"] for _, p in sources):
        raise ValueError("All models must use the same PyTorch encoder")
    weights = _checked(first, base["encoder_weights"], base["encoder_sha256"])
    code = resolve_manifest_asset(first, base["encoder_code"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "cpu"
        root.mkdir()
        shutil.copyfile(code / "LICENSE.md", root / "LICENSE.md")
        # Keep the encoder hash (and local memory) stable even when a release
        # adds or removes the last Part-Zoom head.
        graph = build_dinov3_vitb16_tflite(weights, code, root / "encoder.tflite", include_patches=True)
        digest = sha256(graph)
        names = [_export_head(m, p, root, digest) for m, p in sources]
        files = {p.relative_to(root).as_posix(): dict(size=p.stat().st_size, sha256=sha256(p))
                 for p in root.rglob("*") if p.is_file()}
        receipt = dict(name=base["display_name"], runtime="cpu", manifests=names, files=files)
        (root / "package_inventory.json").write_text(json.dumps(receipt, indent=2), "utf8")
        verify_release(root)
        status = dinov3_component_status(root=root)
        if not status["healthy"]:
            raise ValueError(status["message"])
        root.rename(destination)
    return names


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("manifests", nargs="+", type=Path, help="First manifest is the default model")
    args = parser.parse_args()
    print(package(args.manifests, args.output))
