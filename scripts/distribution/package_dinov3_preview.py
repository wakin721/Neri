"""Package an existing calibrated deployment, preserving all inference assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
import sys
import zipfile

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from system.dinov3.runtime import CANDIDATE_MEMORY_MODE, read_manifest, resolve_manifest_asset
from system.dinov3.experiment import EXPERIMENT_RECIPE, PREVIEW_DISPLAY_NAME


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def package(manifest, output, *, local_candidates=False):
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    payload = read_manifest(manifest)
    if payload.get("inference_recipe") != EXPERIMENT_RECIPE:
        raise ValueError("Preview release requires the validated full experiment recipe")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    local_candidates = local_candidates or payload.get("local_learning_mode") == CANDIDATE_MEMORY_MODE
    release_name = payload.get("display_name") if local_candidates else PREVIEW_DISPLAY_NAME
    pattern = r"Neri-PartZoom-[0-9]+" if "partzoom" in payload else r"Neri[0-9]+\.[0-9]+preview"
    if not isinstance(release_name, str) or not re.fullmatch(pattern, release_name):
        raise ValueError("Invalid preview release name")
    renamed = dict(payload, display_name=release_name)
    if local_candidates:
        renamed = {key: value for key, value in renamed.items()
                   if key not in {"calibration","calibration_sha256","shared_learning"} and not key.startswith("learning_")}
        renamed["local_learning_mode"] = CANDIDATE_MEMORY_MODE
    sources = {}
    for key, name, digest_field in (
        ("checkpoint", "model.neri-model", "checkpoint_sha256"),
        ("encoder_weights", "encoder.pth", "encoder_sha256"),
        ("calibration", "calibration.npz", "calibration_sha256"),
    ):
        if local_candidates and key == "calibration":
            continue
        source = resolve_manifest_asset(manifest, payload[key])
        if sha(source) != payload[digest_field]:
            raise ValueError(f"Invalid source digest: {key}")
        renamed[key] = f"assets/{name}"
        sources[renamed[key]] = source
    if "partzoom" in payload:
        renamed["partzoom"] = {}
        for key, entry in payload["partzoom"].items():
            source = resolve_manifest_asset(manifest, entry["path"])
            if sha(source) != entry["sha256"]:
                raise ValueError(f"Invalid Part-Zoom source digest: {key}")
            name = f"assets/{key}{source.suffix}"
            renamed["partzoom"][key] = dict(path=name,sha256=entry["sha256"])
            sources[name] = source
    source_code = resolve_manifest_asset(manifest, payload["encoder_code"])
    renamed["encoder_code"] = "assets/encoder-code"
    for source in sorted(source_code.rglob("*")):
        if not source.is_file() or "__pycache__" in source.parts or source.suffix in {".pyc", ".pyo"}:
            continue
        source.resolve().relative_to(source_code.resolve())
        sources[f"assets/encoder-code/{source.relative_to(source_code).as_posix()}"] = source
    required = ("assets/encoder-code/LICENSE.md", "assets/encoder-code/dinov3/hub/backbones.py")
    if any(path not in sources for path in required):
        raise ValueError("Official encoder code and license must be included")
    # Read the serialized classifier metadata without re-saving its parameters.
    checkpoint = resolve_manifest_asset(manifest, payload["checkpoint"])
    with zipfile.ZipFile(checkpoint) as archive:
        head = json.loads(archive.read("manifest.json"))
    assert head["inference_recipe"] == EXPERIMENT_RECIPE and head["is_calibrated"] is True
    if local_candidates and any(head.get("metadata", {}).get(key) for key in
                                ("human_learning_samples","human_learning_operations","human_learning_base")):
        raise ValueError("Release requires a clean server checkpoint without personal feedback")
    prefix = release_name + "/"
    manifest_name = release_name + ".neri.json"
    manifest_bytes = (json.dumps(renamed, ensure_ascii=False, indent=2)+"\n").encode("utf-8")
    inventory = {name: dict(size=path.stat().st_size, sha256=sha(path)) for name, path in sources.items()}
    inventory[manifest_name] = dict(size=len(manifest_bytes), sha256=hashlib.sha256(manifest_bytes).hexdigest())
    receipt = dict(name=release_name, inference_recipe=EXPERIMENT_RECIPE,
                   known_species=len(head["classes"]), files=inventory,
                   checkpoint_sha256=payload["checkpoint_sha256"],
                   encoder_sha256=payload["encoder_sha256"])
    if local_candidates:
        receipt["local_learning_mode"] = CANDIDATE_MEMORY_MODE
    else:
        receipt["calibration_sha256"] = payload["calibration_sha256"]
    temporary = output.with_suffix(output.suffix+".partial")
    if temporary.exists():
        raise FileExistsError(temporary)
    try:
        with zipfile.ZipFile(temporary, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            archive.writestr(prefix+manifest_name, manifest_bytes)
            for name, source in sources.items():
                archive.write(source, prefix+name)
            archive.writestr(prefix+"package_inventory.json", json.dumps(receipt, ensure_ascii=False, indent=2))
        with zipfile.ZipFile(temporary) as archive:
            for name, expected in inventory.items():
                with archive.open(prefix+name) as stream:
                    actual = hashlib.file_digest(stream, "sha256").hexdigest()
                if actual != expected["sha256"] or archive.getinfo(prefix+name).file_size != expected["size"]:
                    raise ValueError(f"Package verification failed: {name}")
        temporary.replace(output)
    finally:
        temporary.unlink(missing_ok=True)
    digest = sha(output)
    output.with_suffix(output.suffix+".sha256").write_text(f"{digest}  {output.name}\n", "ascii")
    report = {**receipt, "archive": str(output), "archive_size": output.stat().st_size,
              "archive_sha256": digest, "passed": True}
    output.with_suffix(".package-report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "files"}, ensure_ascii=False, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--local-candidates", action="store_true", help="Ship only server inference assets and retain feedback on each client")
    args = parser.parse_args()
    package(args.manifest, args.output, local_candidates=args.local_candidates)
