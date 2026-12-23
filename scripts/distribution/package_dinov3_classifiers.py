"""Build a PyTorch companion to a verified LiteRT classifier release."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def package(source, cpu, preview, output):
    source = source.resolve()
    preview = preview.resolve()
    receipt = json.loads((cpu / "package_inventory.json").read_bytes())
    published = json.loads((preview / "package_inventory.json").read_bytes())["files"]
    output.mkdir(parents=True)

    def copy(root, relative, name, expected):
        src = (root / relative).resolve(strict=True)
        src.relative_to(root)
        dest = (output / name).resolve()
        dest.relative_to(output.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            raise FileExistsError(dest)
        shutil.copyfile(src, dest)
        if digest(dest) != expected:
            raise ValueError(f"Unexpected asset digest for {name}")

    # Use exactly the code files listed by the released encoder, never local caches.
    for name, entry in published.items():
        if name.startswith("assets/encoder-code/"):
            copy(preview, name, name, entry["sha256"])
    if not (output / "assets/encoder-code/LICENSE.md").is_file():
        raise ValueError("Missing DINOv3 license")
    weights = "assets/encoder.pth"
    copy(preview, weights, weights, published[weights]["sha256"])
    for name in receipt["manifests"]:
        if Path(name).name != name or not name.endswith(".neri.json"):
            raise ValueError("Invalid model name")
        item = json.loads((source / name).read_bytes())
        reference = json.loads((cpu / name).read_bytes())
        for key in ("display_name", "encoder_sha256", "checkpoint_sha256", "inference_recipe"):
            if item[key] != reference[key]:
                raise ValueError(f"CPU/GPU mismatch in {name}: {key}")
        if (item["encoder_sha256"] != published[weights]["sha256"]
                or item.get("encoder_backend", "pytorch") != "pytorch"
                or item["inference_recipe"] not in {"tgef", "experiment_full"}
                or any(k in item for k in ("calibration", "learning_family_id"))):
            raise ValueError(f"Unexpected model contract in {name}")
        target = Path(name).name.removesuffix(".neri.json")
        original = item["checkpoint"]
        item.update(encoder_weights=weights, encoder_code="assets/encoder-code",
                    local_learning_mode="candidate_memory_v1",
                    checkpoint=reference["checkpoint"])
        copy(source, original, item["checkpoint"], item["checkpoint_sha256"])
        for key, entry in item.get("partzoom", {}).items():
            if key not in {"constants", "localizer", "network1", "network2"}:
                raise ValueError("Unknown Part-Zoom asset")
            path = target + "/" + key + Path(entry["path"]).suffix
            copy(source, entry["path"], path, entry["sha256"])
            entry["path"] = path
        (output / name).write_text(json.dumps(item, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf8", newline="\n")
    files = {f.relative_to(output).as_posix(): dict(size=f.stat().st_size, sha256=digest(f))
             for f in sorted(output.rglob("*")) if f.is_file()}
    inventory = dict(name=receipt["name"], runtime="gpu", manifests=receipt["manifests"], files=files)
    path = output / "package_inventory.json"
    path.write_text(json.dumps(inventory, indent=2) + "\n", encoding="utf8", newline="\n")
    print(len(files), "files", sum(row["size"] for row in files.values()), "bytes", digest(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "cpu", "preview", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    package(**vars(parser.parse_args()))
