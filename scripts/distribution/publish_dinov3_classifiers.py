"""Validate and activate parallel CPU/GPU classifier packages without replacing the v1 preview."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request
import zipfile


ROOT = Path(__file__).resolve().parent
DROPIN = Path("/etc/systemd/system/neri-models.service.d/60-classifiers.conf")
RUNTIMES = ("cpu", "gpu")
INVENTORY = "package_inventory.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_models(root):
    result = {}
    for runtime in RUNTIMES:
        folder = root / runtime
        inventory = folder / INVENTORY
        data = json.loads(inventory.read_bytes())
        files = data["files"]
        names = data["manifests"]
        paths = list(folder.rglob("*"))
        if folder.is_symlink() or any(p.is_symlink() for p in paths):
            raise ValueError("Symlinks are not release assets")
        actual = {p.relative_to(folder).as_posix() for p in paths if p.is_file()}
        if (set(files) | {INVENTORY} != actual or INVENTORY in files
                or len({p.casefold() for p in actual}) != len(actual)
                or any(":" in p or "\\" in p for p in actual)):
            raise ValueError(f"Unexpected files in {runtime}")
        if (data["runtime"] != runtime or not names or len(set(names)) != len(names)
                or set(names) != {p for p in files if p.endswith(".neri.json")}
                or names[0] != data["name"] + ".neri.json"):
            raise ValueError("Invalid model selection")
        for name, row in files.items():
            path = folder / name
            if row["size"] != path.stat().st_size or row["sha256"] != digest(path):
                raise ValueError(f"Asset mismatch: {runtime}/{name}")
        for name in names:
            model = json.loads((folder / name).read_bytes())
            if model.get("encoder_backend", "pytorch") != {"gpu": "pytorch", "cpu": "litert"}[runtime]:
                raise ValueError("Wrong runtime")
            assets = [(model["checkpoint"], model["checkpoint_sha256"]),
                      (model["encoder_weights"], model.get("encoder_litert_sha256") if runtime == "cpu"
                       else model["encoder_sha256"])]
            assets.extend((x["path"], x["sha256"]) for x in model.get("partzoom", {}).values())
            if any(files[key]["sha256"] != value for key, value in assets):
                raise ValueError(f"Manifest mismatch: {name}")
        result[runtime] = dict(files, **{INVENTORY: dict(size=inventory.stat().st_size,
                                                       sha256=digest(inventory))})
    return result


def check_service(bundle, destination=None):
    with zipfile.ZipFile(bundle) as archive:
        files = json.loads(archive.read("service_inventory.json"))["files"]
        if "server/model_distribution/asgi.py" not in files:
            raise ValueError("Incomplete service bundle")
        for name, item in files.items():
            if (not name.endswith(".py") or any(not p.isidentifier()
                    for p in name.removesuffix(".py").split("/"))):
                raise ValueError("Unexpected source file")
            data = archive.read(name)
            if len(data) != item["size"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ValueError(f"Service checksum mismatch: {name}")
            compile(data, name, "exec")
            if destination is not None:
                target = destination / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)


def fingerprint(root, bundle):
    return hashlib.sha256("".join(digest(path) for path in
        [root / runtime / INVENTORY for runtime in RUNTIMES] + [bundle]).encode()).hexdigest()


def http(path, payload=None):
    request = urllib.request.Request(
        "http://127.0.0.1:8002/v1/dinov3/" + path,
        data=json.dumps(payload).encode() if payload else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        return json.load(response)


def check_live(models, previous):
    ids = {}
    for runtime in RUNTIMES:
        if http("manifest?runtime=" + runtime)["manifest_id"] != previous[runtime]:
            raise RuntimeError("Legacy manifest changed")
        result = http("current/manifest?runtime=" + runtime)
        expected = {f"DINOv3/current/{runtime}/{key}": row for key, row in models[runtime].items()}
        actual = {item["path"]: dict(size=item["size"], sha256=item["sha256"])
                  for item in result["files"]}
        if expected != actual:
            raise RuntimeError("Published manifest differs from the verified release")
        ids[runtime] = result["manifest_id"]
        key = f"DINOv3/current/{runtime}/{INVENTORY}"
        cap = http("direct", dict(manifest_id=ids[runtime], path=key, sha256=expected[key]["sha256"]))
        url = "http://127.0.0.1:8002/v1/proxy/" + cap["proxy_token"]
        with urllib.request.urlopen(url, timeout=30) as response:
            if hashlib.sha256(response.read()).hexdigest() != expected[key]["sha256"]:
                raise RuntimeError("Inventory download mismatch")
    return ids


def restart():
    for args in [("daemon-reload",), ("restart", "neri-models")]:
        subprocess.run(["systemctl", *args], check=True, timeout=120)
    for attempt in range(30):
        try:
            with urllib.request.urlopen("http://127.0.0.1:8002/health", timeout=3) as response:
                if json.load(response)["status"] == "ok":
                    return
        except OSError:
            time.sleep(1)
    raise RuntimeError("Model service did not come back")


def rollback(backup):
    if backup.parent != Path("/var/backups") or not backup.name.startswith("neri-classifiers-"):
        raise ValueError("Invalid backup directory")
    if (backup / DROPIN.name).is_file():
        shutil.copyfile(backup / DROPIN.name, DROPIN)
    elif (backup / "absent").is_file():
        DROPIN.unlink(missing_ok=True)
    else:
        raise ValueError("Missing backup")
    restart()


def apply(root, expected):
    import grp
    if os.geteuid() != 0:
        raise PermissionError("Administrator activation is required")
    previous = {r: http("manifest?runtime=" + r)["manifest_id"] for r in RUNTIMES}
    stamp = "neri-classifiers-" + time.strftime("%Y%m%d-%H%M%S")
    backup = Path("/var/backups") / stamp
    code = Path("/opt/neri-models/releases") / stamp
    release = Path("/var/lib/neri-models/releases") / stamp
    for folder in (backup, code, release):
        folder.mkdir(mode=0o700)
    if DROPIN.exists():
        shutil.copy2(DROPIN, backup / DROPIN.name)
    else:
        (backup / "absent").touch()
    bundle = backup / "service-bundle.zip"
    shutil.copyfile(root / bundle.name, bundle)
    for runtime in RUNTIMES:
        shutil.copytree(root / runtime, release / runtime, symlinks=True,
                        copy_function=shutil.copyfile)
    if fingerprint(release, bundle) != expected:
        raise ValueError("Unexpected release fingerprint")
    models = check_models(release)
    check_service(bundle, code)
    gid = grp.getgrnam("neri-models").gr_gid
    for base in (code, release):
        for path in (*base.rglob("*"), base):
            os.chown(path, 0, gid)
            path.chmod(0o750 if path.is_dir() else 0o640)
    try:
        DROPIN.write_text(f"[Service]\nWorkingDirectory={code}\n"
                          f"Environment=NERI_DINOV3_CURRENT_ROOT={release}\n", encoding="utf8")
        restart()
        ids = check_live(models, previous)
    except BaseException:
        rollback(backup)
        raise
    report = dict(active=ids, preview=previous, backup=str(backup), release=str(release))
    (backup / "deployment.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", metavar="EXPECTED_SHA256")
    mode.add_argument("--rollback", type=Path)
    args = parser.parse_args()
    if args.rollback:
        rollback(args.rollback)
    elif args.apply:
        print(json.dumps(apply(args.root, args.apply)))
    else:
        models = check_models(args.root)
        bundle = args.root / "service-bundle.zip"
        check_service(bundle)
        print(json.dumps(dict(files={r: len(m) for r, m in models.items()},
                              fingerprint=fingerprint(args.root, bundle))))
