"""Publish the two verified MDV6 weights to OpenList, keeping credentials local.

Run --check without privilege; --apply needs root to read /etc/neri-models.env.
Uses OpenList's documented PUT /api/fs/put streaming upload API.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import shlex
import sys
import urllib.parse
import urllib.request

MODELS = {
    "MDV6-yolov10-c.pt": (5752051, "21ee78a2d4887128e2a4920937d3295b493f44d788d13e1a635378c16dd74ef7"),
    "MDV6-yolov10-e-1280.pt": (127821713, "4a3a3d380ce7e151b2a8b991ab5d86f329ccd7b0b33e5d3ba0593a1166d55109"),
}
DESTINATION = "/Neri_Data/Model/detect"
SOURCE = Path("/home/codex/uploads/models_20261114")
SERVICE = "http://127.0.0.1:8002"


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_sources(source):
    for name, (size, sha) in MODELS.items():
        path = source / name
        if path.is_symlink() or not path.is_file():
            raise RuntimeError("Missing file or symlink: " + name)
        if path.stat().st_size != size or file_digest(path) != sha:
            raise RuntimeError("Source checksum mismatch: " + name)


def request_json(url, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=900) as response:
        return json.load(response)


def current_manifest():
    return request_json(SERVICE + "/v1/manifest")


def read_server_config():
    values = {}
    for line in Path("/etc/neri-models.env").read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        key, separator, value = line.partition("=")
        if separator:
            parts = shlex.split(value, comments=True)
            if len(parts) > 1:
                raise RuntimeError("Unsupported environment file syntax")
            values[key.strip()] = parts[0] if parts else ""
    url = values.get("NERI_OPENLIST_URL", "http://127.0.0.1:5244").rstrip("/")
    parsed = urllib.parse.urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost"}
            or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment):
        raise RuntimeError("Expected loopback OpenList URL")
    token = values.get("NERI_OPENLIST_TOKEN")
    if not token:
        raise RuntimeError("Missing server-held OpenList credential")
    return parsed, token


def openlist_call(address, token, endpoint, payload):
    connection = http.client.HTTPConnection(address.hostname, address.port or 80, timeout=900)
    try:
        connection.request("POST", "/api/fs/" + endpoint, json.dumps(payload).encode(),
                           {"Authorization": token, "Content-Type": "application/json"})
        response = connection.getresponse()
        value = json.loads(response.read(1024 * 1024))
        if response.status != 200 or value.get("code") != 200:
            raise RuntimeError("OpenList operation failed: " + endpoint)
        return value.get("data")
    finally:
        connection.close()


def upload(address, token, path):
    connection = http.client.HTTPConnection(address.hostname, address.port or 80, timeout=900)
    try:
        with path.open("rb") as stream:
            connection.request("PUT", "/api/fs/put", stream, {
                "Authorization": token,
                "Content-Type": "application/octet-stream",
                "Content-Length": str(MODELS[path.name][0]),
                "File-Path": urllib.parse.quote(DESTINATION + "/" + path.name, safe=""),
                "As-Task": "false",
                "Overwrite": "false",
            })
            response = connection.getresponse()
            value = json.loads(response.read(1024 * 1024))
        if response.status != 200 or value.get("code") != 200:
            raise RuntimeError("OpenList upload failed: " + path.name)
    finally:
        connection.close()


def verify_downloads(snapshot):
    entries = {entry["path"]: entry for entry in snapshot["files"]}
    verified = []
    for name, (size, sha) in MODELS.items():
        logical = "detect/" + name
        entry = entries.get(logical)
        if not entry or (entry["size"], entry["sha256"]) != (size, sha):
            raise RuntimeError("Published manifest mismatch: " + name)
        capability = request_json(SERVICE + "/v1/direct", {
            "manifest_id": snapshot["manifest_id"], "path": logical, "sha256": sha,
        })
        # The service performs upstream authorization; no drive credential leaves it.
        token = capability["proxy_token"]
        digest, received = hashlib.sha256(), 0
        with urllib.request.urlopen(SERVICE + "/v1/proxy/" + urllib.parse.quote(token, safe=""),
                                    timeout=900) as response:
            while block := response.read(1024 * 1024):
                received += len(block)
                if received > size:
                    raise RuntimeError("Oversized published download: " + name)
                digest.update(block)
        if received != size or digest.hexdigest() != sha:
            raise RuntimeError("Published download checksum mismatch: " + name)
        verified.append({"path": logical, "size": size, "sha256": sha})
    return verified


def apply(source):
    before = current_manifest()
    existing = {row["path"]: row for row in before["files"]}
    address, token = read_server_config()
    listing = openlist_call(address, token, "list", {
        "path": DESTINATION, "password": "", "page": 1, "per_page": 0, "refresh": True,
    })
    content = listing.get("content") or []
    if len(content) != listing.get("total"):
        raise RuntimeError("Incomplete destination listing")
    names = {row["name"].casefold() for row in content}
    pending = []
    for name, (size, sha) in MODELS.items():
        row = existing.get("detect/" + name)
        if row and (row["size"], row["sha256"]) == (size, sha):
            continue
        if name.casefold() in names:
            raise RuntimeError("Refusing to overwrite an existing model: " + name)
        pending.append(name)
    for name in pending:
        upload(address, token, source / name)
        print(json.dumps({"uploaded": name}), flush=True)
    after = current_manifest()
    after_entries = {row["path"]: row for row in after["files"]}
    if any(after_entries.get(name) != entry for name, entry in existing.items()):
        raise RuntimeError("An existing manifest entry changed; investigate concurrent updates")
    verified = verify_downloads(after)
    return {"published": True, "destination": DESTINATION,
            "manifest_id": after["manifest_id"], "verified_downloads": verified}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    mode.add_argument("--verify", action="store_true")
    parser.add_argument("--source-dir", type=Path, default=SOURCE)
    args = parser.parse_args()
    if args.verify:
        result = {"verified_downloads": verify_downloads(current_manifest())}
    else:
        check_sources(args.source_dir)
        if args.apply:
            if not hasattr(os, "geteuid") or os.geteuid() != 0:
                parser.error("Administrator required; credentials are read only on the server")
            result = apply(args.source_dir)
        else:
            result = {"sources_verified": list(MODELS), "destination": DESTINATION}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Avoid printing error bodies/URLs that may contain private capabilities.
        message = str(exc) if type(exc) is RuntimeError else type(exc).__name__
        print(json.dumps({"success": False, "error": message}), file=sys.stderr)
        sys.exit(1)
