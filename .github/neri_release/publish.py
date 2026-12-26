"""Publish the exact Windows artifact accepted by Neri CI. Run from trusted main only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass

REPO = "wakin721/Neri"
BUILD = "build-windows-x64.yml"
PERF = "validation-performance.yml"
CHECKS = {
    BUILD: {"build-windows-x64": {
        "Run Python backend tests", "Run Flutter tests", "Build Flutter Windows release",
        "Verify both upgrade paths with the built Windows UI",
        "Upload Windows x64 application",
        "Verify downloaded Python dependencies and GPU-free TensorRT bootstrap",
        "Verify packaged detection, export, validation and restart",
    }},
    PERF: {
        "flutter-validation": {"Verify incremental cache wiring", "Run focused validation tests"},
        "dinov3-processing": {"Verify DINOv3 context and sequence processing"},
    },
}
VERSION = r"(\d+\.\d+\.\d+)(?:-(alpha|beta|rc)([1-9]\d*)|-release)?"
PHASE = {"alpha": 0, "beta": 1, "rc": 2, None: 3}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def gh(*args, data=None, stream=subprocess.PIPE):
    return subprocess.run(["gh", *args], input=data, stdout=stream, check=True,
                          timeout=900).stdout


def api(path, method="GET", body=None):
    args = ["api", "--method", method, f"repos/{REPO}/{path}"]
    if body is not None:
        args.extend(["--input", "-"])
    return json.loads(gh(*args, data=json.dumps(body).encode() if body is not None else None))


def source(sha, path):
    # Never run or check out code from the triggering commit.
    return gh("api", f"repos/{REPO}/contents/{path}?ref={sha}",
              "-H", "Accept: application/vnd.github.raw+json").decode("utf-8-sig")


def version_key(version):
    match = re.fullmatch(VERSION, version)
    require(match, "Unsupported release version")
    base, phase, number = match.groups()
    return (*map(int, base.split(".")), PHASE[phase], int(number or 0))


def metadata(pubspec, backend, changelog):
    match = re.search(r"^version:\s*([^+\s]+)\+\d+\s*$", pubspec, re.M)
    require(match, "Missing Flutter version")
    version = match[1]
    version_key(version)
    require(f'BASE_VERSION = "{version}"' in backend.splitlines(), "Python version mismatch")
    return version, release_notes(changelog, version)


def release_notes(changelog, version):
    changelog = changelog.replace("\r\n", "\n")
    sections = re.split(r"(?m)^## +", changelog)
    require(len(sections) > 1, "No changelog section")
    heading, _, notes = sections[1].partition("\n")
    require(re.fullmatch(r"(?:✨ )?Neri " + re.escape(version) +
                         r" 更新日志 \(\d{4}\.\d{2}\.\d{2}\)", heading.strip()),
            "Top changelog entry does not match the build")
    notes = notes.strip().removesuffix("---").strip()
    require(0 < len(notes) <= 50000, "Missing or oversized notes")
    return notes


def package_name(version):
    base, _, label = version.partition("-")
    return f"Neri_v{base}_{label or 'release'}_x64_lite"


def verify_run(run, workflow, sha, jobs):
    require(run["head_sha"] == sha and run["head_branch"] == "nightly"
            and run["head_repository"]["full_name"] == REPO
            and run["repository"]["full_name"] == REPO and run["event"] == "push"
            and run["path"] == f".github/workflows/{workflow}"
            and run["status"] == "completed" and run["conclusion"] == "success",
            f"Untrusted or unsuccessful {workflow} run")
    for name, expected in CHECKS[workflow].items():
        matches = [j for j in jobs if j["name"] == name]
        require(len(matches) == 1 and matches[0]["conclusion"] == "success",
                f"Missing successful job: {name}")
        passed = {step["name"] for step in matches[0]["steps"] if step["conclusion"] == "success"}
        require(expected <= passed, f"Required checks missing in {name}: {sorted(expected - passed)}")


def artifact_for(build, artifacts, version):
    matches = [a for a in artifacts if a["name"] == package_name(version)]
    require(len(matches) == 1, "Expected one matching Windows artifact")
    item = matches[0]
    run = item["workflow_run"]
    require(not item["expired"] and 0 < item["size_in_bytes"] < 2**31
            and re.fullmatch("sha256:[0-9a-f]{64}", item["digest"] or "")
            and run["id"] == build["id"] and run["head_sha"] == build["head_sha"]
            and run["repository_id"] == run["head_repository_id"] == build["repository"]["id"],
            "Expired, invalid or unrelated artifact")
    return item


@dataclass(frozen=True)
class Candidate:
    version: str
    notes: str
    build: dict
    perf: dict
    artifact: dict

    @property
    def sha(self):
        return self.build["head_sha"]

    @property
    def tag(self):
        return f"v{self.version}({self.sha[:6]})"

    @property
    def preview(self):
        return version_key(self.version)[3] < PHASE[None]

    @property
    def filename(self):
        return package_name(self.version) + ".zip"

    def description(self):
        links = " · ".join(f"[{label} #{r['run_number']}](https://github.com/{REPO}/actions/runs/{r['id']})"
                           for label, r in [("Windows 构建", self.build), ("性能验证", self.perf)])
        return (f"{self.notes}\n\n---\n\n{links}\n\n"
                f"**{self.filename}**\n\nSHA-256 `{self.artifact['digest'][7:]}`\n")


def eligible(trigger_id, stable_confirmation):
    trigger = api(f"actions/runs/{trigger_id}")
    sha = trigger["head_sha"]
    require(re.fullmatch("[0-9a-f]{40}", sha) and trigger["path"] in
            {f".github/workflows/{w}" for w in CHECKS}, "Unexpected triggering workflow")
    if api("git/ref/heads/nightly")["object"]["sha"] != sha:
        print("Skipping a superseded nightly build.")
        return None
    runs = {}
    for workflow in CHECKS:
        matches = api(f"actions/workflows/{workflow}/runs?branch=nightly&event=push&head_sha={sha}")["workflow_runs"]
        if not matches or matches[0]["status"] != "completed":
            print(f"Waiting for {workflow} at {sha}.")
            return None
        run = matches[0]
        jobs = api(f"actions/runs/{run['id']}/jobs?filter=latest&per_page=100")["jobs"]
        verify_run(run, workflow, sha, jobs)
        runs[workflow] = run
    require(trigger_id in {r["id"] for r in runs.values()}, "Outdated workflow run")
    version, notes = metadata(*(source(sha, path) for path in
                                ["frontend/pubspec.yaml", "system/version.py", "res/demo/README_Update.md"]))
    build = runs[BUILD]
    artifacts = api(f"actions/runs/{build['id']}/artifacts?per_page=100")["artifacts"]
    candidate = Candidate(version, notes, build, runs[PERF], artifact_for(build, artifacts, version))
    if not candidate.preview and not stable_confirmation:
        print("Stable version requires a manual dispatch with the exact version and approval.")
        return None
    if stable_confirmation:
        require(not candidate.preview and stable_confirmation == version, "Invalid stable confirmation")
    return candidate


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_zip(candidate, path):
    artifact = candidate.artifact
    require(path.stat().st_size == artifact["size_in_bytes"]
            and f"sha256:{sha256(path)}" == artifact["digest"], "Artifact checksum mismatch")
    with zipfile.ZipFile(path) as z:
        names = set()
        for entry in z.infolist():
            name = entry.filename
            require(name.startswith("Neri/") and "\\" not in name and ":" not in name
                    and not {".", "..", ""}.intersection(name.rstrip("/").split("/"))
                    and name.casefold() not in names and not stat.S_ISLNK(entry.external_attr >> 16),
                    "Unsafe or ambiguous ZIP entry")
            names.add(name.casefold())
        for file in ("Neri.exe", "data/app.so", "toolkit/python.exe", "flutter_windows.dll"):
            require(z.getinfo("Neri/" + file).file_size > 0, f"Missing {file}")
        version = z.read("Neri/system/version.py").decode("utf-8-sig").splitlines()
        require({f'BASE_VERSION = "{candidate.version}"',
                 f'DEFAULT_BUILD_CODE = "{candidate.sha[:6]}"',
                 f'DEFAULT_BUILD_NUMBER = {candidate.build["run_number"]}'} <= set(version),
                "Packaged version does not match the CI run")
        notes = z.read("Neri/res/demo/README_Update.md").decode("utf-8-sig")
        require(release_notes(notes, candidate.version) == candidate.notes, "Incorrect bundled changelog")
        require(z.testzip() is None, "Damaged ZIP")


def releases():
    pages = json.loads(gh("api", "--paginate", "--slurp", f"repos/{REPO}/releases?per_page=100"))
    return [release for page in pages for release in page]


def existing(candidate, records):
    # The updater ignores the commit suffix. Do not reissue a version or downgrade.
    target = version_key(candidate.version)
    draft = None
    for release in records:
        tag = release["tag_name"]
        match = re.fullmatch(r"v?(" + VERSION + r")(?:\([0-9a-fA-F]{6,40}\))?", tag)
        if not match:
            continue
        key = version_key(match[1])
        if release["draft"]:
            if key == target:
                require(draft is None and tag == candidate.tag
                        and release["target_commitish"] == candidate.sha
                        and release["body"].strip() == candidate.description().strip(),
                        "Conflicting draft; check it manually")
                draft = release
        elif key == target or (key > target and (candidate.preview or not release["prerelease"])):
            return False, None
    return True, draft


def prepare(candidate, directory):
    directory.mkdir(exist_ok=True, parents=True)
    package = directory / candidate.filename
    if not package.exists():
        with package.open("xb") as f:
            gh("api", f"repos/{REPO}/actions/artifacts/{candidate.artifact['id']}/zip", stream=f)
    verify_zip(candidate, package)
    checksum = package.with_suffix(".zip.sha256")
    checksum.write_text(f"{candidate.artifact['digest'][7:]}  {candidate.filename}\n",
                        encoding="ascii", newline="\n")
    return package, checksum


def verify_assets(release, files, complete):
    expected = {p.name: p for p in files}
    seen = set()
    for asset in release["assets"]:
        name = asset["name"]
        require(name in expected and name not in seen and asset["state"] == "uploaded",
                "Unexpected or incomplete release asset")
        path = expected[name]
        require(asset["size"] == path.stat().st_size and asset["digest"] == f"sha256:{sha256(path)}",
                "Release asset checksum mismatch")
        seen.add(name)
    if complete:
        require(seen == set(expected), "Missing release assets")
    return [path for name, path in expected.items() if name not in seen]


def publish(candidate, files):
    # Check again after obtaining the release lock and downloading the artifact.
    require(api("git/ref/heads/nightly")["object"]["sha"] == candidate.sha, "Nightly changed")
    allowed, draft = existing(candidate, releases())
    if not allowed:
        print("Already published or superseded.")
        return
    tags = api(f"git/matching-refs/tags/v{candidate.version}")
    for tag in tags:
        name = tag["ref"].removeprefix("refs/tags/")
        if name == candidate.tag:
            require(tag["object"]["sha"] == candidate.sha, "Tag points to a different commit")
        elif name == f"v{candidate.version}" or name.startswith(f"v{candidate.version}("):
            raise ValueError("A different tag already exists for this version")
    if draft is None:
        draft = api("releases", "POST", {
            "tag_name": candidate.tag, "target_commitish": candidate.sha,
            "name": f"Neri {candidate.version}", "body": candidate.description(),
            "draft": True, "prerelease": candidate.preview,
        })
    require(draft["draft"] and draft["prerelease"] == candidate.preview,
            "Refusing to change a published or mismatched release")
    missing = verify_assets(draft, files, complete=False)
    if missing:
        gh("release", "upload", candidate.tag, *map(str, missing), "--repo", REPO)
    endpoint = f"releases/{draft['id']}"
    staged = api(endpoint)
    require(staged["draft"] and staged["target_commitish"] == candidate.sha
            and staged["tag_name"] == candidate.tag and staged["prerelease"] == candidate.preview,
            "Draft changed while uploading")
    verify_assets(staged, files, complete=True)
    require(api("git/ref/heads/nightly")["object"]["sha"] == candidate.sha, "Nightly changed")
    result = api(endpoint, "PATCH", {"draft": False, "prerelease": candidate.preview,
                                     "make_latest": "false" if candidate.preview else "true"})
    require(not result["draft"] and result["prerelease"] == candidate.preview,
            "GitHub did not confirm publication")
    print(result["html_url"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run_id", type=int)
    parser.add_argument("--stable", default="")
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--mode", choices=["plan", "check", "publish"], default="check")
    args = parser.parse_args()
    candidate = eligible(args.run_id, args.stable)
    if candidate is None:
        return
    allowed, _ = existing(candidate, releases())
    if not allowed:
        print("Already published or superseded.")
        return
    environment = "neri-preview" if candidate.preview else "neri-stable"
    print(f"{candidate.tag} {candidate.sha} {candidate.filename} {candidate.artifact['digest']}")
    if args.mode == "plan":
        if output := os.environ.get("GITHUB_OUTPUT"):
            with open(output, "a", encoding="utf-8") as f:
                print(f"environment={environment}", file=f)
                print(f"sha={candidate.sha}", file=f)
        return
    with tempfile.TemporaryDirectory(prefix="neri-release-") as temp:
        files = prepare(candidate, args.directory or Path(temp))
        print("Verified package, version, commit, release notes and SHA-256.")
        if args.mode == "publish":
            if os.environ.get("GITHUB_ACTIONS"):
                require(os.environ.get("RELEASE_ENVIRONMENT") == environment
                        and os.environ.get("RELEASE_SHA") == candidate.sha, "Release plan changed")
            else:
                require(candidate.preview, "Stable releases require the protected workflow")
            publish(candidate, files)


if __name__ == "__main__":
    main()
