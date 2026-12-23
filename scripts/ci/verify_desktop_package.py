"""Run a packaged Lite backend against private copies of photos and video on loopback."""
from __future__ import annotations

import argparse
import ast
import base64
import contextlib
import csv
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener


def require(value, message):
    if not value:
        raise RuntimeError(message)


@contextlib.contextmanager
def backend(root: Path, log: Path):
    python = root / "toolkit/python.exe"
    env = {k: v for k, v in os.environ.items()
           if not k.upper().startswith(("PYTHON", "NERI_", "YOLO_"))}
    env.update(NERI_PARENT_PID=str(os.getpid()), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
               NERI_DINO_STATE_DIR=str(root / "state/learning"),
               NERI_TRAINING_STATE_DIR=str(root / "state/training"),
               LOCALAPPDATA=str(root / "profile/local"), APPDATA=str(root / "profile/roaming"))
    command = [str(python), "-I", "-B", "-m", "uvicorn", "system.backend.main:app",
               "--app-dir", ".", "--host", "127.0.0.1", "--port", "0"]
    with log.open("xb") as stream:
        process = subprocess.Popen(command, cwd=root, env=env, stdin=subprocess.DEVNULL,
                                   stdout=stream, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 90
        while True:
            match = re.search(rb"Uvicorn running on http://127\.0\.0\.1:(\d+)", log.read_bytes())
            if match:
                break
            require(process.poll() is None and time.monotonic() < deadline, f"Startup failed, see {log}")
            time.sleep(0.1)
        origin = "http://127.0.0.1:" + match.group(1).decode("ascii")
        opener = build_opener(ProxyHandler({}))

        def call(path, payload=None, *, method=None, status=200):
            body = None if payload is None else json.dumps(payload).encode("utf-8")
            req = Request(origin + "/api/" + path, body, {"Content-Type": "application/json"}, method=method)
            try:
                response = opener.open(req, timeout=60)
            except HTTPError as exc:
                with exc:
                    raise RuntimeError(f"{path}: HTTP {exc.code}, {exc.read()[:900]!r}") from exc
            with response:
                require(response.status == status, f"{path}: HTTP {response.status}")
                return json.load(response)

        yield call
        call("shutdown", {})
        require(process.wait(timeout=20) == 0, f"Unclean shutdown, see {log}")
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=20)


def run_job(call, payload, count):
    job_id = call("jobs", payload, status=202)["id"]
    deadline = time.monotonic() + 300
    while True:
        job = call("jobs/" + job_id)
        if job["state"] in {"completed", "failed", "cancelled"}:
            break
        require(time.monotonic() < deadline, f"Job timeout: {job_id}")
        time.sleep(0.25)
    errors = [item.get("error") for item in job["results"] if item.get("error")]
    require(job["state"] == "completed" and not job["failed_count"] and not errors,
            f"{job_id}: {job.get('error')} {job['message']} {errors}")
    require(job["total"] == job["processed"] == len(job["results"]) == count, "Incorrect item count")
    with (Path(payload["output_dir"]) / "neri_results.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == count, "Incorrect CSV size")
    return job


def setup_media(root, media, samples):
    media.mkdir()
    photo = media / "照片 01.jpg"
    video = media / "片段 02.mov"
    if samples:
        photos = sorted(p for p in samples.iterdir() if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg"))
        clips = sorted(p for p in samples.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".mov"))
        require(photos and clips, "Samples must include a JPEG and an MP4 or MOV")
        video = video.with_suffix(clips[0].suffix.lower())
        shutil.copyfile(photos[0], photo)
        shutil.copyfile(clips[0], video)
    else:
        # Generate fixtures with the same isolated interpreter used for inference.
        video = video.with_suffix(".mp4")
        subprocess.run([str(root / "toolkit/python.exe"), "-I", "-B", "-c", """
import cv2, numpy as np, sys
from pathlib import Path
p, v = map(Path, sys.argv[1:])
f = np.full((240, 320, 3), (19, 62, 153), dtype='uint8')
p.write_bytes(cv2.imencode('.jpg', f)[1].tobytes())
writer = cv2.VideoWriter('clip.mp4', cv2.VideoWriter_fourcc(*'mp4v'), 12, (320, 240))
if not writer.isOpened():
    raise RuntimeError('VideoWriter unavailable')
for i in range(24):
    cv2.circle(f, (10 + 10*i, 120), 8, (220, 170, 70), -1)
    writer.write(f)
writer.release()
Path('clip.mp4').replace(v)
""", str(photo), str(video)], cwd=media, check=True, timeout=60)
    return photo, video


def start_review(call, folder: Path, photo: Path):
    """Exercise a historical camera without requiring a bundled DINO encoder."""
    camera = folder / ".旧机位"
    camera.mkdir(parents=True)
    path = camera / "sample.jpg"
    shutil.copyfile(photo, path)
    bounds = [1.0, 2.0, 21.0, 22.0]
    payload = json.dumps({"p": str(path), "i": 0, "b": bounds}, ensure_ascii=False, separators=(",", ":"))
    identifier = "dinov3:" + base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    data = {
        "物种名称": "Unknown", "物种数量": "1", "最低置信度": "0.420", "sequence_completed": True,
        "检测框": [{"物种": "Unknown", "置信度": 0.42, "边界框": bounds, "accepted": False,
                    "observation_id": identifier, "model_fingerprint": "desktop-smoke"}],
        "fp_features": {"0": {"bbox": bounds, "int8": base64.b64encode(bytes(range(32))).decode()}},
    }
    with contextlib.closing(sqlite3.connect(camera / "archive.db")) as db, db:
        db.execute("CREATE TABLE detections(base_name TEXT PRIMARY KEY, image_filename TEXT, detection_json TEXT)")
        db.execute("INSERT INTO detections VALUES(?,?,?)", (path.stem, path.name, json.dumps(data)))
    search = call("dino/feedback/similar-search", {
        "input_path": str(folder), "positive_observation_ids": [identifier], "min_similarity": -1,
    })
    require(search["indexed_count"] == 1 and search["items"][0]["observation_id"] == identifier,
            "Historical camera not found")
    request = {"input_path": str(folder), "observation_ids": [identifier], "species_name": "岩羊",
               "feedback_operation_id": "cr:desktop-smoke"}
    require(call("dino/feedback/similar-review", request)["count"] == 1, "Review failed")
    return request


def finish_review(call, request):
    """Replay an acknowledged request after restart and protect the restored box."""
    applied = call("dino/feedback/similar-review", request)
    require(applied["count"] == 1 and len(applied["items"]) == 1, "Review retry failed")
    for _ in range(2):
        undo = call("dino/feedback/revert", {"feedback_operation_id": request["feedback_operation_id"]})
        require(undo["restored_count"] == 1, "Review undo retry failed")
    call("dino/feedback/box", {
        "input_path": request["input_path"], "file_path": applied["paths"][0],
        "observation_id": request["observation_ids"][0], "action": "keep",
        "feedback_operation_id": "desktop:protect",
    })
    pre = call("jobs/preflight", {"input_dir": request["input_path"]})
    require(pre["manual_annotated_count"] == 1 and pre["partial_box_manual_count"] == 1,
            "Protected box missed by preflight")


def verify(application_root: Path, work: Path, samples: Path | None = None):
    source = application_root.resolve(strict=True)
    work = work.resolve()
    require((source / "Neri.exe").is_file() and (source / "toolkit/python.exe").is_file(),
            "Expected an unpacked Windows Lite package")
    require(not work.is_relative_to(source), "Work directory must be outside the package")
    work.mkdir(parents=True, exist_ok=False)
    root = work / "Neri 离线验收"
    # Never start the user's backend or reuse settings, consent or pending uploads.
    for name in ("system", "res", "toolkit", "scripts"):
        shutil.copytree(source / name, root / name)
    for file in source.iterdir():
        if file.suffix in (".txt", ".lock"):
            shutil.copyfile(file, root / file.name)
    media = work / "相机 A"
    photo, video = setup_media(root, media, samples)
    report = {"sample_source": "local_copies" if samples else "generated"}
    module = ast.parse((root / "system/version.py").read_text(encoding="utf-8-sig"))
    version = {stmt.targets[0].id: stmt.value.value for stmt in module.body
               if isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name)
               and isinstance(stmt.value, ast.Constant)}
    expected = version["BASE_VERSION"].replace("-", "_", 1) + "(" + version["DEFAULT_BUILD_CODE"] + ")"
    with backend(root, work / "first.log") as call:
        report["health"] = call("health")
        initial = call("settings?probe_gpu=false")
        require(report["health"]["version"] == initial["app_version"] == expected,
                f"Version differs from the packaged build {expected}: {report['health']}")
        require(not initial.get("gpu_available"), "Startup initialized GPU")
        saved = call("settings", {"settings": {"quick_mark_usage_counts": {"赤狐": 2}}}, method="PUT")
        require(saved["settings"]["quick_mark_usage_counts"]["赤狐"] == 2, "Preference save failed")
        settings = call("settings")
        require(settings["litert_available"] and not settings["pytorch_available"], "Not a Lite runtime")
        models = [m for m in settings["available_models"] if m["path"].endswith(".tflite")]
        require(len(models) == 1 and Path(models[0]["path"]).resolve().is_relative_to(root),
                f"Unexpected model catalog: {models}")
        report["model"] = Path(models[0]["path"]).name
        source_request = {"input_dir": str(media)}
        pre = call("jobs/preflight", source_request)
        require(pre["total_media_files"] == 2 and not pre["has_manual_annotations"], str(pre))
        payload = {**source_request, "output_dir": str(work / "初次导出"), "options": {
            "enable_detection": True, "skip_manual_annotations": True,
            "model_path": models[0]["path"], "model_acceleration": "litert",
            "video_mode": "fast", "vid_stride": 15, "batch_size": 2, "imgsz": 640,
        }}
        first = run_job(call, payload, 2)
        require({x["filename"] for x in first["results"]} == {photo.name, video.name}, "Missing media")
        with contextlib.closing(sqlite3.connect(media / "detections.db")) as conn:
            require(conn.execute("SELECT COUNT(*) FROM detections").fetchone()[0] == 2, "Missing DB rows")
        report["files"] = [{"name": item["filename"], "boxes": len(item["detection_boxes"])}
                           for item in first["results"]]
        for path in (photo, video):
            marked = call("validation/mark", {"input_path": str(media), "file_path": str(path), "action": "empty"})
            require(marked["validated"], "Manual mark was lost")
        require(call("jobs/preflight", source_request)["manual_annotated_count"] == 2, "Stale preflight")
        review = start_review(call, work / "复核样本", photo)
    with backend(root, work / "restart.log") as call:
        finish_review(call, review)
        report["review_retry_undo_keep"] = True
        require(call("jobs/" + first["id"])["state"] == "completed", "History did not survive restart")
        restored = call("settings?probe_gpu=false")
        require(restored["settings"]["quick_mark_usage_counts"]["赤狐"] == 2, "Preference lost on restart")
        payload["output_dir"] = str(work / "保留标注导出")
        second = run_job(call, payload, 2)
        require(all(item["validated"] for item in second["results"]), "Rerun overwrote a manual validation")
        report.update(restart=True, csv_rows=[2, 2], manual_preserved=2, passed=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--application-root", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True, help="New private work directory")
    parser.add_argument("--samples", type=Path, help="Read-only local JPEG and MOV/MP4 folder")
    options = parser.parse_args()
    # Windows CI may redirect stdout through a code page that cannot encode
    # the fixture names. JSON escapes preserve the original filenames.
    print(json.dumps(verify(options.application_root, options.work, options.samples), indent=2))
