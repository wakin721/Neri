from __future__ import annotations

from pathlib import Path
import shutil

import numpy as np
import pytest

from system.backend.false_positive_match import find_candidates
from system.backend.fixed_background import find_fixed_candidates


WIDTH, HEIGHT = 1920, 1080
X1, X2, BOTTOM = 1, 1912, 1079
A_TOPS = (703, 633, 706)
B_TOPS = (698, 684, 663)
SETTINGS = {"enabled": True, "min_events": 3, "position": "high", "appearance": "high",
            "ignored_evidence": []}


def _cluster(run="run", number=74, **extra):
    return {
        "cluster_id": f"{run}:{number}", "run_id": run, "candidate_number": number,
        "status": "clustered", "density_verified": True, **extra,
    }


CLUSTER = _cluster()


def _scene(variant=0):
    # A dim textured foreground with a stable horizon, as in a night video.
    rng = np.random.default_rng(74)
    gray = np.linspace(10, 125, HEIGHT, dtype=np.uint8)[:, None]
    gray = gray + rng.integers(0, 18, (HEIGHT, WIDTH), dtype=np.uint8)
    gray[340:347, 150:1200] = 210
    gray[180:420, 800:812] = 190
    scene = np.repeat(gray[:, :, None], 3, axis=2)
    if variant:
        scene[:] = (185, 20, 80)
        scene[:, ::4] = (30, 220, 20)
    return scene


def _write_video(path, scene):
    cv2 = pytest.importorskip("cv2")
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (WIDTH, HEIGHT))
    assert writer.isOpened()
    try:
        frame = cv2.cvtColor(scene, cv2.COLOR_RGB2BGR)
        for _ in range(3):
            writer.write(frame)
    finally:
        writer.release()
    return path


def _box(top, bottom, frame, *, track, event, day, cluster=CLUSTER, x_bounds=(X1, X2), **extra):
    box = {
        "物种": "Unknown",
        "accepted": False,
        "边界框": [x_bounds[0], top, x_bounds[1], bottom],
        "event_id": event,
        "track_id": track,
        "frame_index": frame,
        "capture_time": f"2026-01-{day:02d}T10:00:00.{frame * 200000:06d}+00:00",
    }
    if cluster is not None:
        box["rejection_cluster"] = cluster
    box.update(extra)
    return box


def _record(tops, *, day, event, track, cluster=CLUSTER, bottoms=None,
            x_bounds=(X1, X2), box_extra=None, record_extra=None):
    bottoms = bottoms or (BOTTOM,) * len(tops)
    boxes = []
    for frame, (top, bottom) in enumerate(zip(tops, bottoms)):
        box = _box(top, bottom, frame, track=track, event=event, day=day,
                   cluster=cluster, x_bounds=x_bounds)
        box.update(box_extra or {})
        boxes.append(box)
    return {
        "width": WIDTH, "height": HEIGHT, "media_type": "video",
        "检测框": boxes, **(record_extra or {}),
    }


def _matches(records, seed):
    camera = find_candidates(
        records, (seed, 0), burst=False, settings=SETTINGS, validated=set(), check=lambda: None)
    fixed = find_fixed_candidates(
        records, [[(seed, index) for index in range(3)]],
        validated=set(), check=lambda: None)
    return camera, fixed


@pytest.fixture(scope="module")
def videos(tmp_path_factory):
    root = tmp_path_factory.mktemp("video-background-review")
    camera, other_camera = root / "camera", root / "other-camera" / "day4.avi"
    scene = _scene()
    first = _write_video(camera / "day1.avi", scene)
    second = _write_video(camera / "day4.avi", scene)
    different = _write_video(camera / "different.avi", _scene(1))
    other_camera.parent.mkdir()
    shutil.copyfile(second, other_camera)
    return first, second, different, other_camera


def test_cross_day_trusted_cluster_videos_enter_review_with_same_frame_protection(videos):
    first, second, _, _ = videos
    records = {
        first: _record(A_TOPS, day=1, event="event-a", track="track-a"),
        second: _record(B_TOPS, day=4, event="event-b", track="track-b")}
    records[second]["检测框"].insert(0, _box(
        B_TOPS[2], BOTTOM, 2, track="animal-b", event="event-b", day=4,
        物种="赤狐", accepted=True, feedback_status="confirmed"))

    camera, fixed = _matches(records, first)
    camera_hits = [row for row in camera if Path(row["path"]) == second]
    assert len(camera_hits) == 1
    assert camera_hits[0]["index"] in {1, 2, 3}

    assert len(fixed) == 1
    assert Path(fixed[0]["path"]) == second
    assert fixed[0]["seed_indices"] == [0]
    assert {index for _, index in fixed[0]["members"]} == {1, 2, 3}

    strict = find_fixed_candidates(
        records, [[(first, index) for index in range(3)]],
        validated=set(), check=lambda: None, history=True)
    assert strict == []


def test_cross_time_relaxation_rejects_unsafe_or_untrusted_cases(videos):
    first, second, different, other_camera = videos
    seed_record = _record(A_TOPS, day=1, event="event-a", track="track-a")

    def assert_rejected(name, candidate, candidate_record, seed=seed_record):
        records = {first: seed, candidate: candidate_record}
        camera, fixed = _matches(records, first)
        camera_paths = {Path(row["path"]) for row in camera}
        fixed_paths = {Path(row["path"]) for row in fixed}
        assert candidate not in camera_paths, f"camera accepted {name}"
        assert candidate not in fixed_paths, f"fixed accepted {name}"

    base = dict(day=4, event="event-b", track="track-b")
    assert_rejected("different run", second, _record(B_TOPS, cluster=_cluster("other"), **base))
    assert_rejected("different cluster", second, _record(B_TOPS, cluster=_cluster(number=75), **base))
    assert_rejected("noise", second, _record(B_TOPS, cluster=_cluster(is_noise=True), **base))
    assert_rejected("unknown cluster", second, _record(B_TOPS, cluster=None, **base))
    assert_rejected(
        "low-trust cluster", second,
        _record(B_TOPS, cluster=_cluster(density_verified=False), **base))
    assert_rejected("confirmed box", second, _record(
        B_TOPS, box_extra={"feedback_status": "confirmed"}, **base))
    assert_rejected("accepted box", second, _record(
        B_TOPS, box_extra={"accepted": True}, **base))
    assert_rejected("explicit motion", second, _record(
        B_TOPS, box_extra={"is_moving": True},
        record_extra={"motion_status": "moving"}, **base))
    assert_rejected("rigid translation", second, _record(
        (690, 672, 654), bottoms=(1071, 1053, 1035), **base))
    assert_rejected("low similarity", different, _record(B_TOPS, **base))
    assert_rejected("different camera", other_camera, _record(B_TOPS, **base))
    partially_protected = _record(B_TOPS, **base)
    partially_protected["检测框"][-1]["false_positive_protected"] = True
    assert_rejected("protected member in same track", second, partially_protected)
    assert_rejected("different location", second, _record(
        (17, 40, 57), bottoms=(400, 400, 400), **base))

    # Exceed the normal fixed-background drift limit, but in a small region.
    small_seed = _record(
        (495, 461, 500), day=1, event="event-a", track="track-a",
        bottoms=(650, 650, 650), x_bounds=(800, 1100))
    small_candidate = _record(
        (500, 466, 505), bottoms=(650, 650, 650), x_bounds=(800, 1100), **base)
    assert_rejected("small object", second, small_candidate, seed=small_seed)
