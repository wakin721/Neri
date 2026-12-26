from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import pytest

from system.backend import fixed_background as fixed_background
from system.backend.fixed_background import find_fixed_candidates, group_key


def _draw_target(draw: ImageDraw.ImageDraw, box, style=0):
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(220, 48, 42) if style == 0 else (26, 88, 214))
    if style == 0:
        draw.line((x1 + 2, y2 - 3, x2 - 3, y1 + 2), fill=(250, 222, 54), width=3)
        draw.rectangle(
            (x1 + width // 2, y1 + height // 2, x2 - 3, y2 - 3),
            fill=(42, 48, 58),
        )
        draw.ellipse((x1 + 2, y1 + 2, x1 + width // 2, y1 + height // 2), fill=(245, 245, 245))
    else:
        draw.line((x1 + width // 2, y1 + 2, x1 + width // 2, y2 - 3), fill=(245, 245, 245), width=3)
        draw.line((x1 + 2, y1 + height // 2, x2 - 3, y1 + height // 2), fill=(42, 214, 92), width=3)
        draw.rectangle((x1 + 3, y2 - height // 3, x2 - 4, y2 - 3), fill=(245, 194, 26))


def _scene(
    width=360,
    height=240,
    *,
    target_box=(20, 110, 44, 134),
    target_style=0,
    seed=17,
    background_variant=False,
    night=False,
):
    y_gradient = np.linspace(38, 112, height, dtype=np.float32)[:, None]
    x_gradient = np.linspace(22, 86, width, dtype=np.float32)[None, :]
    array = np.stack(
        (
            y_gradient + x_gradient * 0.25,
            y_gradient * 0.82 + x_gradient * 0.18,
            128 - y_gradient * 0.45 + x_gradient * 0.15,
        ),
        axis=2,
    )
    array = np.clip(array, 0, 230).astype(np.uint8)
    image = Image.fromarray(array)
    draw = ImageDraw.Draw(image)
    rng = np.random.default_rng(seed)
    palette = [
        (230, 88, 52), (44, 170, 190), (236, 206, 62), (74, 116, 212),
        (228, 232, 226), (38, 52, 68), (164, 72, 184), (58, 178, 96),
    ]
    for _ in range(36):
        x = int(rng.integers(0, max(1, width - 24)))
        y = int(rng.integers(0, max(1, height - 20)))
        box_w = int(rng.integers(8, 30))
        box_h = int(rng.integers(7, 26))
        color = palette[int(rng.integers(0, len(palette)))]
        if int(rng.integers(0, 2)):
            draw.rectangle((x, y, x + box_w, y + box_h), fill=color)
        else:
            draw.ellipse((x, y, x + box_w, y + box_h), fill=color)
    for _ in range(12):
        x1 = int(rng.integers(0, width))
        y1 = int(rng.integers(0, height))
        x2 = int(rng.integers(0, width))
        y2 = int(rng.integers(0, height))
        draw.line((x1, y1, x2, y2), fill=palette[int(rng.integers(0, len(palette)))], width=2)
    if background_variant:
        x1, y1, x2, y2 = target_box
        draw.rectangle((max(0, x1 - 35), max(0, y1 - 30), max(0, x1 - 4), min(height - 1, y2 + 30)), fill=(26, 204, 222))
        draw.rectangle((min(width - 1, x2 + 5), max(0, y1 - 30), min(width - 1, x2 + 36), min(height - 1, y2 + 30)), fill=(232, 212, 40))
    _draw_target(draw, target_box, target_style)
    if night:
        array = (np.asarray(image, dtype=np.float32) * 0.16).astype(np.uint8)
        return array
    return np.asarray(image).copy()


def _save(path: Path, array: np.ndarray) -> Path:
    Image.fromarray(array).save(path)
    return path


def _box(bounds, **extra):
    return {"物种": "Unknown", "边界框": list(bounds), **extra}


def _record(width, height, boxes, **extra):
    return {"width": width, "height": height, "检测框": list(boxes), **extra}


def _write_video(path: Path, frames, fps=5):
    cv2 = pytest.importorskip("cv2")
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"MJPG"),
        float(fps),
        (width, height),
    )
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    return path


def test_group_key_uses_reliable_tracks_per_camera_and_per_video(tmp_path):
    camera = tmp_path / "cam"
    photo_a = camera / "a.jpg"
    photo_b = camera / "b.jpg"
    reliable = {"track_id": "fixed-spot"}
    assert group_key(photo_a, 0, reliable) == group_key(photo_b, 7, reliable)

    proxy_a = tmp_path / "clip.mp4.neri-frame-000000000001"
    proxy_b = tmp_path / "clip.mp4.neri-frame-000000000009"
    assert group_key(proxy_a, 0, reliable) == group_key(proxy_b, 4, reliable)
    assert group_key(proxy_a, 0, reliable) != group_key(tmp_path / "other.mp4.neri-frame-000000000001", 0, reliable)

    assert group_key(photo_a, 0, {}) != group_key(photo_a, 1, {})
    uncertain = {"track_id": "fixed-spot", "tracking_confirmed": False}
    assert group_key(photo_a, 0, uncertain) != group_key(photo_a, 1, uncertain)
    pending = {"track_id": "fixed-spot", "tracking_status": "unconfirmed"}
    assert group_key(photo_a, 0, pending) != group_key(photo_a, 1, pending)
    short_a = {"track_id": "1", "event_id": "event-a"}
    short_b = {"track_id": "1", "event_id": "event-b"}
    short_same = {"track_id": "1", "event_id": "event-a"}
    assert group_key(photo_a, 0, short_a) == group_key(photo_b, 3, short_same)
    assert group_key(photo_a, 0, short_a) != group_key(photo_b, 3, short_b)
    local = {"track_id": "1"}
    assert group_key(photo_a, 0, local) != group_key(photo_b, 3, local)
    assert group_key(photo_a, 0, local, record={"event_id": "event-a"}) == group_key(photo_b, 3, short_same)
    assert group_key(photo_a, 0, local, record={"event_id": "event-a"}) != group_key(photo_b, 3, short_b)
    proxy_same_video = tmp_path / "clip.mp4.neri-frame-000000000002"
    assert group_key(proxy_a, 0, short_a) != group_key(proxy_same_video, 1, short_b)


def test_multiple_seed_groups_find_one_new_fixed_background_match(tmp_path):
    scene = _scene()
    box = [20, 110, 44, 134]
    seed_a = _save(tmp_path / "seed_a.png", scene)
    seed_b = _save(tmp_path / "seed_b.png", scene)
    candidate = _save(tmp_path / "candidate.png", scene)
    records = {
        path: _record(360, 240, [_box(box, capture_time=f"2026-01-0{index + 1}T09:00:00")])
        for index, path in enumerate((seed_a, seed_b, candidate))
    }
    progress_calls = []
    results = find_fixed_candidates(
        records,
        [[(seed_a, 0)], [(seed_b, 0)]],
        validated=set(),
        check=lambda: None,
        progress=lambda phase, done, total, fraction: progress_calls.append((phase, done, total, fraction)),
    )
    assert len(results) == 1
    match = results[0]
    assert match["path"] == candidate
    assert match["index"] == 0
    assert match["seed_indices"] == [0, 1]
    assert match["members"] == [(candidate, 0)]
    assert match["score"] >= fixed_background._SCORE_MIN
    assert all(path != seed_a and path != seed_b for path, _ in match["members"])
    fractions = [item[3] for item in progress_calls]
    assert fractions == sorted(fractions)
    assert fractions[-1] == 1.0


def test_target_and_surrounding_background_similarity_are_both_required(tmp_path, monkeypatch):
    scene = _scene()
    box = [20, 110, 44, 134]
    seed = _save(tmp_path / "seed.png", scene)
    same = _save(tmp_path / "same.png", scene)
    changed_target = _save(tmp_path / "changed_target.png", _scene(target_style=1))
    changed_ring = _save(tmp_path / "changed_ring.png", _scene(background_variant=True))
    registered = []
    original = fixed_background._RegistrationCache.camera_stable

    def record_registration(cache, left, right):
        registered.append(right.ref.path)
        return original(cache, left, right)

    monkeypatch.setattr(fixed_background._RegistrationCache, "camera_stable", record_registration)
    records = {
        path: _record(360, 240, [_box(box)])
        for path in (seed, same, changed_target, changed_ring)
    }
    results = find_fixed_candidates(
        records,
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
    )
    assert [item["path"] for item in results] == [same]
    assert registered == [same]


def test_distant_tracks_read_lighting_once_per_ref(tmp_path, monkeypatch):
    paths = [tmp_path / f"{i}.png" for i in range(16)]
    records = {
        p: _record(360, 240, [_box([10, 10, 30, 30] if i < 8 else [300, 170, 320, 190])])
        for i, p in enumerate(paths)
    }
    reads = []
    original = fixed_background._declared_lighting

    def read_lighting(ref):
        reads.append(ref.path)
        return original(ref)

    monkeypatch.setattr(fixed_background, "_declared_lighting", read_lighting)
    result = find_fixed_candidates(records, [[(p, 0)] for p in paths[:8]], validated=set(), check=None)
    assert not result
    assert len(reads) == len(set(reads)) <= len(paths)


def test_protected_candidates_are_skipped_and_history_uses_validated_seed(tmp_path):
    scene = _scene()
    bounds = [20, 110, 44, 134]
    seed = _save(tmp_path / "seed.png", scene)
    candidate = _save(tmp_path / "candidate.png", scene)
    protected = _save(tmp_path / "protected.png", scene)
    validated_file = _save(tmp_path / "validated.png", scene)
    seed_box = {
        "物种": "空",
        "边界框": bounds,
        "feedback_status": "confirmed",
        "label_source": "box_annotation",
        "fixed_background_seed": True,
    }
    protected_boxes = [
        _box(bounds, 物种="人员"),
        _box(bounds, detector_category="vehicle"),
        _box(bounds, feedback_status="confirmed"),
        _box(bounds, false_positive_protected=True),
        _box(bounds, learning_excluded=True),
        _box(bounds, is_moving=True),
        _box(bounds, 物种="空"),
    ]
    records = {
        seed: _record(360, 240, [seed_box]),
        candidate: _record(360, 240, [_box(bounds)]),
        protected: _record(360, 240, protected_boxes),
        validated_file: _record(360, 240, [_box(bounds)]),
    }
    validated = {seed, validated_file}
    results = find_fixed_candidates(
        records,
        [[(seed, 0)]],
        validated=validated,
        check=lambda: None,
        history=True,
    )
    assert [(item["path"], item["index"]) for item in results] == [(candidate, 0)]
    assert results[0]["seed_indices"] == [0]


def test_day_night_camera_shift_and_moving_tracks_are_rejected(tmp_path):
    scene = _scene()
    bounds = [20, 110, 44, 134]
    seed = _save(tmp_path / "seed.png", scene)
    explicit_night = _save(tmp_path / "explicit_night.png", scene)
    image_night = _save(tmp_path / "image_night.png", _scene(night=True))

    shifted_scene = np.roll(scene, 26, axis=1)
    x1, y1, x2, y2 = bounds
    patch_x1, patch_y1 = max(0, x1 - 38), max(0, y1 - 38)
    patch_x2, patch_y2 = min(360, x2 + 38), min(240, y2 + 38)
    shifted_scene[patch_y1:patch_y2, patch_x1:patch_x2] = scene[patch_y1:patch_y2, patch_x1:patch_x2]
    camera_shifted = _save(tmp_path / "camera_shifted.png", shifted_scene)

    move_a = _save(tmp_path / "move_a.png", scene)
    move_b = _save(tmp_path / "move_b.png", scene)
    records = {
        seed: _record(360, 240, [_box(bounds, day_night="day")]),
        explicit_night: _record(360, 240, [_box(bounds, day_night="night")]),
        image_night: _record(360, 240, [_box(bounds)]),
        camera_shifted: _record(360, 240, [_box(bounds)]),
        move_a: _record(360, 240, [_box([20, 90, 44, 114], track_id="moving-animal")]),
        move_b: _record(360, 240, [_box([150, 90, 174, 114], track_id="moving-animal")]),
    }
    results = find_fixed_candidates(
        records,
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
    )
    assert results == []


def test_video_temporal_change_is_rejected_and_photos_only_skips_video(tmp_path):
    scene = _scene()
    changed = _scene(target_style=1)
    bounds = [20, 110, 44, 134]
    seed = _save(tmp_path / "seed.png", scene)
    stable_video = _write_video(tmp_path / "stable.avi", [scene, scene])
    changed_video = _write_video(tmp_path / "changed.avi", [scene, changed])
    records = {
        seed: _record(360, 240, [_box(bounds)]),
        stable_video: _record(360, 240, [
            _box(bounds, frame_index=0, track_id="stable-track"),
            _box(bounds, frame_index=1, track_id="stable-track"),
        ], media_type="video"),
        changed_video: _record(360, 240, [
            _box(bounds, frame_index=0, track_id="changed-track"),
            _box(bounds, frame_index=1, track_id="changed-track"),
        ], media_type="video"),
    }
    results = find_fixed_candidates(
        records,
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
    )
    assert [item["path"] for item in results] == [stable_video]
    assert "视频" in results[0]["reason"]
    assert "配准" in results[0]["reason"]

    photos_only_results = find_fixed_candidates(
        records,
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
        photos_only=lambda: True,
    )
    assert photos_only_results == []


def test_temporal_check_runs_once_only_for_compatible_video(tmp_path, monkeypatch):
    from system.backend import fixed_background as fb
    scene = _scene()
    bounds = [20, 110, 44, 134]
    paths = [_write_video(tmp_path / f"{i}.avi", [scene, scene]) for i in range(3)]
    records = {p: _record(360, 240, [_box(bounds, frame_index=0)], media_type="video")
               for p in paths}
    checks = []
    monkeypatch.setattr(fb, "_video_temporal_stable",
                        lambda profile, *args, **kwargs: checks.append(profile) or False)
    def run():
        return find_fixed_candidates(records, [[(p, 0)] for p in paths[:2]],
                                     validated=set(), check=lambda: None)
    with monkeypatch.context() as patch:
        patch.setattr(fb, "_profile_similarity", lambda *_: (0., 1.))
        assert not run()
        assert not checks
    assert not run()
    assert len(checks) == 1


def test_photo_video_fov_registration_maps_target_and_rejects_out_of_frame(tmp_path):
    full_width, full_height = 640, 480
    video_box = [140, 180, 168, 208]
    full_scene = _scene(
        full_width,
        full_height,
        target_box=tuple(video_box),
        seed=91,
    )
    video = _write_video(tmp_path / "camera.avi", [full_scene, full_scene])

    photo_ok_array = full_scene[150:430, 100:460].copy()
    photo_ok_box = [40, 30, 68, 58]
    photo_ok = _save(tmp_path / "photo_ok.png", photo_ok_array)

    photo_out_array = full_scene[140:420, 260:620].copy()
    decoy_x1 = int(round((video_box[0] / full_width) * photo_out_array.shape[1]))
    decoy_y1 = int(round((video_box[1] / full_height) * photo_out_array.shape[0]))
    decoy_x2 = int(round((video_box[2] / full_width) * photo_out_array.shape[1]))
    decoy_y2 = int(round((video_box[3] / full_height) * photo_out_array.shape[0]))
    decoy_box = [decoy_x1, decoy_y1, decoy_x2, decoy_y2]
    decoy_image = Image.fromarray(photo_out_array)
    _draw_target(ImageDraw.Draw(decoy_image), decoy_box, 0)
    photo_out_array = np.asarray(decoy_image).copy()
    photo_out = _save(tmp_path / "photo_out.png", photo_out_array)

    records = {
        video: _record(full_width, full_height, [
            _box(video_box, frame_index=0, track_id="camera-fixed"),
            _box(video_box, frame_index=1, track_id="camera-fixed"),
        ], media_type="video"),
        photo_ok: {"检测框": [_box(photo_ok_box)]},
        photo_out: {"检测框": [_box(decoy_box)]},
    }
    results = find_fixed_candidates(
        records,
        [[(video, 0), (video, 1)]],
        validated=set(),
        check=lambda: None,
    )
    assert [item["path"] for item in results] == [photo_ok]
    assert "配准" in results[0]["reason"]


def test_out_of_frame_cross_media_prefilter_does_not_decode_every_photo(tmp_path, monkeypatch):
    full_width, full_height = 640, 480
    video_box = [40, 170, 68, 198]
    full_scene = _scene(
        full_width,
        full_height,
        target_box=tuple(video_box),
        seed=113,
    )
    video = _write_video(tmp_path / "full.avi", [full_scene, full_scene])
    crop = full_scene[130:410, 280:640].copy()
    decoy_x1 = int(round((video_box[0] / full_width) * crop.shape[1]))
    decoy_y1 = int(round((video_box[1] / full_height) * crop.shape[0]))
    decoy_x2 = int(round((video_box[2] / full_width) * crop.shape[1]))
    decoy_y2 = int(round((video_box[3] / full_height) * crop.shape[0]))
    decoy_box = [decoy_x1, decoy_y1, decoy_x2, decoy_y2]
    decoy_image = Image.fromarray(crop)
    _draw_target(ImageDraw.Draw(decoy_image), decoy_box, 0)
    crop = np.asarray(decoy_image).copy()

    records = {
        video: _record(full_width, full_height, [
            _box(video_box, frame_index=0, track_id="edge-fixed"),
            _box(video_box, frame_index=1, track_id="edge-fixed"),
        ], media_type="video"),
    }
    for index in range(8):
        path = _save(tmp_path / f"out_{index:02d}.png", crop)
        records[path] = {"检测框": [_box(decoy_box)]}

    decoded_photos = []
    original_get_key = fixed_background._ImageStore.get_key

    def counting_get_key(self, key):
        if key[0] == "p" and key not in self._cache:
            decoded_photos.append(key[1])
        return original_get_key(self, key)

    monkeypatch.setattr(fixed_background._ImageStore, "get_key", counting_get_key)
    results = find_fixed_candidates(
        records,
        [[(video, 0), (video, 1)]],
        validated=set(),
        check=lambda: None,
    )
    assert results == []
    assert len(set(decoded_photos)) <= fixed_background._SIGNATURE_PROBES


def test_cross_media_without_candidate_dimensions_skips_without_video_decode(tmp_path, monkeypatch):
    scene = _scene()
    bounds = [20, 110, 44, 134]
    seed = _save(tmp_path / "seed.png", scene)
    video = _write_video(tmp_path / "no_dims.avi", [scene, scene])
    records = {
        seed: _record(360, 240, [_box(bounds)]),
        video: {"检测框": [
            _box(bounds, frame_index=0, track_id="no-dim-track"),
            _box(bounds, frame_index=1, track_id="no-dim-track"),
        ], "media_type": "video"},
    }
    decoded = []

    def forbidden_reader(*args, **kwargs):
        decoded.append(args)
        raise AssertionError("cross-media candidate without dimensions must be skipped")

    monkeypatch.setattr(fixed_background, "_read_video_frame", forbidden_reader)
    results = find_fixed_candidates(
        records,
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
    )
    assert results == []
    assert decoded == []


def test_video_group_decodes_only_representative_frames_and_cancels_promptly(tmp_path, monkeypatch):
    scene = _scene()
    bounds = [20, 110, 44, 134]
    seed = _save(tmp_path / "seed.png", scene)
    video = _write_video(tmp_path / "many.avi", [scene for _ in range(6)])
    records = {
        seed: _record(360, 240, [_box(bounds)]),
        video: _record(360, 240, [
            _box(bounds, frame_index=frame, track_id="many-frames")
            for frame in range(6)
        ], media_type="video"),
    }
    decoded = []
    original_reader = fixed_background._read_video_frame

    def counting_reader(source, frame_index, check):
        decoded.append(int(frame_index) if frame_index is not None else None)
        return original_reader(source, frame_index, check)

    monkeypatch.setattr(fixed_background, "_read_video_frame", counting_reader)
    results = find_fixed_candidates(
        records,
        [[(seed, 0)]],
        validated=set(),
        check=lambda: None,
    )
    assert [item["path"] for item in results] == [video]
    assert len(decoded) <= 2
    assert set(decoded) != set(range(6))

    class Cancelled(Exception):
        pass

    decoded.clear()

    def cancelling_check():
        if len(decoded) >= 1:
            raise Cancelled()

    with pytest.raises(Cancelled):
        find_fixed_candidates(
            records,
            [[(seed, 0)]],
            validated=set(),
            check=cancelling_check,
        )
    assert len(decoded) == 1
