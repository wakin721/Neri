import base64
import math
from pathlib import Path

import cv2
from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from system.backend.cluster_images import router
from system.detection_db import init_db, upsert_detections_bulk
from system.dinov3.observation_support import make_dinov3_observation_id


def _example(tmp_path: Path, suffix: str):
    file = tmp_path / ("camera" + suffix)
    file.write_bytes(b"test")
    oid = make_dinov3_observation_id(file, 0, [.1, .1, .4, .4])
    # After a drag the identifier still names the original rectangle.
    boxes = [
        {"物种": "Unknown", "边界框": [.5, .5, .85, .85], "observation_id": oid, "frame_index": 3},
        {"物种": "赤狐", "边界框": [50, 30, 150, 170], "frame_index": 3},
        {"物种": "家犬", "边界框": [200, 20, 300, 100], "frame_index": 5},
        {"物种": "空", "边界框": [50, 250, 150, 340], "frame_index": 3},
    ]
    db = str(tmp_path / "detections.db")
    init_db(db)
    upsert_detections_bulk(db, [(file.stem, file.name, {"检测框": boxes})])
    return file, oid


def _write_record(file: Path, boxes: list):
    db = str(file.parent / "detections.db")
    init_db(db)
    upsert_detections_bulk(db, [(file.stem, file.name, {"检测框": boxes})])


def _write_jpeg(path: Path, image: np.ndarray):
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 100])
    assert ok
    path.write_bytes(encoded.tobytes())


def _write_video(path: Path, frames: list[np.ndarray], fps: float = 5.0):
    height, width = frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height),
    )
    assert writer.isOpened()
    try:
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def _color_masks(image: np.ndarray):
    yellow = (
        (image[..., 2] > 150)
        & (image[..., 1] > 120)
        & (image[..., 0] < 100)
    )
    cyan = (
        (image[..., 0] > 150)
        & (image[..., 1] > 120)
        & (image[..., 2] < 100)
    )
    return yellow, cyan


def _outline_bbox(mask: np.ndarray, min_coverage: float = 0.8):
    ys, xs = np.where(mask)
    assert xs.size > 0
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    assert mask[y0:min(y0 + 5, mask.shape[0]), x0:x1 + 1].any(axis=0).mean() >= min_coverage
    assert mask[max(0, y1 - 4):y1 + 1, x0:x1 + 1].any(axis=0).mean() >= min_coverage
    assert mask[y0:y1 + 1, x0:min(x0 + 5, mask.shape[1])].any(axis=1).mean() >= min_coverage
    assert mask[y0:y1 + 1, max(0, x1 - 4):x1 + 1].any(axis=1).mean() >= min_coverage
    return x0, y0, x1, y1


@pytest.mark.parametrize("suffix", [".jpg", ".mov"])
def test_cluster_preview_uses_latest_geometry_and_only_companions_in_same_frame(tmp_path, monkeypatch, suffix):
    app = FastAPI()
    app.include_router(router)
    file, oid = _example(tmp_path, suffix)
    image = np.zeros((400, 800, 3), np.uint8)
    image[200:340, 400:680] = 255
    calls = []

    def read(event):
        calls.append(event)
        return image.copy()

    monkeypatch.setattr("system.backend.media_examples._read_media_frame", read)
    with TestClient(app) as client:
        def request(context):
            res = client.get(f"/api/dino/feedback/observations/{oid}/review-image",
                             params={"context": context})
            assert res.status_code == 200 and res.headers["content-type"] == "image/jpeg"
            return cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_COLOR)

        crop = request(False)
        assert max(crop.shape) <= 320
        assert crop[crop.shape[0] // 2, crop.shape[1] // 2].min() > 240
        frame = request(True)
        assert frame.shape == (400, 800, 3)
        assert frame[200, 480, 2] > 160  # selected, amber
        assert frame[30, 80, 0] > 160  # same-frame companion, cyan
        assert frame[20, 250].max() < 20
        assert frame[250, 90].max() < 20
        assert all(Path(e["source_path"]) == file and e["frame_index"] == 3 for e in calls)
        assert len(calls) == 2
        foreign = make_dinov3_observation_id(file, 0, [0, 0, 1, 1])
        assert client.get(f"/api/dino/feedback/observations/{foreign}/review-image").status_code == 400
        assert len(calls) == 2


def test_review_frame_keeps_full_chinese_image_and_filters_companions(tmp_path):
    app = FastAPI()
    app.include_router(router)
    root = tmp_path / "中文机位"
    root.mkdir()
    media = root / "赤狐照片.jpg"
    source = np.full((180, 320, 3), 120, np.uint8)
    source[150:174, 278:310] = 235
    _write_jpeg(media, source)
    encoded_source = cv2.imdecode(
        np.fromfile(str(media), dtype=np.uint8), cv2.IMREAD_COLOR,
    )
    oid = make_dinov3_observation_id(media, 0, [.25, .25, .5, .5])
    boxes = [
        {"物种": "Unknown", "边界框": [.01, .02, .13, .18],
         "observation_id": oid, "timestamp": 1.25},
        {"物种": "赤狐", "边界框": [.5, .4, .7, .8], "timestamp": 1.25},
        {"物种": "家犬", "边界框": [200, 60, 280, 120], "timestamp": 1.25},
        {"物种": "赤狐", "边界框": [.2, .2, .3, .3], "timestamp": 2.0},
        {"物种": "空", "边界框": [.3, .2, .4, .3], "timestamp": 1.25},
        {"物种": "赤狐", "边界框": [.35, .2, .45, .3], "timestamp": 1.25,
         "false_positive": {"level": "high", "exclude": True}},
        {"物种": "赤狐", "边界框": [.46, .2, .56, .3], "timestamp": 1.25,
         "auto_excluded": True},
        {"物种": "赤狐", "边界框": [.57, .2, .67, .3], "timestamp": 1.25,
         "false_positive": {"level": "high", "exclude": True},
         "feedback_status": "confirmed"},
        {"物种": "赤狐", "边界框": [.2, .2, .1, .3], "timestamp": 1.25},
        {"物种": "赤狐", "边界框": [-100, -100, -10, -10], "timestamp": 1.25},
        {"物种": "赤狐", "边界框": ["bad", 20, 30, 40], "timestamp": 1.25},
        {"物种": "赤狐", "timestamp": 1.25},
        "not-a-box",
    ]
    _write_record(media, boxes)

    with TestClient(app) as client:
        res = client.get(f"/api/dino/feedback/observations/{oid}/review-frame")
        assert res.status_code == 200
        assert res.headers["cache-control"] == "private, no-store"
        payload = res.json()
        assert payload["width"] == 320 and payload["height"] == 180
        decoded = base64.b64decode(payload["image_base64"], validate=True)
        assert decoded.startswith(b"\xff\xd8")
        frame = cv2.imdecode(np.frombuffer(decoded, np.uint8), cv2.IMREAD_COLOR)
        assert frame.shape == (180, 320, 3)
        assert np.mean(np.abs(frame.astype(np.int16) - encoded_source.astype(np.int16))) < 2.0
        assert frame[162, 294].mean() > 220
        assert frame[0, 0].mean() == pytest.approx(120, abs=10)

        expected_boxes = [
            [.01, .02, .13, .18],
            [.5, .4, .7, .8],
            [200 / 320, 60 / 180, 280 / 320, 120 / 180],
            [.57, .2, .67, .3],
        ]
        assert len(payload["boxes"]) == len(expected_boxes)
        for actual, expected in zip(payload["boxes"], expected_boxes):
            assert actual == pytest.approx(expected, abs=1e-9)

        foreign = make_dinov3_observation_id(media, 0, [.2, .2, .3, .3])
        assert client.get(
            f"/api/dino/feedback/observations/{foreign}/review-frame",
        ).status_code == 400
        missing = make_dinov3_observation_id(root / "missing.jpg", 0, [.1, .1, .2, .2])
        assert client.get(
            f"/api/dino/feedback/observations/{missing}/review-frame",
        ).status_code == 404


def test_review_image_focus_small_box_matches_two_to_one_zoom_and_centers_target(tmp_path):
    app = FastAPI()
    app.include_router(router)
    media = tmp_path / "focused-small.jpg"
    width, height = 800, 400
    source = np.full((height, width, 3), 55, np.uint8)
    source[135:144, 250:259] = 230
    _write_jpeg(media, source)

    target_bounds = [370, 170, 430, 230]
    oid = make_dinov3_observation_id(media, 0, [.1, .1, .2, .2])
    _write_record(media, [
        {"物种": "Unknown", "边界框": target_bounds,
         "observation_id": oid, "frame_index": 0},
    ])

    fit_height = min(width / 2.0, float(height))
    box_width = target_bounds[2] - target_bounds[0]
    box_height = target_bounds[3] - target_bounds[1]
    fraction = max(float(box_height), box_width / 2.0) / fit_height
    zoom = max(1.0, min(5.0, 0.9 / math.sqrt(fraction)))
    expected_width = 2.0 * fit_height / zoom
    expected_height = fit_height / zoom

    with TestClient(app) as client:
        res = client.get(
            f"/api/dino/feedback/observations/{oid}/review-image",
            params={"context": "true", "focus": "true"},
        )
    assert res.status_code == 200
    assert res.headers["content-type"] == "image/jpeg"
    assert res.headers["cache-control"] == "private, no-store"
    frame = cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_COLOR)
    output_height, output_width = frame.shape[:2]
    assert output_width == pytest.approx(expected_width, abs=1.5)
    assert output_height == pytest.approx(expected_height, abs=1.5)
    assert output_width / output_height == pytest.approx(2.0, rel=0.01)

    yellow, cyan = _color_masks(frame)
    assert not cyan.any()
    x0, y0, x1, y1 = _outline_bbox(yellow)
    assert (x0 + x1) / 2.0 == pytest.approx(output_width / 2.0, abs=1.5)
    assert (y0 + y1) / 2.0 == pytest.approx(output_height / 2.0, abs=1.5)
    assert x0 > 30 and y0 > 10
    assert x1 < output_width - 30 and y1 < output_height - 10

    white = np.min(frame, axis=2) > 175
    marker_ys, marker_xs = np.where(white)
    assert marker_xs.size > 40
    marker_width = int(marker_xs.max() - marker_xs.min() + 1)
    marker_height = int(marker_ys.max() - marker_ys.min() + 1)
    assert 8 <= marker_width <= 10
    assert 8 <= marker_height <= 10
    assert abs(marker_width - marker_height) <= 1


def test_review_image_focus_clamps_edges_and_offsets_visible_siblings(tmp_path):
    app = FastAPI()
    app.include_router(router)
    media = tmp_path / "focused-edge.jpg"
    source = np.full((400, 800, 3), 80, np.uint8)
    _write_jpeg(media, source)

    oid = make_dinov3_observation_id(media, 0, [.1, .1, .2, .2])
    _write_record(media, [
        {"物种": "Unknown", "边界框": [740, 180, 800, 260],
         "observation_id": oid, "frame_index": 0},
        {"物种": "赤狐", "边界框": [450, 130, 490, 170], "frame_index": 0},
        {"物种": "家犬", "边界框": [520, 130, 560, 170], "frame_index": 1},
        {"物种": "空", "边界框": [520, 190, 560, 230], "frame_index": 0},
        {"物种": "赤狐", "边界框": [520, 250, 560, 290], "frame_index": 0,
         "false_positive": {"level": "high", "exclude": True}},
        {"物种": "家犬", "边界框": [120, 150, 180, 210], "frame_index": 0},
    ])

    with TestClient(app) as client:
        res = client.get(
            f"/api/dino/feedback/observations/{oid}/review-image",
            params={"context": "true", "focus": "true"},
        )
    assert res.status_code == 200
    frame = cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_COLOR)
    output_height, output_width = frame.shape[:2]
    assert output_width < 800 and output_height < 400

    yellow, cyan = _color_masks(frame)
    yx0, yy0, yx1, yy1 = _outline_bbox(yellow)
    assert yx1 >= output_width - 3
    assert yx0 > output_width // 2
    assert yy0 > 20 and yy1 < output_height - 20

    cx0, cy0, cx1, cy1 = _outline_bbox(cyan, min_coverage=0.75)
    assert 35 <= cx0 <= 55
    assert 65 <= cx1 <= 95
    assert 5 <= cy0 <= 25
    assert 35 <= cy1 <= 60
    assert cx1 < 100
    assert not cyan[:, 100:].any()


def test_review_image_focus_large_target_keeps_context_or_returns_full_frame(tmp_path):
    app = FastAPI()
    app.include_router(router)
    first_dir = tmp_path / "context"
    second_dir = tmp_path / "fallback"
    first_dir.mkdir()
    second_dir.mkdir()
    first = first_dir / "portrait-context.jpg"
    second = second_dir / "portrait-fallback.jpg"
    source = np.full((800, 400, 3), 70, np.uint8)
    _write_jpeg(first, source)
    _write_jpeg(second, source)

    first_oid = make_dinov3_observation_id(first, 0, [.1, .1, .2, .2])
    second_oid = make_dinov3_observation_id(second, 0, [.1, .1, .2, .2])
    _write_record(first, [
        {"物种": "Unknown", "边界框": [100, 250, 300, 450],
         "observation_id": first_oid, "frame_index": 0},
    ])
    _write_record(second, [
        {"物种": "Unknown", "边界框": [20, 40, 380, 760],
         "observation_id": second_oid, "frame_index": 0},
    ])

    with TestClient(app) as client:
        context_res = client.get(
            f"/api/dino/feedback/observations/{first_oid}/review-image",
            params={"context": "true", "focus": "true"},
        )
        fallback_res = client.get(
            f"/api/dino/feedback/observations/{second_oid}/review-image",
            params={"context": "true", "focus": "true"},
        )
    assert context_res.status_code == 200
    assert fallback_res.status_code == 200

    context_frame = cv2.imdecode(
        np.frombuffer(context_res.content, np.uint8), cv2.IMREAD_COLOR,
    )
    assert context_frame.shape[1] == 400
    assert 220 <= context_frame.shape[0] <= 300
    context_yellow, _ = _color_masks(context_frame)
    _, context_top, _, context_bottom = _outline_bbox(context_yellow)
    assert context_top >= 15
    assert context_frame.shape[0] - 1 - context_bottom >= 15

    fallback_frame = cv2.imdecode(
        np.frombuffer(fallback_res.content, np.uint8), cv2.IMREAD_COLOR,
    )
    assert fallback_frame.shape == (800, 400, 3)
    fallback_yellow, _ = _color_masks(fallback_frame)
    left, top, right, bottom = _outline_bbox(fallback_yellow)
    assert left >= 15 and 400 - 1 - right >= 15
    assert top >= 30 and 800 - 1 - bottom >= 30


def test_review_image_focus_isolated_from_context_and_thumbnail_cache(tmp_path, monkeypatch):
    app = FastAPI()
    app.include_router(router)
    media = tmp_path / "cache-isolation.jpg"
    source = np.full((320, 640, 3), 65, np.uint8)
    source[80:160, 100:180] = 120
    _write_jpeg(media, source)

    oid = make_dinov3_observation_id(media, 0, [.1, .1, .2, .2])
    _write_record(media, [
        {"物种": "Unknown", "边界框": [100, 80, 180, 160],
         "observation_id": oid, "frame_index": 0},
    ])
    from system.backend import media_examples
    original_read = media_examples._read_media_frame
    calls = []

    def counted_read(event):
        calls.append(event)
        return original_read(event)

    monkeypatch.setattr(media_examples, "_read_media_frame", counted_read)

    with TestClient(app) as client:
        def request(**params):
            res = client.get(
                f"/api/dino/feedback/observations/{oid}/review-image",
                params=params,
            )
            assert res.status_code == 200
            assert res.headers["content-type"] == "image/jpeg"
            assert res.headers["cache-control"] == "private, no-store"
            assert res.content.startswith(b"\xff\xd8")
            image = cv2.imdecode(np.frombuffer(res.content, np.uint8), cv2.IMREAD_COLOR)
            return res.content, image

        focused_bytes, focused = request(context="true", focus="true")
        context_bytes, context = request(context="true")
        thumbnail_bytes, thumbnail = request(context="false")
        assert len(calls) == 3

        assert 150 <= focused.shape[0] <= 190
        assert 300 <= focused.shape[1] <= 380
        assert context.shape[:2] == (320, 640)
        assert max(thumbnail.shape[:2]) <= 320
        assert focused.shape != context.shape
        assert focused.shape != thumbnail.shape

        assert request(context="true", focus="false")[0] == context_bytes
        assert request(context="true", focus="true")[0] == focused_bytes
        assert request(context="false", focus="false")[0] == thumbnail_bytes
        assert len(calls) == 3

        placeholder_thumbnail_bytes, placeholder_thumbnail = request(context="false", focus="true")
        assert placeholder_thumbnail.shape == thumbnail.shape
        assert placeholder_thumbnail_bytes == thumbnail_bytes
    assert len(calls) == 3


def test_review_frame_reads_exact_chinese_video_frame_and_edge_target(tmp_path):
    app = FastAPI()
    app.include_router(router)
    root = tmp_path / "中文视频机位"
    root.mkdir()
    media = root / "夜间视频.avi"
    source_frames = [
        np.full((96, 160, 3), (20, 20, 20), np.uint8),
        np.full((96, 160, 3), (240, 30, 30), np.uint8),
        np.full((96, 160, 3), (30, 230, 220), np.uint8),
        np.full((96, 160, 3), (30, 30, 230), np.uint8),
    ]
    _write_video(media, source_frames)
    capture = cv2.VideoCapture(str(media))
    decoded_source = []
    try:
        for _ in source_frames:
            ok, frame = capture.read()
            assert ok and frame is not None
            decoded_source.append(frame)
    finally:
        capture.release()

    oid = make_dinov3_observation_id(media, 0, [.1, .1, .2, .2])
    boxes = [
        {"物种": "Unknown", "边界框": [.86, .72, .99, .98],
         "observation_id": oid, "frame_index": 2, "timestamp": .4},
        {"物种": "赤狐", "边界框": [.1, .1, .25, .3],
         "frame_index": 2, "timestamp": .4},
        {"物种": "家犬", "边界框": [80, 48, 100, 72],
         "frame_index": 2, "timestamp": .4},
        {"物种": "赤狐", "边界框": [.4, .4, .5, .5],
         "frame_index": 1, "timestamp": .4},
        {"物种": "空", "边界框": [.3, .3, .4, .4],
         "frame_index": 2, "timestamp": .4},
        {"物种": "赤狐", "边界框": [.35, .2, .45, .3],
         "frame_index": 2, "timestamp": .4,
         "false_positive": {"level": "high", "exclude": True}},
    ]
    _write_record(media, boxes)

    with TestClient(app) as client:
        res = client.get(f"/api/dino/feedback/observations/{oid}/review-frame")
        assert res.status_code == 200
        payload = res.json()
        assert payload["width"] == 160 and payload["height"] == 96
        decoded = base64.b64decode(payload["image_base64"], validate=True)
        frame = cv2.imdecode(np.frombuffer(decoded, np.uint8), cv2.IMREAD_COLOR)
        assert frame.shape == (96, 160, 3)

        def difference(other):
            return np.mean(np.abs(frame.astype(np.int16) - other.astype(np.int16)))

        assert difference(decoded_source[2]) < 2.0
        assert difference(decoded_source[1]) > 50.0
        assert difference(decoded_source[3]) > 50.0
        expected_boxes = [
            [.86, .72, .99, .98],
            [.1, .1, .25, .3],
            [.5, .5, .625, .75],
        ]
        assert len(payload["boxes"]) == len(expected_boxes)
        for actual, expected in zip(payload["boxes"], expected_boxes):
            assert actual == pytest.approx(expected, abs=1e-9)
