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
