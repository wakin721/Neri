"""Neri1.1 box explanations, crop examples, and local feedback persistence."""
from __future__ import annotations
from system.backend import job_manager

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from system.backend import services, validation_service
from system.backend.models import DetectionItem
from system.detection_db import get_detection, init_db, upsert_detections_bulk
from system.dinov3.observation_support import (
    apply_dinov3_box_feedback,
    explain_dinov3_observation,
    is_dinov3_box_mapping,
    is_dinov3_observation_id,
    make_dinov3_observation_id,
    parse_dinov3_observation_id,
    render_dinov3_observation_example,
    revert_dinov3_feedback_operation,
)


@pytest.fixture(autouse=True)
def contribution_queue(tmp_path, monkeypatch):
    from unittest.mock import Mock
    from system.training.queue import TrainingQueue

    queue = TrainingQueue(
        tmp_path / "training-state", transport=Mock(), debounce_seconds=0,
        privacy_blurrer=lambda image: (image, 0),
    )
    monkeypatch.setattr("system.training.get_queue", lambda: queue)
    # Background model updates have their own integration tests. Do not let
    # them outlive the temporary feedback database in this suite.
    monkeypatch.setattr("system.backend.dinov3_learning.schedule_learning", lambda *_: None)
    yield queue
    queue.stop()


def _candidate(name: str, within: float, ridge: float = 0.5, **extra):
    return {"name": name, "within_score": within, "ridge_score": ridge, **extra}


def _box(
    species: str = "A",
    bbox=(10, 10, 80, 80),
    *,
    accepted: bool = True,
    best: str = "A",
    within: float = 0.8,
    candidates=None,
    **extra,
):
    return {
        "物种": species,
        "置信度": 0.9,
        "边界框": list(bbox),
        "accepted": accepted,
        "best_known_species": best,
        "known_score": 1.5,
        "threshold": 0.5,
        "within_score": within,
        "ridge_score": 0.65,
        "候选项": candidates
        if candidates is not None
        else [_candidate(best, within, best_known_species=best)],
        **extra,
    }


def _write_image(path: Path, shade: int = 40) -> None:
    import cv2

    image = np.zeros((120, 160, 3), dtype=np.uint8)
    image[20:100, 20:140] = (shade, shade, shade)
    ok, encoded = cv2.imencode(path.suffix or ".jpg", image)
    assert ok
    path.write_bytes(encoded.tobytes())


def _write_detection_db(
    directory: Path,
    rows: list[tuple[Path, dict]],
) -> Path:
    db_path = directory / "detections.db"
    init_db(str(db_path))
    upsert_detections_bulk(
        str(db_path),
        [(path.stem, path.name, data) for path, data in rows],
    )
    return db_path


@pytest.fixture(scope="module")
def deployed(tmp_path_factory):
    from system.dinov3.deployment import publish_model
    from system.dinov3.encoder import PREPROCESSING, sha256
    from system.dinov3.model import DinoV3RidgeWithinModel

    root = tmp_path_factory.mktemp("dinov3-box-model")
    rng = np.random.default_rng(20261108)
    dim = 768
    features: list[np.ndarray] = []
    labels: list[str] = []
    cameras: list[str] = []
    sequences: list[str] = []
    for axis, name in enumerate(("A", "B", "C")):
        for index in range(8):
            vector = np.zeros(dim, dtype=np.float64)
            vector[axis] = 1.0
            vector += 0.02 * rng.standard_normal(dim)
            vector /= np.linalg.norm(vector)
            features.append(vector)
            labels.append(name)
            cameras.append(f"cam{index % 4}")
            sequences.append(f"seq-{name}-{index // 2}")

    unknown = rng.standard_normal((8, dim))
    unknown /= np.linalg.norm(unknown, axis=1, keepdims=True)
    calibration_count = len(features) + len(unknown)

    weights = root / "source.pth"
    weights.write_bytes(b"test-only-dinov3-encoder")
    code = root / "source-code"
    (code / "dinov3/hub").mkdir(parents=True)
    (code / "dinov3/hub/backbones.py").write_text("# test-only DINOv3 source", "utf8")
    (code / "LICENSE.md").write_text("test-only license", "utf8")

    with threadpool_limits(limits=1):
        model = DinoV3RidgeWithinModel().fit(
            np.stack(features),
            labels,
            cameras,
            sequences,
            origin=np.zeros(dim),
            transform=np.eye(dim),
            metadata={
                "encoder_sha256": sha256(weights),
                "preprocessing": PREPROCESSING,
            },
        )
        model.calibrate(
            np.r_[np.stack(features), unknown],
            labels + ["U"] * 8,
            ["cal"] * calibration_count,
            [f"cal-{index}" for index in range(calibration_count)],
        )
        manifest = publish_model(
            model,
            root / "joint.neri.json",
            encoder_weights=weights,
            encoder_code=code,
        )
    return manifest


def test_observation_id_round_trip_and_box_recognition(tmp_path):
    image = tmp_path / "a.jpg"
    observation_id = make_dinov3_observation_id(
        image,
        3,
        [1.234, 5.678, 9.1011, 12.1314],
    )
    assert is_dinov3_observation_id(observation_id)
    path, box_index, bbox = parse_dinov3_observation_id(observation_id)
    assert path == image.resolve()
    assert box_index == 3
    assert bbox == [1.23, 5.68, 9.1, 12.13]

    assert not is_dinov3_observation_id("obs-1")
    assert not is_dinov3_observation_id(None)
    with pytest.raises(KeyError):
        parse_dinov3_observation_id("dinov3:not-base64!!")
    with pytest.raises(KeyError):
        parse_dinov3_observation_id("obs-1")

    assert is_dinov3_box_mapping({"ridge_score": 0.4})
    assert is_dinov3_box_mapping({"raw_ridge_score": 0.4})
    assert is_dinov3_box_mapping({"within_score": 0.4})
    assert is_dinov3_box_mapping({"box_known_score": 0.4})
    assert is_dinov3_box_mapping({"sequence_known_score": 0.4})
    assert is_dinov3_box_mapping({"候选项": [{"within_score": 0.4}]})
    assert is_dinov3_box_mapping({"candidates": [{"ridge_score": 0.4}]})
    assert is_dinov3_box_mapping({}, {"sequence_completed": True})
    assert not is_dinov3_box_mapping({"物种": "A"}, {"sequence_completed": False})


def test_detection_normalization_synthesizes_ids_only_for_dinov3_boxes(tmp_path):
    image = tmp_path / "a.jpg"
    image.write_bytes(b"image")
    data = {
        "检测框": [
            {
                "物种": "A",
                "边界框": [10, 10, 80, 80],
                "within_score": 0.8,
                "best_known_species": "A",
                "候选项": [{"name": "A", "within_score": 0.8}],
            }
        ],
        "sequence_completed": True,
    }
    item = DetectionItem(filename=image.name, path=str(image), file_type="image")
    applied = job_manager._apply_detection_data(item, data)
    box = applied.detection_boxes[0]
    assert is_dinov3_observation_id(box["observation_id"])
    assert box["predicted_species"] == "A"
    path, box_index, bbox = parse_dinov3_observation_id(box["observation_id"])
    assert path == image.resolve()
    assert box_index == 0
    assert bbox == [10.0, 10.0, 80.0, 80.0]

    plain_data = {
        "检测框": [{"物种": "A", "边界框": [1, 1, 10, 10], "候选项": []}],
    }
    plain_item = job_manager._apply_detection_data(
        DetectionItem(filename=image.name, path=str(image), file_type="image"),
        plain_data,
    )
    assert "observation_id" not in plain_item.detection_boxes[0]


@dataclass
class _Prediction:
    species: str
    accepted: bool
    best_known_species: str
    known_score: float
    threshold: float
    embedding: np.ndarray
    confidence: float = 0.8
    ridge_score: float = 0.7
    within_score: float = 0.75
    candidates: tuple = ()

    def as_candidate(self, *, detection_confidence=None):
        return {
            "name": self.best_known_species,
            "accepted": self.accepted,
            "known_score": self.known_score,
            "threshold": self.threshold,
            "best_known_species": self.best_known_species,
            "predicted_species": self.best_known_species,
            "ridge_score": self.ridge_score,
            "within_score": self.within_score,
        }


def test_finalize_photo_job_attaches_deterministic_observation_ids(tmp_path):
    from unittest.mock import MagicMock

    from system.dinov3.processor import (
        DinoV3CropCollector,
        DinoV3CropRecord,
        finalize_photo_job,
    )

    image = tmp_path / "IMG_0001.jpg"
    image.write_bytes(b"image-bytes")
    collector = DinoV3CropCollector()
    collector.record_crop(
        DinoV3CropRecord(
            str(image),
            0,
            (10.0, 20.0, 60.0, 70.0),
            0.9,
            np.ones(768, dtype=np.float32) / np.sqrt(768),
        )
    )
    detector = MagicMock()
    detector.dinov3_classifier = MagicMock()
    detector.dinov3_classifier.backend = "dinov3"
    detector._dinov3_collector = collector
    detector.dinov3_classifier.classify_features.return_value = [
        _Prediction("A", True, "A", 1.2, 0.5, np.ones(768, dtype=np.float32))
    ]

    item = DetectionItem(
        filename=image.name,
        path=str(image),
        file_type="image",
        date_taken="2026-11-01 10:00:00",
    )
    updated = finalize_photo_job(detector, [item], tmp_path)
    box = updated[0].detection_data["检测框"][0]
    from system.backend.false_positive_match import _MatchContext
    data = updated[0].detection_data
    context = _MatchContext({image: data})
    ref = context.ref(image, data, 0)
    vector, _ = context.explicit_features(ref)
    np.testing.assert_allclose(vector, np.ones(768) / np.sqrt(768), atol=1e-5)
    assert "fp_features" not in job_manager._apply_detection_data(item, data).detection_data
    moved = {**data, "检测框": [dict(box, 边界框=[11, 22, 66, 77])]}
    context = _MatchContext({image: moved})
    assert context.explicit_features(context.ref(image, moved, 0))[0] is None
    assert box["observation_id"].startswith("dinov3:")
    assert box["候选项"][0]["observation_id"] == box["observation_id"]
    path, box_index, bbox = parse_dinov3_observation_id(box["observation_id"])
    assert path == image.resolve()
    assert box_index == 0
    assert bbox == [10.0, 20.0, 60.0, 70.0]


def _explanation_fixture(deployed, tmp_path):
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    other = media / "b.jpg"
    _write_image(source, 60)
    _write_image(other, 120)

    source_box = _box(
        candidates=[
            _candidate("A", 0.8, best_known_species="A"),
            _candidate("B", 0.6, best_known_species="B"),
        ],
    )
    other_box = _box("A", bbox=(30, 25, 110, 95))
    _write_detection_db(
        media,
        [
            (source, {"检测框": [source_box], "sequence_completed": True}),
            (other, {"检测框": [other_box], "sequence_completed": True}),
        ],
    )
    observation_id = make_dinov3_observation_id(source, 0, source_box["边界框"])
    return media, source, other, observation_id


def test_explain_dinov3_observation_uses_cached_bank_without_encoder(
    deployed,
    tmp_path,
    monkeypatch,
):
    from system.dinov3 import runtime

    monkeypatch.setattr(
        runtime,
        "load_dinov3_model",
        lambda *args, **kwargs: pytest.fail("explanation must not load the ViT encoder"),
    )
    _media, source, other, observation_id = _explanation_fixture(deployed, tmp_path)

    result = explain_dinov3_observation(str(deployed), observation_id)
    assert result["species"] == "A"
    assert result["accepted"] is True
    assert result["best_known_species"] == "A"
    assert result["known_score"] == pytest.approx(1.5)
    assert result["threshold"] == pytest.approx(0.5)
    assert result["rejection"] == {"mode": "ridge_within"}
    assert result["current_example_available"] is True

    nearest = result["nearest_species"]
    assert [item["name"] for item in nearest] == ["A", "B"]
    assert nearest[0]["cosine_score"] == pytest.approx(0.8)
    assert nearest[1]["cosine_score"] == pytest.approx(0.6)
    assert nearest[0]["squared_distance"] == pytest.approx(0.4)
    assert nearest[1]["squared_distance"] == pytest.approx(0.8)
    assert all(item["source"] == "base" for item in nearest)

    projection = result["projection"]
    assert projection["method"] == "nearest_two_species_axis"
    assert projection["species"] == ["A", "B"]
    prototype_points = [point for point in projection["points"] if point["kind"] == "prototype"]
    current_points = [point for point in projection["points"] if point["kind"] == "current"]
    assert len(prototype_points) == 2
    assert len(current_points) == 1
    assert prototype_points[0]["y"] == pytest.approx(0.0, abs=1e-6)
    assert prototype_points[1]["y"] == pytest.approx(0.0, abs=1e-6)
    assert abs(current_points[0]["y"]) > 1e-4

    example = result["nearest_example"]
    assert example is not None
    assert example["kind"] == "observation"
    assert example["species"] == "A"
    example_path, example_index, _bbox = parse_dinov3_observation_id(example["observation_id"])
    assert example_path == other.resolve()
    assert example_index == 0


def test_explain_locates_legacy_boxes_without_observation_id(deployed, tmp_path):
    """Existing detections.db rows predate ids; bbox/index fallback must work."""
    media = tmp_path / "media"
    media.mkdir()
    source = media / "legacy.jpg"
    _write_image(source, 90)
    raw_box = _box(
        "B",
        bbox=(12, 14, 90, 100),
        best="B",
        candidates=[_candidate("B", 0.7, best_known_species="B")],
    )
    _write_detection_db(
        media,
        [(source, {"检测框": [raw_box], "sequence_completed": True})],
    )
    observation_id = make_dinov3_observation_id(source, 0, [12, 14, 90, 100])

    result = explain_dinov3_observation(str(deployed), observation_id)
    assert result["nearest_species"][0]["name"] == "B"
    assert result["current_example_available"] is True


def test_render_dinov3_observation_example_uses_id_and_bbox_fallback(deployed, tmp_path):
    media, source, _other, observation_id = _explanation_fixture(deployed, tmp_path)

    with_bbox = render_dinov3_observation_example(observation_id)
    assert with_bbox.startswith(b"\xff\xd8")
    assert with_bbox.endswith(b"\xff\xd9")

    without_bbox = make_dinov3_observation_id(source, 0)
    from_db = render_dinov3_observation_example(without_bbox)
    assert from_db.startswith(b"\xff\xd8")
    assert from_db.endswith(b"\xff\xd9")


def _feedback_request(
    deployed,
    source: Path,
    observation_id: str,
    action: str,
    *,
    species_name: str | None = None,
    bbox: list[float] | None = None,
    previous_bbox: list[float] | None = None,
    operation_id: str = "op-1",
):
    return SimpleNamespace(
        input_path=str(source.parent),
        file_path=str(source),
        classification_model_path=str(deployed),
        observation_id=observation_id,
        action=action,
        species_name=species_name,
        bbox=bbox,
        previous_bbox=previous_bbox,
        feedback_operation_id=operation_id,
    )


@pytest.mark.parametrize("joint", [True, False], ids=["tgef", "plain-detector"])
def test_saved_box_without_model_can_be_edited_relabelled_and_undone(tmp_path, monkeypatch, joint):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from system.backend import dinov3_learning as learning
    from system.backend.dino_feedback_api import dino_feedback_router

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))

    def forbidden(*args, **kwargs):
        pytest.fail("an offline edit must not load or train a model")

    for method in ("_load_model", "stage_feedback", "schedule_learning", "revert_staged_feedback"):
        monkeypatch.setattr(learning, method, forbidden)
    media = tmp_path / "media"
    media.mkdir()
    image = media / "animal.jpg"
    _write_image(image)
    box = {"物种": "中亚兔", "边界框": [10, 10, 80, 80], "置信度": .9}
    if joint:
        box["候选项"] = [{"name": "中亚兔", "known_score": 1.4, "inference_recipe": "tgef"}]
    db = _write_detection_db(media, [(image, {
        "物种名称": "中亚兔", "物种数量": "1", "检测框": [box],
    })])
    saved = services.preview_media_item(str(image), str(media))
    target = saved.detection_boxes[0]
    oid = target["observation_id" if joint else "edit_id"]
    assert oid.startswith("dinov3:" if joint else "box:")
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as client:
        def edit(action, **extra):
            response = client.post("/api/dino/feedback/box", json=dict(
                input_path=str(media), file_path=str(image), action=action,
                observation_id=oid, feedback_operation_id=action, **extra,
            ))
            assert response.status_code == 200, response.text
            return response.json()["item"]["detection_boxes"][0]

        moved = [18, 12, 89, 96]
        assert edit("geometry", bbox=moved, previous_bbox=box["边界框"])["bbox"] == moved
        assert edit("update", species_name="赤狐", classification_model_path="  ")["species"] == "赤狐"
        assert get_detection(str(db), image.stem)["检测框"][0]["learning_eligible"] is False
        assert edit("empty", classification_model_path=None)["species"] == "空"
        assert edit("restore", previous_bbox=moved)["species"] == "赤狐"
        for action, expected in [
            ("restore", "空"), ("empty", "赤狐"), ("update", "中亚兔"), ("geometry", "中亚兔"),
        ]:
            response = client.post("/api/dino/feedback/revert", json={"feedback_operation_id": action})
            assert response.status_code == 200, response.text
            assert response.json()["item"]["detection_boxes"][0]["species"] == expected
        reloaded = services.preview_media_item(str(image), str(media))
        assert reloaded.detection_boxes[0]["bbox"] == box["边界框"]
        assert reloaded.detection_data["物种名称"] == "中亚兔"
        assert client.get(f"/api/dino/feedback/observations/{oid}/explain").status_code == 422
        assert client.post("/api/dino/learning/status", json={}).status_code == 422


def test_dinov3_box_feedback_journals_and_reverts(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    _write_image(source)
    raw_box = _box("A", candidates=[_candidate("A", 0.8, best_known_species="A")])
    db_path = _write_detection_db(
        media,
        [(source, {"检测框": [raw_box], "sequence_completed": True})],
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])

    result = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "update",
            species_name="B",
            operation_id="op-update",
        )
    )
    box = result["item"].detection_data["检测框"][0]
    assert box["物种"] == "B"
    assert box["feedback_status"] == "confirmed"
    assert box["候选项"][0]["name"] == "B"
    assert box["候选项"][0]["observation_id"] == observation_id
    assert result["affected_species"] == []
    assert result["registry_id"] is None

    persisted = get_detection(str(db_path), source.stem)
    assert persisted["检测框"][0]["物种"] == "B"
    journal = tmp_path / "state" / "dinov3_feedback_journal.sqlite3"
    assert journal.is_file()
    with sqlite3.connect(str(journal)) as conn:
        rows = conn.execute(
            "SELECT operation_id, observation_id FROM feedback_ecological_operations"
        ).fetchall()
    assert rows == [("op-update", observation_id)]

    revert = revert_dinov3_feedback_operation(
        SimpleNamespace(feedback_operation_id="op-update")
    )
    assert revert["operation_id"] == "op-update"
    assert revert["affected_species"] == []
    assert isinstance(revert["item"], DetectionItem)
    assert revert["item"].detection_data["检测框"][0]["边界框"] == [10, 10, 80, 80]
    restored = get_detection(str(db_path), source.stem)
    assert restored["检测框"][0]["物种"] == "A"
    assert "feedback_status" not in restored["检测框"][0]
    with sqlite3.connect(str(journal)) as conn:
        assert conn.execute(
            "SELECT COUNT(*) FROM feedback_ecological_operations"
        ).fetchone()[0] == 0


def test_dinov3_box_geometry_save_reload_undo_preserves_identity_evidence_and_count(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    _write_image(source)
    raw_box = _box(
        "A",
        bbox=(10, 20, 80, 90),
        candidates=[
            _candidate("A", 0.8, best_known_species="A"),
            _candidate("B", 0.6, best_known_species="B"),
        ],
    )
    original_candidates = deepcopy(raw_box["候选项"])
    other_box = _box("B", bbox=(90, 20, 150, 90), best="B")
    annotation = {
        "source": "human",
        "species": "A,B",
        "count": "1,1",
        "operation_id": "human-count",
    }
    db_path = _write_detection_db(
        media,
        [
            (
                source,
                {
                    "检测框": [raw_box, other_box],
                    "物种名称": "A,B",
                    "物种数量": "1,1",
                    "最低置信度": "人工校验",
                    "image_annotation": deepcopy(annotation),
                    "sequence_completed": True,
                },
            )
        ],
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])

    result = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "geometry",
            bbox=[15, 18, 95, 105],
            previous_bbox=[10, 20, 80, 90],
            operation_id="op-geometry",
        )
    )
    box = result["item"].detection_data["检测框"][0]
    assert box["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert box["observation_id"] == observation_id
    assert box["物种"] == "A"
    assert box["置信度"] == 0.9
    assert box["候选项"] == original_candidates
    assert "feedback_status" not in box
    assert "learning_eligible" not in box
    assert "label_source" not in box
    assert result["item"].detection_boxes[0]["bbox"] == [15.0, 18.0, 95.0, 105.0]
    assert result["item"].detection_boxes[0]["observation_id"] == observation_id
    assert result["item"].detection_boxes[1]["bbox"] == [90.0, 20.0, 150.0, 90.0]
    assert result["item"].detection_data["物种名称"] == "A,B"
    assert result["item"].detection_data["物种数量"] == "1,1"
    assert result["item"].detection_data["image_annotation"] == annotation
    assert get_detection(str(db_path), source.stem)["检测框"][0]["边界框"] == [
        15.0,
        18.0,
        95.0,
        105.0,
    ]

    with pytest.raises(ValueError, match="stale"):
        apply_dinov3_box_feedback(
            _feedback_request(
                deployed,
                source,
                observation_id,
                "geometry",
                bbox=[16, 18, 95, 105],
                previous_bbox=[10, 20, 80, 90],
                operation_id="op-stale",
            )
        )
    assert get_detection(str(db_path), source.stem)["检测框"][0]["边界框"] == [
        15.0,
        18.0,
        95.0,
        105.0,
    ]

    reverted = revert_dinov3_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(deployed),
            feedback_operation_id="op-geometry",
        )
    )
    assert reverted["operation_id"] == "op-geometry"
    assert reverted["affected_species"] == []
    restored_box = reverted["item"].detection_data["检测框"][0]
    assert restored_box["边界框"] == [10, 20, 80, 90]
    assert restored_box["observation_id"] == observation_id
    assert restored_box["物种"] == "A"
    assert restored_box["候选项"] == original_candidates
    assert reverted["item"].detection_data["image_annotation"] == annotation
    assert reverted["item"].detection_data["物种数量"] == "1,1"


def test_dinov3_box_geometry_supports_normalized_coordinates(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "normalized.jpg"
    _write_image(source)
    raw_box = _box("A", bbox=(0.1, 0.2, 0.6, 0.7), candidates=[])
    _write_detection_db(
        media,
        [(source, {"检测框": [raw_box], "sequence_completed": True})],
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])

    result = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "geometry",
            bbox=[0.15, 0.25, 0.75, 0.85],
            previous_bbox=[0.1, 0.2, 0.6, 0.7],
            operation_id="normalized-geometry",
        )
    )
    assert result["item"].detection_data["检测框"][0]["边界框"] == [
        0.15,
        0.25,
        0.75,
        0.85,
    ]
    assert result["item"].detection_boxes[0]["bbox"] == [0.15, 0.25, 0.75, 0.85]
    assert result["item"].detection_boxes[0]["observation_id"] == observation_id

    with pytest.raises(ValueError, match="bounds"):
        apply_dinov3_box_feedback(
            _feedback_request(
                deployed,
                source,
                observation_id,
                "geometry",
                bbox=[0.15, 0.25, 1.2, 0.85],
                previous_bbox=[0.15, 0.25, 0.75, 0.85],
                operation_id="normalized-oob",
            )
        )


@pytest.mark.parametrize(
    ("bbox", "previous_bbox", "match"),
    [
        (None, [10, 20, 80, 90], "bbox"),
        ([15, 18, 95, 105], None, "previous_bbox"),
        ([15, 18, 95], [10, 20, 80, 90], "bbox"),
        ([15, float("nan"), 95, 105], [10, 20, 80, 90], "non-finite"),
        ([15, 18, float("inf"), 105], [10, 20, 80, 90], "non-finite"),
        ([10, 18, 10, 105], [10, 20, 80, 90], "degenerate"),
        ([15, 18, 95, 105], [10, 20, 10, 90], "previous_bbox.*degenerate"),
        ([15, 18, 95, 105], [10, float("nan"), 80, 90], "previous_bbox.*non-finite"),
        ([15, 18, 161, 105], [10, 20, 80, 90], "bounds"),
        ([-1, 18, 95, 105], [10, 20, 80, 90], "bounds"),
        ([0.1, 0.1, 0.5, 0.5], [10, 20, 80, 90], "same pixel coordinate"),
        ([15, 18, 95, 105], [11, 20, 80, 90], "stale"),
        ([15, 18, 95, 105], [0.1, 0.2, 0.6, 0.7], "same pixel coordinate"),
    ],
)
def test_dinov3_box_geometry_rejects_invalid_or_stale_requests(
    deployed,
    tmp_path,
    monkeypatch,
    bbox,
    previous_bbox,
    match,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    _write_image(source)
    raw_box = _box("A", bbox=(10, 20, 80, 90))
    db_path = _write_detection_db(
        media,
        [(source, {"检测框": [raw_box], "sequence_completed": True})],
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])

    with pytest.raises(ValueError, match=match):
        apply_dinov3_box_feedback(
            _feedback_request(
                deployed,
                source,
                observation_id,
                "geometry",
                bbox=bbox,
                previous_bbox=previous_bbox,
                operation_id="invalid-geometry",
            )
        )
    assert get_detection(str(db_path), source.stem)["检测框"][0]["边界框"] == [
        10,
        20,
        80,
        90,
    ]
    journal = tmp_path / "state" / "dinov3_feedback_journal.sqlite3"
    if journal.exists():
        with sqlite3.connect(str(journal)) as conn:
            assert conn.execute(
                "SELECT COUNT(*) FROM feedback_ecological_operations"
            ).fetchone()[0] == 0


def test_dinov3_box_geometry_rejects_mismatched_observation_id(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    _write_image(source)
    raw_box = _box("A", bbox=(10, 20, 80, 90))
    second_box = _box("B", bbox=(90, 20, 150, 90), best="B")
    _write_detection_db(
        media,
        [(source, {"检测框": [raw_box, second_box], "sequence_completed": True})],
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])
    different_id = make_dinov3_observation_id(source, 0, second_box["边界框"])
    with pytest.raises(ValueError, match="observation_id"):
        apply_dinov3_box_feedback(
            _feedback_request(
                deployed,
                source,
                different_id,
                "geometry",
                bbox=[15, 18, 95, 105],
                previous_bbox=[10, 20, 80, 90],
                operation_id="wrong-observation",
            )
        )
    assert observation_id != different_id


def test_dinov3_observation_id_equivalence_checks_path_index_and_bbox(tmp_path):
    from system.dinov3.observation_support import _same_dinov3_observation_id

    media = tmp_path / "openai.codex"
    media.mkdir()
    source = media / "photo.jpg"
    variant = tmp_path / "OpenAI.Codex" / "photo.jpg"
    original = make_dinov3_observation_id(source, 1, [10, 20, 80, 90])
    equivalent = make_dinov3_observation_id(variant, 1, [10.0, 20.0, 80.0, 90.0])
    assert original != equivalent
    assert _same_dinov3_observation_id(original, equivalent)
    assert not _same_dinov3_observation_id(
        original,
        make_dinov3_observation_id(variant, 2, [10, 20, 80, 90]),
    )
    assert not _same_dinov3_observation_id(
        original,
        make_dinov3_observation_id(variant, 1, [11, 20, 80, 90]),
    )
    other = tmp_path / "other" / "photo.jpg"
    assert not _same_dinov3_observation_id(
        original,
        make_dinov3_observation_id(other, 1, [10, 20, 80, 90]),
    )


def test_dinov3_box_geometry_matches_equivalent_path_case_for_legacy_tgef(
    tmp_path,
    monkeypatch,
):
    from system.backend.dino_feedback_api import (
        DinoV3BoxFeedbackRequest,
        dino_feedback_router,
    )
    from system.backend.models import ValidationMarkRequest

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "openai.codex"
    media.mkdir()
    source = media / "photo.jpg"
    _write_image(source)
    _write_detection_db(
        media,
        [
            (
                source,
                {
                    "物种名称": "中亚兔",
                    "物种数量": "1",
                    "最低置信度": "人工校验",
                    "sequence_completed": True,
                    "检测框": [
                        _box("赤狐", best="赤狐", inference_recipe="tgef"),
                        _box(
                            "空",
                            best="中亚兔",
                            bbox=(90, 10, 120, 80),
                            inference_recipe="tgef",
                            feedback_status="confirmed",
                            label_source="box_annotation",
                        ),
                    ],
                },
            )
        ],
    )
    manifest = tmp_path / "fixed.neri.json"
    manifest.write_text(
        json.dumps(
            dict(backend="dinov3", head_type="tgef", inference_recipe="tgef")
        ),
        encoding="utf-8",
    )
    resolved = source.resolve()
    variant = resolved.parent.parent / resolved.parent.name.swapcase() / resolved.name
    request_id = make_dinov3_observation_id(variant, 0, [10, 10, 80, 80])
    resolved_id = make_dinov3_observation_id(resolved, 0, [10, 10, 80, 80])
    assert request_id != resolved_id

    routes = {route.path: route.endpoint for route in dino_feedback_router().routes}
    moved = routes["/api/dino/feedback/box"](
        DinoV3BoxFeedbackRequest(
            input_path=str(media),
            file_path=str(source),
            classification_model_path=str(manifest),
            observation_id=request_id,
            action="geometry",
            bbox=[15, 18, 95, 105],
            previous_bbox=[10, 10, 80, 80],
            feedback_operation_id="legacy-tgef-geometry",
        )
    )
    box = moved["item"].detection_data["检测框"][0]
    assert box["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert box["物种"] == "中亚兔"
    assert box["候选项"][0]["name"] == "赤狐"
    assert box["observation_id"] == request_id
    assert box["image_annotation_original"]["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert moved["item"].detection_data["image_annotation"]["count"] == "1"

    unverified = services.mark_validation_item(
        ValidationMarkRequest(
            input_path=str(media),
            file_path=str(source),
            classification_model_path=str(manifest),
            action="unverified",
            feedback_operation_id="legacy-tgef-unverify",
        )
    )
    restored_box = unverified.detection_data["检测框"][0]
    assert restored_box["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert restored_box["物种"] == "赤狐"
    assert "image_annotation" not in unverified.detection_data


def test_dinov3_box_geometry_position_survives_whole_image_unverified(
    deployed,
    tmp_path,
    monkeypatch,
):
    from system.backend.models import ValidationMarkRequest

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    _write_image(source)
    raw_box = _box("A", bbox=(10, 20, 80, 90))
    _write_detection_db(
        media,
        [
            (
                source,
                {
                    "检测框": [raw_box],
                    "物种名称": "A",
                    "物种数量": "1",
                    "sequence_completed": True,
                },
            )
        ],
    )
    marked = services.mark_validation_item(
        ValidationMarkRequest(
            input_path=str(media),
            file_path=str(source),
            classification_model_path=str(deployed),
            action="update",
            species_name="B",
            species_count="1",
            feedback_operation_id="whole-image-label",
        )
    )
    box = marked.detection_data["检测框"][0]
    assert box["image_annotation_original"]["边界框"] == [10, 20, 80, 90]

    moved = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            marked.detection_boxes[0]["observation_id"],
            "geometry",
            bbox=[15, 18, 95, 105],
            previous_bbox=[10, 20, 80, 90],
            operation_id="move-whole-image-box",
        )
    )
    moved_box = moved["item"].detection_data["检测框"][0]
    assert moved_box["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert moved_box["image_annotation_original"]["边界框"] == [
        15.0,
        18.0,
        95.0,
        105.0,
    ]

    unverified = services.mark_validation_item(
        ValidationMarkRequest(
            input_path=str(media),
            file_path=str(source),
            classification_model_path=str(deployed),
            action="unverified",
            feedback_operation_id="whole-image-unverified",
        )
    )
    restored_box = unverified.detection_data["检测框"][0]
    assert restored_box["边界框"] == [15.0, 18.0, 95.0, 105.0]
    assert restored_box["物种"] == "A"
    assert "image_annotation" not in unverified.detection_data


def test_dinov3_box_geometry_updates_only_matching_video_frame(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "clip.mp4"
    source.write_bytes(b"not-a-real-video")
    boxes = [
        _box("A", bbox=(10, 20, 100, 90), frame_index=0, timestamp=0.0),
        _box("A", bbox=(50, 30, 140, 100), frame_index=12, timestamp=0.48),
    ]
    db_path = _write_detection_db(
        media,
        [
            (
                source,
                {
                    "width": 1920,
                    "height": 1080,
                    "检测框": boxes,
                    "物种名称": "A",
                    "物种数量": "1",
                    "sequence_completed": True,
                },
            )
        ],
    )
    observation_id = make_dinov3_observation_id(source, 1, boxes[1]["边界框"])

    result = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "geometry",
            bbox=[60, 40, 200, 220],
            previous_bbox=[50, 30, 140, 100],
            operation_id="video-geometry",
        )
    )
    item = result["item"]
    assert item.detection_data["检测框"][0]["边界框"] == [10, 20, 100, 90]
    moved = item.detection_data["检测框"][1]
    assert moved["边界框"] == [60.0, 40.0, 200.0, 220.0]
    assert moved["frame_index"] == 12
    assert moved["timestamp"] == 0.48
    assert item.detection_boxes[1]["frame_index"] == 12
    assert item.detection_boxes[1]["bbox"] == [60.0, 40.0, 200.0, 220.0]
    assert get_detection(str(db_path), source.stem)["检测框"][0]["边界框"] == [
        10,
        20,
        100,
        90,
    ]

    with pytest.raises(ValueError, match="bounds"):
        apply_dinov3_box_feedback(
            _feedback_request(
                deployed,
                source,
                observation_id,
                "geometry",
                bbox=[60, 40, 1921, 220],
                previous_bbox=[60, 40, 200, 220],
                operation_id="video-oob",
            )
        )

    reverted = revert_dinov3_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(deployed),
            feedback_operation_id="video-geometry",
        )
    )
    assert reverted["item"].detection_data["检测框"][0]["边界框"] == [10, 20, 100, 90]
    assert reverted["item"].detection_data["检测框"][1]["边界框"] == [50, 30, 140, 100]
    assert reverted["item"].detection_data["检测框"][1]["frame_index"] == 12


def test_dinov3_video_box_species_feedback_persists_and_stages_learning(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "clip.mp4"
    source.write_bytes(b"not-a-real-video")
    raw_box = _box("A", bbox=(10, 20, 100, 90), frame_index=12, timestamp=0.48)
    db_path = _write_detection_db(
        media,
        [(source, {
            "width": 1920,
            "height": 1080,
            "检测框": [raw_box],
            "物种名称": "A",
            "物种数量": "1",
            "sequence_completed": True,
        })],
    )
    stage = []
    monkeypatch.setattr(
        "system.backend.video_learning.stage_review",
        lambda *args, **kwargs: stage.append(args),
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])

    result = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "update",
            species_name="B",
            operation_id="video-update",
        )
    )

    assert result["item"].detection_boxes[0]["species"] == "B"
    assert len(stage) == 1
    persisted = get_detection(str(db_path), source.stem)["检测框"][0]
    assert persisted["物种"] == "B"
    assert persisted["learning_eligible"] is True

    reverted = revert_dinov3_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(deployed),
            feedback_operation_id="video-update",
        )
    )
    assert reverted["item"].detection_boxes[0]["species"] == "A"
    assert get_detection(str(db_path), source.stem)["检测框"][0]["物种"] == "A"


def test_dinov3_box_geometry_http_endpoints_pass_through(
    deployed,
    tmp_path,
    monkeypatch,
):
    from fastapi import HTTPException

    from system.backend.dino_feedback_api import (
        DinoV3BoxFeedbackRequest,
        DinoV3FeedbackRevertRequest,
        dino_feedback_router,
    )

    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    _write_image(source)
    raw_box = _box("A", bbox=(10, 20, 80, 90))
    _write_detection_db(
        media,
        [(source, {"检测框": [raw_box], "sequence_completed": True})],
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])
    routes = {route.path: route.endpoint for route in dino_feedback_router().routes}

    result = routes["/api/dino/feedback/box"](
        DinoV3BoxFeedbackRequest(
            input_path=str(media),
            file_path=str(source),
            classification_model_path=str(deployed),
            observation_id=observation_id,
            action="geometry",
            bbox=[15, 18, 95, 105],
            previous_bbox=[10, 20, 80, 90],
            feedback_operation_id="http-geometry",
        )
    )
    assert result["item"].detection_data["检测框"][0]["边界框"] == [
        15.0,
        18.0,
        95.0,
        105.0,
    ]

    with pytest.raises(HTTPException) as error:
        routes["/api/dino/feedback/box"](
            DinoV3BoxFeedbackRequest(
                input_path=str(media),
                file_path=str(source),
                classification_model_path=str(deployed),
                observation_id=observation_id,
                action="geometry",
                bbox=[15, 18, 15, 105],
                previous_bbox=[15, 18, 95, 105],
                feedback_operation_id="http-invalid",
            )
        )
    assert error.value.status_code == 400

    reverted = routes["/api/dino/feedback/revert"](
        DinoV3FeedbackRevertRequest(
            classification_model_path=str(deployed),
            feedback_operation_id="http-geometry",
        )
    )
    assert reverted["operation_id"] == "http-geometry"
    assert reverted["affected_species"] == []
    assert reverted["item"].detection_data["检测框"][0]["边界框"] == [10, 20, 80, 90]


def test_dinov3_box_feedback_empty_correct_and_unverified(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    _write_image(source)
    raw_box = _box(
        "Unknown",
        accepted=False,
        best="A",
        candidates=[_candidate("Unknown", 0.2, best_known_species="A")],
    )
    _write_detection_db(
        media,
        [(source, {"检测框": [raw_box], "sequence_completed": True})],
    )
    observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])

    empty = apply_dinov3_box_feedback(
        _feedback_request(deployed, source, observation_id, "empty", operation_id="op-empty")
    )
    assert empty["item"].detection_data["检测框"][0]["物种"] == "空"

    correct = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "correct",
            operation_id="op-correct",
        )
    )
    corrected_box = correct["item"].detection_data["检测框"][0]
    assert corrected_box["物种"] == "A"
    assert corrected_box["feedback_status"] == "confirmed"
    assert corrected_box["候选项"][0]["name"] == "A"

    unverified = apply_dinov3_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "unverified",
            operation_id="op-unverified",
        )
    )
    assert "feedback_status" not in unverified["item"].detection_data["检测框"][0]


def _empty_feedback_photo(tmp_path, monkeypatch, box_count=1):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "false-positive.jpg"
    _write_image(source)
    boxes = [_box("A", bbox=(10 + index, 10, 80, 80)) for index in range(box_count)]
    _write_detection_db(media, [(source, {"检测框": boxes, "sequence_completed": True})])
    ids = [make_dinov3_observation_id(source, index, box["边界框"])
           for index, box in enumerate(boxes)]
    return source, ids


@pytest.mark.parametrize("enabled", [False, True])
def test_empty_box_feedback_uploads_only_after_all_boxes_confirmed(
    deployed, tmp_path, monkeypatch, contribution_queue, enabled,
):
    from system.training.policy import AGREEMENT_VERSION

    queue = contribution_queue
    queue.set_consent(AGREEMENT_VERSION, enabled)
    source, ids = _empty_feedback_photo(tmp_path, monkeypatch, box_count=2)
    original = source.read_bytes()
    for index, observation_id in enumerate(ids):
        apply_dinov3_box_feedback(_feedback_request(
            deployed, source, observation_id, "empty", operation_id=f"empty-{index}",
        ))
        assert queue.status()["stats"]["pending"] == int(enabled and index == 1)

    assert queue.process_once() is enabled
    if enabled:
        queue.transport.upload.assert_called_once()
        package = json.loads(queue.transport.upload.call_args.args[2])
        assert package["species"] == ["空照片"]
        assert package["confirmed_empty"] is True
        assert package["model_predictions"] == []
        assert not package["yolo_labels"]["空照片"].strip()
    else:
        queue.transport.upload.assert_not_called()
    assert source.read_bytes() == original


@pytest.mark.parametrize("withdrawal", ["undo", "unverified", "update"])
@pytest.mark.parametrize("uploaded", [False, True])
def test_empty_box_feedback_withdraws_pending_or_uploaded_contribution(
    deployed, tmp_path, monkeypatch, contribution_queue, withdrawal, uploaded,
):
    from system.training.policy import AGREEMENT_VERSION

    queue = contribution_queue
    queue.set_consent(AGREEMENT_VERSION, True)
    source, ids = _empty_feedback_photo(tmp_path, monkeypatch)
    apply_dinov3_box_feedback(_feedback_request(
        deployed, source, ids[0], "empty", operation_id="empty",
    ))
    assert queue.status()["stats"]["pending"] == 1
    if uploaded:
        assert queue.process_once()
    if withdrawal == "undo":
        revert_dinov3_feedback_operation(SimpleNamespace(feedback_operation_id="empty"))
    else:
        apply_dinov3_box_feedback(_feedback_request(
            deployed, source, ids[0], withdrawal, species_name="A", operation_id="withdraw",
        ))
    assert queue.process_once() is uploaded
    assert queue.status()["stats"]["pending"] == 0
    assert queue.transport.upload.call_count == int(uploaded)
    assert queue.transport.delete.call_count == int(uploaded)


def test_failed_empty_feedback_save_does_not_enqueue(
    deployed, tmp_path, monkeypatch, contribution_queue,
):
    from system.training.policy import AGREEMENT_VERSION

    contribution_queue.set_consent(AGREEMENT_VERSION, True)
    source, ids = _empty_feedback_photo(tmp_path, monkeypatch)

    def fail_save(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(validation_service, "_persist_validation_update", fail_save)
    with pytest.raises(OSError, match="disk full"):
        apply_dinov3_box_feedback(_feedback_request(deployed, source, ids[0], "empty"))
    assert contribution_queue.status()["stats"]["pending"] == 0


def test_dinov3_box_feedback_rejects_foreign_observation_id(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    media = tmp_path / "media"
    media.mkdir()
    source = media / "a.jpg"
    foreign = media / "foreign.jpg"
    _write_image(source)
    _write_image(foreign)
    raw_box = _box()
    _write_detection_db(
        media,
        [(source, {"检测框": [raw_box], "sequence_completed": True})],
    )
    foreign_id = make_dinov3_observation_id(foreign, 0, raw_box["边界框"])
    with pytest.raises(ValueError, match="selected file"):
        apply_dinov3_box_feedback(
            _feedback_request(deployed, source, foreign_id, "update", species_name="B")
        )

    with pytest.raises(ValueError, match="species_name"):
        observation_id = make_dinov3_observation_id(source, 0, raw_box["边界框"])
        apply_dinov3_box_feedback(
            _feedback_request(deployed, source, observation_id, "update")
        )

    with pytest.raises(ValueError, match="Unsupported"):
        apply_dinov3_box_feedback(
            _feedback_request(
                deployed,
                source,
                observation_id,
                "not-an-action",
            )
        )


def test_dino_feedback_entrypoints_delegate_for_joint_models(
    deployed,
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    _media, source, _other, observation_id = _explanation_fixture(deployed, tmp_path)

    from system.backend import dino_feedback_service

    explanation = dino_feedback_service.explain_feedback_observation(
        str(deployed),
        observation_id,
    )
    assert explanation["rejection"] == {"mode": "ridge_within"}
    assert explanation["nearest_species"][0]["name"] == "A"

    image = dino_feedback_service.render_feedback_observation_example(
        str(deployed),
        observation_id,
    )
    assert image.startswith(b"\xff\xd8")

    result = dino_feedback_service.apply_box_feedback(
        _feedback_request(
            deployed,
            source,
            observation_id,
            "update",
            species_name="C",
            operation_id="op-delegate",
        )
    )
    assert result["item"].detection_data["检测框"][0]["物种"] == "C"
    assert result["affected_species"] == []

    reverted = dino_feedback_service.revert_feedback_operation(
        SimpleNamespace(
            classification_model_path=str(deployed),
            feedback_operation_id="op-delegate",
        )
    )
    assert reverted["operation_id"] == "op-delegate"
    assert reverted["affected_species"] == []
    assert isinstance(reverted["item"], DetectionItem)
    assert reverted["item"].detection_data["检测框"][0]["物种"] == "A"
