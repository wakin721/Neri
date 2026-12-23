"""Tests for centered-cosine similar rejection search and atomic multi-cluster/noise review."""
from __future__ import annotations

import base64
from concurrent.futures import ThreadPoolExecutor
import threading
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import numpy as np
import pytest

from system.backend import cluster_review, dinov3_learning, rejection_search
from system.backend.dino_feedback_api import dino_feedback_router
from system.detection_db import get_db_path
from system.dinov3.observation_support import make_dinov3_observation_id
from system.dinov3.rejection_clustering import failed_rejections


def _encode_int8(vec: np.ndarray) -> str:
    scale = float(np.max(np.abs(vec)))
    codes = np.rint(vec / max(scale, 1e-12) * 127.0).astype(np.int8)
    return base64.b64encode(codes.tobytes()).decode("ascii")


def _write_camera_db(folder: Path, items: list[tuple[str, list[dict], dict[str, dict]]]) -> list[str]:
    folder.mkdir(parents=True, exist_ok=True)
    db_path = Path(get_db_path(str(folder)))
    obs_ids: list[str] = []
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS detections("
            "base_name TEXT PRIMARY KEY, image_filename TEXT, detection_json TEXT, updated_at TEXT)"
        )
        conn.execute(
            "CREATE TABLE IF NOT EXISTS validation("
            "image_filename TEXT PRIMARY KEY, is_validated INTEGER, validated_at TEXT)"
        )
        for filename, boxes, fp_features in items:
            img_path = folder / filename
            img_path.write_bytes(b"fake-jpg")
            for idx, box in enumerate(boxes):
                oid = make_dinov3_observation_id(img_path, idx, box["边界框"])
                box["observation_id"] = oid
                obs_ids.append(oid)
            payload = {
                "物种名称": "Unknown",
                "物种数量": str(len(boxes)),
                "最低置信度": "0.400",
                "检测框": boxes,
                "fp_features": fp_features,
                "sequence_completed": True,
                "sequence_pending": False,
                "sequence_status": "complete",
            }
            conn.execute(
                "INSERT INTO detections(base_name, image_filename, detection_json, updated_at) VALUES(?,?,?,?)",
                (img_path.stem, img_path.name, json.dumps(payload, ensure_ascii=False), "2026-12-21T00:00:00Z"),
            )
            conn.execute(
                "INSERT INTO validation(image_filename, is_validated, validated_at) VALUES(?,?,?)",
                (img_path.name, 0, None),
            )
    return obs_ids


def _make_box(
    bbox: list[float],
    cluster_num: int,
    *,
    is_noise: bool = False,
    pred: str = "鹅喉羚",
    model_fingerprint: str = "fp-test",
) -> dict:
    return {
        "物种": "Unknown",
        "置信度": 0.42,
        "accepted": False,
        "best_known_species": pred,
        "边界框": bbox,
        "sequence_pending": False,
        "rejection_cluster": {
            "cluster_id": f"run1:{'noise' if is_noise else cluster_num}",
            "candidate_number": 0 if is_noise else cluster_num,
            "is_noise": is_noise,
            "status": "noise" if is_noise else "clustered",
            "density_verified": not is_noise,
            "model_fingerprint": model_fingerprint,
            "run_id": "run1",
        },
    }


def _make_unclustered_box(bbox: list[float]) -> dict:
    return {
        "物种": "Unknown",
        "置信度": 0.42,
        "accepted": False,
        "边界框": bbox,
        "sequence_pending": False,
    }


def _write_model_manifest(
    folder: Path,
    filename: str,
    *,
    encoder_sha256: str,
    checkpoint_sha256: str,
    encoder_backend: str = "pytorch",
    encoder_litert_sha256: str | None = None,
) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    payload = {
        "backend": "dinov3",
        "encoder_backend": encoder_backend,
        "encoder_sha256": encoder_sha256,
        "checkpoint_sha256": checkpoint_sha256,
    }
    if encoder_litert_sha256:
        payload["encoder_litert_sha256"] = encoder_litert_sha256
    path = folder / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


@pytest.fixture()
def multi_cam_fixture(tmp_path: Path, monkeypatch):
    rejection_search.clear_search_cache()
    monkeypatch.setattr(dinov3_learning, "_state_root", lambda: tmp_path / "state")
    root = tmp_path / "survey"
    rng = np.random.default_rng(20261221)
    dim = 32
    common = np.zeros(dim, dtype=np.float32)
    common[0] = 0.8
    dir_a = np.zeros(dim, dtype=np.float32)
    dir_a[1] = 1.0
    dir_b = np.zeros(dim, dtype=np.float32)
    dir_b[2] = 1.0

    def vec(direction: np.ndarray, noise: float = 0.05) -> np.ndarray:
        return common + direction + noise * rng.standard_normal(dim).astype(np.float32)

    va_seed = vec(dir_a, 0.01)
    va_c2 = vec(dir_a, 0.02)
    va_noise = vec(dir_a, 0.03)
    vb_1 = vec(dir_b, 0.02)
    vb_2 = vec(dir_b, 0.03)
    bb = [10.0, 20.0, 110.0, 120.0]

    cam1_ids = _write_camera_db(
        root / "cam01",
        [
            ("IMG_0001.JPG", [_make_box(bb, 1, pred="鹅喉羚")], {"0": {"bbox": bb, "int8": _encode_int8(va_seed)}}),
            ("IMG_0002.JPG", [_make_box(bb, 2, pred="鹅喉羚")], {"0": {"bbox": bb, "int8": _encode_int8(va_c2)}}),
            ("IMG_0003.JPG", [_make_box(bb, 3, pred="灰尾兔")], {"0": {"bbox": bb, "int8": _encode_int8(vb_1)}}),
        ],
    )
    cam2_ids = _write_camera_db(
        root / "cam02",
        [
            ("IMG_0004.JPG", [_make_box(bb, 0, is_noise=True, pred="鹅喉羚")], {"0": {"bbox": bb, "int8": _encode_int8(va_noise)}}),
            ("IMG_0005.JPG", [_make_box(bb, 3, pred="灰尾兔")], {"0": {"bbox": bb, "int8": _encode_int8(vb_2)}}),
            # Missing fp_features box
            ("IMG_0006.JPG", [_make_box(bb, 4, pred="岩羊")], {}),
        ],
    )
    return root, cam1_ids, cam2_ids, bb


def test_centered_cosine_search_across_clusters_and_noise(multi_cam_fixture):
    root, cam1_ids, cam2_ids, _ = multi_cam_fixture
    seed, c2_hit, b1 = cam1_ids
    noise_hit, b2, missing_id = cam2_ids

    res = rejection_search.search_similar_rejections(
        SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[seed],
            negative_observation_ids=[],
            limit=20,
            min_similarity=-1.0,
            include_noise=True,
        )
    )
    assert res["indexed_count"] == 5
    assert res["missing_feature_count"] == 1
    ranked = [item["observation_id"] for item in res["items"]]
    assert ranked[0] == seed
    assert set(ranked[1:3]) == {c2_hit, noise_hit}
    assert set(ranked[3:5]) == {b1, b2}
    assert missing_id not in ranked

    # Rocchio negative suppresses the wrong-species pair further
    res_neg = rejection_search.search_similar_rejections(
        SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[seed],
            negative_observation_ids=[b1],
            limit=20,
            min_similarity=-1.0,
            include_noise=True,
        )
    )
    neg_ranked = [item["observation_id"] for item in res_neg["items"]]
    assert b1 not in neg_ranked
    assert set(neg_ranked[1:3]) == {c2_hit, noise_hit}

    # Missing seed feature raises clear user-facing ValueError
    with pytest.raises(ValueError, match="缺少已保存的视觉特征"):
        rejection_search.search_similar_rejections(
            SimpleNamespace(
                input_path=str(root),
                positive_observation_ids=[missing_id],
                negative_observation_ids=[],
            )
        )


@pytest.mark.parametrize("missing_is_negative", [False, True])
def test_rerank_does_not_silently_ignore_an_unavailable_example(multi_cam_fixture, missing_is_negative):
    root, (seed, *_), (_, _, missing_id), _ = multi_cam_fixture
    with pytest.raises(ValueError, match="正例或负例已失效"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[seed] if missing_is_negative else [seed, missing_id],
            negative_observation_ids=[missing_id] if missing_is_negative else [],
        ))


def test_apply_similar_review_and_undo_across_cameras(multi_cam_fixture):
    root, cam1_ids, cam2_ids, bb = multi_cam_fixture
    seed, c2_hit, _ = cam1_ids
    noise_hit, _, _ = cam2_ids

    req = SimpleNamespace(
        input_path=str(root),
        classification_model_path=None,
        observation_ids=[seed, c2_hit, noise_hit],
        previous_boxes={seed: bb, c2_hit: bb, noise_hit: bb},
        species_name="鹅喉羚",
        feedback_operation_id="cr:sr-op-1",
    )
    applied = cluster_review.apply_similar_review(req)
    assert applied["count"] == 3
    assert len(applied["paths"]) == 3

    reverted = cluster_review.revert_cluster_review("cr:sr-op-1")
    assert reverted["restored_count"] == 3
    # Verify all 3 boxes returned to Unknown unverified state
    for db_name, fn in [("cam01", "IMG_0001.JPG"), ("cam01", "IMG_0002.JPG"), ("cam02", "IMG_0004.JPG")]:
        with sqlite3.connect(root / db_name / "detections.db") as conn:
            raw = conn.execute("SELECT detection_json FROM detections WHERE image_filename=?", (fn,)).fetchone()[0]
        box = json.loads(raw)["检测框"][0]
        assert box["物种"] == "Unknown"
        assert box.get("feedback_status") in (None, "", "unverified")


def test_similar_search_and_review_http_routes(multi_cam_fixture):
    root, cam1_ids, cam2_ids, bb = multi_cam_fixture
    seed, c2_hit, _ = cam1_ids
    noise_hit, _, _ = cam2_ids
    app = FastAPI()
    app.include_router(dino_feedback_router())
    client = TestClient(app)

    r1 = client.post(
        "/api/dino/feedback/similar-search",
        json={"input_path": str(root), "positive_observation_ids": [seed], "min_similarity": -1.0},
    )
    assert r1.status_code == 200, r1.text
    body = r1.json()
    assert body["indexed_count"] == 5
    assert body["items"][0]["observation_id"] == seed
    assert body["build_ms"] >= 0

    r_cached = client.post(
        "/api/dino/feedback/similar-search",
        json={"input_path": str(root), "positive_observation_ids": [seed], "min_similarity": -1.0},
    )
    assert r_cached.status_code == 200, r_cached.text
    assert r_cached.json()["cache_hit"] is True
    assert r_cached.json()["build_ms"] == 0

    model = _write_model_manifest(
        root.parent / "models",
        "a.neri.json",
        encoder_sha256="a" * 64,
        checkpoint_sha256="1" * 64,
    )
    r_model = client.post(
        "/api/dino/feedback/similar-search",
        json={
            "input_path": str(root),
            "classification_model_path": str(model),
            "positive_observation_ids": [seed],
            "min_similarity": -1.0,
        },
    )
    assert r_model.status_code == 200, r_model.text
    assert r_model.json()["feature_space_version"] == 0

    r2 = client.post(
        "/api/dino/feedback/similar-review",
        json={
            "input_path": str(root),
            "observation_ids": [seed, c2_hit, noise_hit],
            "previous_boxes": {seed: bb, c2_hit: bb, noise_hit: bb},
            "species_name": "鹅喉羚",
            "feedback_operation_id": "cr:sr-http-1",
        },
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["count"] == 3


def test_spilled_index_scores_match_memory_and_timings_cover_index(multi_cam_fixture, monkeypatch):
    root, ids, _, _ = multi_cam_fixture
    request = SimpleNamespace(input_path=str(root), positive_observation_ids=ids[:1],
                              negative_observation_ids=ids[2:], min_similarity=-1)
    memory = rejection_search.search_similar_rejections(request)
    rejection_search.clear_search_cache()
    monkeypatch.setattr(rejection_search, "_VECTOR_BUFFER_BYTES", 1)
    monkeypatch.setattr(rejection_search, "_BLOCK_ROWS", 2)
    spilled = rejection_search.search_similar_rejections(request)
    assert not spilled["cache_hit"]
    assert spilled["mapped_bytes"] == 5 * 32 * 4
    assert spilled["query_ms"] >= spilled["index_ms"] >= spilled["scan_ms"] >= 0
    assert spilled["build_ms"] >= 0
    assert abs(spilled["query_ms"] - sum(spilled[key] for key in ("index_ms", "score_ms", "rank_ms"))) < .003
    assert spilled["query_ms"] + .003 >= sum(
        spilled[key] for key in ("scan_ms", "build_ms", "score_ms", "rank_ms")
    )
    for field in ("observation_id", "role"):
        assert [r[field] for r in spilled["items"]] == [r[field] for r in memory["items"]]
    for field in ("similarity", "raw_similarity"):
        np.testing.assert_allclose([r[field] for r in spilled["items"]],
                                   [r[field] for r in memory["items"]], atol=1e-6)
    cached = rejection_search.search_similar_rejections(request)
    assert cached["cache_hit"]
    assert cached["build_ms"] == 0
    assert cached["query_ms"] + .003 >= sum(
        cached[key] for key in ("scan_ms", "build_ms", "score_ms", "rank_ms")
    )
    rejection_search.clear_search_cache()


def test_similar_search_isolates_encoders_but_shares_same_encoder_across_heads(
    tmp_path: Path,
):
    rejection_search.clear_search_cache()
    root = tmp_path / "survey"
    encoder_a = "a" * 64
    encoder_b = "b" * 64
    head_one = "1" * 64
    head_two = "2" * 64
    head_b = "3" * 64
    litert_a = "4" * 64
    bb = [10.0, 20.0, 110.0, 120.0]

    boxes = [
        _make_box(bb, 1, model_fingerprint=f"{encoder_a}:{head_one}"),
        _make_box(bb, 2, model_fingerprint=f"{encoder_a}:{head_two}"),
        _make_box(bb, 3, model_fingerprint=f"{encoder_b}:{head_b}"),
        _make_box(
            bb,
            4,
            model_fingerprint=f"litert:{litert_a}:{encoder_a}:{head_one}",
        ),
    ]
    vector = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    features = {"0": {"bbox": bb, "int8": _encode_int8(vector)}}
    ids = _write_camera_db(
        root / "cam01",
        [
            ("same-a-1.jpg", [boxes[0]], features),
            ("same-a-2.jpg", [boxes[1]], features),
            ("other-b.jpg", [boxes[2]], features),
            ("lite-a.jpg", [boxes[3]], features),
        ],
    )
    model_a = _write_model_manifest(
        tmp_path / "models",
        "head-two.neri.json",
        encoder_sha256=encoder_a,
        checkpoint_sha256=head_two,
    )

    result = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(root),
        classification_model_path=str(model_a),
        positive_observation_ids=[ids[0]],
        negative_observation_ids=[],
        limit=20,
        min_similarity=-1.0,
        include_noise=True,
    ))
    assert result["feature_space_version"] == 1
    assert result["indexed_count"] == 2
    assert result["incompatible_feature_count"] == 2
    assert {item["observation_id"] for item in result["items"]} == {
        ids[0],
        ids[1],
    }

    with pytest.raises(ValueError, match="编码器特征空间"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            classification_model_path=str(model_a),
            positive_observation_ids=[ids[2]],
            negative_observation_ids=[],
            min_similarity=-1.0,
        ))
    with pytest.raises(ValueError, match="不同的模型/编码器特征空间"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[ids[0]],
            negative_observation_ids=[ids[2]],
        ))

    review_request = SimpleNamespace(
        classification_model_path=str(model_a),
        observation_ids=[ids[0], ids[1]],
    )
    rejection_search.validate_similar_selection(review_request, [boxes[0], boxes[1]])
    with pytest.raises(ValueError, match="编码器特征空间"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(
                classification_model_path=str(model_a),
                observation_ids=[ids[0], ids[2]],
            ),
            [boxes[0], boxes[2]],
        )
    with pytest.raises(ValueError, match="混合了不同"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(classification_model_path=None),
            [boxes[0], boxes[2]],
        )


def test_legacy_opaque_groups_remain_searchable_without_mixing(
    tmp_path: Path, monkeypatch,
):
    rejection_search.clear_search_cache()
    monkeypatch.setattr(dinov3_learning, "_state_root", lambda: tmp_path / "state")
    bb = [10.0, 20.0, 110.0, 120.0]
    vector = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    features = {"0": {"bbox": bb, "int8": _encode_int8(vector)}}
    encoder_a = "a" * 64
    model_a = _write_model_manifest(
        tmp_path / "models",
        "a.neri.json",
        encoder_sha256=encoder_a,
        checkpoint_sha256="1" * 64,
    )

    legacy_root = tmp_path / "legacy"
    legacy_ids = _write_camera_db(
        legacy_root / "cam01",
        [
            ("legacy-1.jpg", [_make_box(bb, 1)], features),
            ("legacy-2.jpg", [_make_box(bb, 2)], features),
        ],
    )
    legacy = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(legacy_root),
        classification_model_path=str(model_a),
        positive_observation_ids=[legacy_ids[0]],
        min_similarity=-1.0,
    ))
    assert legacy["feature_space_version"] == 0
    assert legacy["feature_space"].startswith("legacy-fingerprint-v0:")
    assert legacy["indexed_count"] == 2

    mixed_root = tmp_path / "mixed"
    mixed_ids = _write_camera_db(
        mixed_root / "cam01",
        [
            ("legacy.jpg", [_make_box(bb, 1)], features),
            (
                "versioned.jpg",
                [_make_box(
                    bb,
                    2,
                    model_fingerprint=f"{encoder_a}:{'2' * 64}",
                )],
                features,
            ),
        ],
    )
    legacy_only = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(mixed_root),
        positive_observation_ids=[mixed_ids[0]],
        min_similarity=-1.0,
    ))
    assert [item["observation_id"] for item in legacy_only["items"]] == [mixed_ids[0]]
    with pytest.raises(ValueError, match="旧标注缺少"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(mixed_root),
            classification_model_path=str(model_a),
            positive_observation_ids=[mixed_ids[0]],
            min_similarity=-1.0,
        ))


def test_explicit_noise_and_failed_clusters_are_distinguished(tmp_path: Path):
    rejection_search.clear_search_cache()
    root = tmp_path / "noise"
    bb = [10.0, 20.0, 110.0, 120.0]
    encoder = "a" * 64
    fingerprint = f"{encoder}:{'1' * 64}"
    vector = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    features = {"0": {"bbox": bb, "int8": _encode_int8(vector)}}

    seed = _make_box(bb, 1, model_fingerprint=fingerprint)
    noise = _make_box(bb, 0, is_noise=True, model_fingerprint=fingerprint)
    failed = _make_box(bb, 0, is_noise=False, model_fingerprint=fingerprint)
    failed_ids = failed_rejections(
        ["failed-observation"],
        model_fingerprint=fingerprint,
    )
    failed["rejection_cluster"] = failed_ids["failed-observation"]
    old_false = _make_box(bb, 0, is_noise=False, model_fingerprint=fingerprint)
    old_false["rejection_cluster"].update(
        cluster_id="legacy:zero",
        status="",
        density_verified=False,
    )

    ids = _write_camera_db(
        root / "cam01",
        [
            ("seed.jpg", [seed], features),
            ("noise.jpg", [noise], features),
            ("failed.jpg", [failed], features),
            ("old-false.jpg", [old_false], features),
        ],
    )

    def request(include_noise):
        return SimpleNamespace(
            input_path=str(root),
            positive_observation_ids=[ids[0]],
            negative_observation_ids=[],
            limit=20,
            min_similarity=-1.0,
            include_noise=include_noise,
        )

    all_items = {
        item["observation_id"]: item
        for item in rejection_search.search_similar_rejections(request(True))["items"]
    }
    assert all_items[ids[1]]["is_noise"] is True
    assert all_items[ids[2]]["is_noise"] is False
    assert all_items[ids[2]]["cluster_number"] == 0
    assert all_items[ids[2]]["cluster_id"].endswith(":failed")
    assert all_items[ids[3]]["is_noise"] is False
    assert all_items[ids[3]]["cluster_number"] == 0

    filtered = rejection_search.search_similar_rejections(request(False))
    filtered_ids = {item["observation_id"] for item in filtered["items"]}
    assert ids[1] not in filtered_ids
    assert filtered_ids == {ids[0], ids[2], ids[3]}
    rejection_search.clear_search_cache()


def test_unidentified_boxes_are_source_scoped_and_rejected_with_model(tmp_path: Path):
    rejection_search.clear_search_cache()
    root = tmp_path / "unidentified"
    bb_a = [10.0, 20.0, 110.0, 120.0]
    bb_b = [30.0, 40.0, 130.0, 140.0]
    vector_a = np.array([1.0, *([0.0] * 31)], dtype=np.float32)
    vector_b = np.array([0.0, 1.0, *([0.0] * 30)], dtype=np.float32)
    features = {
        "0": {"bbox": bb_a, "int8": _encode_int8(vector_a)},
        "1": {"bbox": bb_b, "int8": _encode_int8(vector_b)},
    }
    clip_boxes = [
        _make_unclustered_box(bb_a),
        _make_unclustered_box(bb_b),
    ]
    other_box = _make_unclustered_box(bb_a)
    ids = _write_camera_db(
        root / "cam01",
        [
            ("clip-a.avi", clip_boxes, features),
            ("clip-b.avi", [other_box], {"0": features["0"]}),
        ],
    )

    result = rejection_search.search_similar_rejections(SimpleNamespace(
        input_path=str(root),
        positive_observation_ids=[ids[0]],
        negative_observation_ids=[],
        limit=20,
        min_similarity=-1.0,
        include_noise=False,
    ))
    assert result["feature_space_version"] == 0
    assert result["feature_space"].startswith("unidentified-source-v0:")
    assert result["indexed_count"] == 2
    assert result["incompatible_feature_count"] == 1
    assert {item["observation_id"] for item in result["items"]} == {
        ids[0],
        ids[1],
    }
    assert all(item["is_noise"] is False for item in result["items"])
    assert all(item["cluster_number"] == 0 for item in result["items"])

    model = _write_model_manifest(
        tmp_path / "models",
        "unidentified.neri.json",
        encoder_sha256="a" * 64,
        checkpoint_sha256="2" * 64,
    )
    with pytest.raises(ValueError, match="缺少可校验的模型身份"):
        rejection_search.search_similar_rejections(SimpleNamespace(
            input_path=str(root),
            classification_model_path=str(model),
            positive_observation_ids=[ids[0]],
            negative_observation_ids=[],
            min_similarity=-1.0,
        ))

    rejection_search.validate_similar_selection(
        SimpleNamespace(
            classification_model_path=None,
            observation_ids=[ids[0], ids[1]],
        ),
        [clip_boxes[0], clip_boxes[1]],
    )
    with pytest.raises(ValueError, match="缺少可校验的模型身份"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(
                classification_model_path=str(model),
                observation_ids=[ids[0]],
            ),
            [clip_boxes[0]],
        )
    without_ids = [
        {key: value for key, value in box.items() if key != "observation_id"}
        for box in clip_boxes
    ]
    with pytest.raises(ValueError, match="无法确认来自同一来源"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(classification_model_path=None),
            without_ids,
        )
    with pytest.raises(ValueError, match="不同的模型/编码器特征空间"):
        rejection_search.validate_similar_selection(
            SimpleNamespace(
                classification_model_path=None,
                observation_ids=[ids[0], ids[2]],
            ),
            [clip_boxes[0], other_box],
        )
    rejection_search.clear_search_cache()


def test_same_root_replacement_and_byte_budget(multi_cam_fixture, monkeypatch):
    root, ids, _, _ = multi_cam_fixture
    first = rejection_search._get_index(root)
    assert len(first.obs_ids) == 5
    db = Path(get_db_path(str(root / "cam01")))
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE validation SET is_validated=1 WHERE image_filename='IMG_0001.JPG'")
    conn.close()
    updated = rejection_search._get_index(root)
    assert ids[0] not in updated.obs_to_idx and len(updated.obs_ids) == 4
    assert len(rejection_search._INDEX_CACHE) == 1
    rejection_search.clear_search_cache()
    monkeypatch.setattr(rejection_search, "_MAX_CACHE_BYTES", 1)
    assert len(rejection_search._get_index(root).obs_ids) == 4
    assert not rejection_search._INDEX_CACHE


def test_overlapping_builds_share_work_and_failed_build_can_retry(multi_cam_fixture, monkeypatch):
    root, *_ = multi_cam_fixture
    original = rejection_search._build_index
    started = threading.Event()
    release = threading.Event()
    calls = []

    def delayed(*args):
        calls.append(1)
        started.set()
        assert release.wait(timeout=10)
        return original(*args)

    monkeypatch.setattr(rejection_search, "_build_index", delayed)
    with ThreadPoolExecutor(max_workers=6) as workers:
        futures = [workers.submit(rejection_search._get_index, root) for _ in range(6)]
        assert started.wait(timeout=10)
        release.set()
        results = [future.result(timeout=10) for future in futures]
    assert len(calls) == 1
    assert all(index is results[0] for index in results)
    rejection_search.clear_search_cache()

    def failed(*args):
        raise OSError("unavailable")

    monkeypatch.setattr(rejection_search, "_build_index", failed)
    with pytest.raises(OSError, match="unavailable"):
        rejection_search._get_index(root)
    assert not rejection_search._BUILDING
    monkeypatch.setattr(rejection_search, "_build_index", original)
    assert rejection_search._get_index(root).obs_ids == results[0].obs_ids
