"""Exercise the review APIs, real media crops, candidate database and fitted classifier."""
from contextlib import closing
import json
from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image

from system.backend import cluster_review as review, dinov3_learning as learning
from tests.test_cluster_review import _write_model
from tests.test_cluster_review_recovery import _make_dataset, _request, _rewrite_first_box
from tests.test_scoped_review import APPLY, REVERT, _box, _payload, _write_db
from tests.test_tgef_local_adaptation import manifest
from tests.test_video_learning import active, client, clip


def _submit(client, model, root, selected, operation, *, scope="animals", species="四川羚牛", **extra):
    body = _payload(root, scope=scope, species=species, operation_id=operation, selected=selected)
    body.update(classification_model_path=str(model), **extra)
    response = client.post(APPLY, json=body)
    assert response.status_code == 200, response.text
    return body


def _undo(client, operation):
    response = client.post(REVERT, json={"feedback_operation_id": operation})
    assert response.status_code == 200, response.text


def test_confirm_49_photos_refits_once_and_reverts(client, manifest, tmp_path, monkeypatch):
    root = tmp_path / "survey"
    camera = root / "camera"
    camera.mkdir(parents=True)
    rows, selected = [], []
    for i in range(49):
        photo = camera / f"{i}.png"
        Image.new("RGB", (80, 80), (i + 20,) * 3).save(photo)
        _, box = _box(photo, 0, [5, 5, 55, 55], species="四川羚牛")
        rows.append((photo, {"检测框": [box], "sequence_completed": True}))
        selected.append((photo, box))
    _write_db(camera, rows)
    scheduled = []

    def record_after_commit(path):
        with closing(learning._connect()) as conn:
            scheduled.append((Path(path), conn.execute("SELECT count(*) FROM samples WHERE applied=0").fetchone()[0]))

    monkeypatch.setattr(learning, "schedule_learning", record_after_commit)
    body = _submit(client, manifest, root, selected, "cr:49", scope="keep", species="保留原识别")
    assert client.post(APPLY, json=body).status_code == 200
    assert scheduled == [(manifest, 49)]
    learning.update_model(manifest)
    status = learning.learning_status(manifest, True)
    assert status["learned_species_counts"] == {"四川羚牛": 49}
    assert status["tgef_adaptation"]["active"]
    assert "四川羚牛" in status["current_species"]
    _undo(client, "cr:49")
    assert scheduled[-1] == (manifest, 49)
    learning.update_model(manifest)
    status = learning.learning_status(manifest, True)
    assert status["learned_count"] == 0
    assert "四川羚牛" not in status["current_species"]


def test_filter_exclusions_duplicates_unselected_and_broken_crops(client, manifest, tmp_path, monkeypatch):
    from system.dinov3 import runtime

    encoder = runtime.load_manifest_encoder(manifest, {})
    monkeypatch.setattr(runtime, "load_manifest_encoder", lambda *_: encoder)
    root = tmp_path / "mixed"
    root.mkdir()
    photo = root / "test.png"
    Image.new("RGB", (96, 96), (50, 50, 50)).save(photo)
    boxes = [
        _box(photo, i, [x, 5, x+10, 15], extra={"learning_excluded": i == 2})[1]
        for i, x in enumerate([0, 15, 30, 45, 130, 60])
    ]
    _write_db(root, [(photo, {"检测框": boxes})])
    _submit(client, manifest, root, [(photo, b) for b in boxes[:5]], "cr:filter",
            empty_observation_ids=[boxes[3]["observation_id"]])
    with closing(learning._connect()) as conn:
        ids = {row[0] for row in conn.execute("SELECT observation FROM samples")}
    assert ids == {boxes[i]["observation_id"] for i in (0, 1, 4)}
    with patch.object(encoder, "encode", wraps=encoder.encode) as encode:
        learning.update_model(manifest)
        assert sum(len(call.args[0]) for call in encode.call_args_list) == 1
    assert learning.learning_status(manifest)["learned_species_counts"] == {"四川羚牛": 1}
    _undo(client, "cr:filter")
    learning.update_model(manifest)
    assert learning.learning_status(manifest)["learned_count"] == 0


def test_complete_only_trains_confirmed_animals(client, manifest, tmp_path):
    root = tmp_path / "complete"
    root.mkdir()
    photo = root / "test.png"
    Image.new("RGB", (128, 96), (50, 50, 50)).save(photo)
    targets = [
        ("Unknown", None), ("岩羊", None), ("人员", "person"), ("车辆", "vehicle"),
        ("工作人员", "person"), ("未定", None),
    ]
    boxes = [
        _box(photo, i, [i*20, 0, i*20+10, 10+i], species=name, detector_category=category)[1]
        for i, (name, category) in enumerate(targets)
    ]
    _write_db(root, [(photo, {"检测框": boxes})])
    _submit(client, manifest, root, [(photo, b) for b in boxes], "cr:complete", scope="complete")
    with closing(learning._connect()) as conn:
        labels = {obs: json.loads(data)["species"] for obs, data in conn.execute(
            "SELECT observation, data FROM samples")}
    assert labels == {boxes[0]["observation_id"]: "四川羚牛", boxes[1]["observation_id"]: "岩羊"}


def test_unreadable_photo_does_not_block_other_confirmations(client, manifest, tmp_path):
    root = tmp_path / "camera"
    root.mkdir()
    good, bad = root / "good.jpg", root / "bad.jpg"
    Image.new("RGB", (80, 80), (45, 45, 45)).save(good)
    bad.write_bytes(b"")
    selected = [(p, _box(p, 0, [1, 2, 50, 55])[1]) for p in (good, bad)]
    _write_db(root, [(p, {"检测框": [b]}) for p, b in selected])
    _submit(client, manifest, root, selected, "cr:bad-photo")
    result = learning.update_model(manifest)
    assert result["skipped_photo_count"] == 1
    assert result["skipped_video_count"] == 0
    assert learning.learning_status(manifest)["learned_species_counts"] == {"四川羚牛": 1}


def test_batch_video_resamples_existing_track_and_undo(client, manifest, tmp_path):
    path, boxes = clip(tmp_path)
    for op, indices, expected in [
        ("cr:first", [0, 1, 4], {0, 1, 4}),
        ("cr:later", [7, 8], {0, 4, 8}),
    ]:
        _submit(client, manifest, path.parent, [(path, boxes[i]) for i in indices], op, scope="track")
        learning.update_model(manifest)
        assert set(active(manifest)) == expected
    _undo(client, "cr:later")
    learning.update_model(manifest)
    assert set(active(manifest)) == {0, 1, 4}
    _undo(client, "cr:first")
    learning.update_model(manifest)
    assert not active(manifest)


def test_untracked_video_boxes_are_not_collapsed_into_one_track(client, manifest, tmp_path):
    path, _ = clip(tmp_path)
    boxes = [_box(path, i, [1, 1, 35, 35], frame_index=i)[1] for i in range(6)]
    _write_db(path.parent, [(path, {"检测框": boxes, "video_mode": "all"})])
    _submit(client, manifest, path.parent, [(path, box) for box in boxes], "cr:untracked")
    learning.update_model(manifest)
    assert set(active(manifest)) == set(range(6))


def test_conflicted_recovery_preserves_newer_label_and_unlinks_old_undo(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(learning, "schedule_learning", lambda *_: None)
    manifest = tmp_path / "model.neri.json"
    _write_model(manifest, local_tgef=True)
    root = tmp_path / "gallery"
    cameras, ids = _make_dataset(root, [1, 1])
    request = _request(root, ids, "cr:compensated")
    request.classification_model_path = str(manifest)
    with patch.object(review, "_cleanup_intent"):
        review.apply_similar_review(request)
    db, image = cameras[0]
    _rewrite_first_box(db, "赤狐")
    learning.stage_feedback(manifest, root, image, dict(
        observation_id=ids[0], 物种="赤狐", 边界框=[5, 5, 23, 23]), "correct", "newer")
    recovered = review.recover_pending_reviews()["recovered"]
    assert recovered[0]["warning"]
    assert not review.recover_pending_reviews()["recovered"]
    with closing(learning._connect()) as conn:
        assert [tuple(row) for row in conn.execute("SELECT observation,operation FROM samples")] == [
            (ids[0], "newer")]
    learning.revert_staged_feedback(manifest, "newer")
    with closing(learning._connect()) as conn:
        assert not conn.execute("SELECT 1 FROM samples").fetchone()


def test_similar_review_recovers_learning_with_camera_commits(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    scheduled = []
    monkeypatch.setattr(learning, "schedule_learning", lambda path: scheduled.append(Path(path)))
    root = tmp_path / "gallery"
    _, ids = _make_dataset(root, [1] * 10)
    model = tmp_path / "local.neri.json"
    _write_model(model, local_tgef=True)
    request = _request(root, ids, "cr:recover-samples")
    request.classification_model_path = str(model)
    with patch.object(review, "_saved_items", side_effect=RuntimeError("before main commit")):
        with pytest.raises(RuntimeError, match="before main commit"):
            review.apply_similar_review(request)
    assert not scheduled
    with closing(learning._connect()) as conn:
        assert not conn.execute("SELECT 1 FROM samples").fetchone()
    review.recover_pending_reviews()
    assert review.apply_similar_review(request)["count"] == 10
    assert scheduled == [model]
    with closing(learning._connect()) as conn:
        assert {row[0] for row in conn.execute("SELECT observation FROM samples")} == set(ids)
    # Switching the model at the same path must not strand a batch under the old encoder.
    model.write_text(json.dumps({"backend": "dinov3"}), encoding="utf8")
    review.revert_cluster_review(request.feedback_operation_id)
    assert scheduled == [model]
    with closing(learning._connect()) as conn:
        assert not conn.execute("SELECT 1 FROM samples").fetchone()
