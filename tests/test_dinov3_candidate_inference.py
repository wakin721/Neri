import json

import numpy as np

from system.dinov3.local_candidates import match_local_candidates
from system.dinov3.runtime import load_dinov3_model
from tests.test_dinov3_deployment import deployed
from tests.test_dinov3_learning import ready, stage, _write_image


def test_only_rejected_rows_get_similar_unambiguous_local_labels():
    samples = [("人员", "a", [3, 0, 0]), ("人员", "b", [3, 1, 0]), ("车", "c", [0, 3, 0])]
    query = np.array([[1, 0, 0], [2, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=np.float32)
    matches = match_local_candidates(query, [True, False, False, False], samples)
    assert set(matches) == {1, 3}
    assert matches[1] == dict(name="人员", source="local_learning", assistive_match=True,
                              similarity=1.0, support_count=2)
    assert matches[3]["name"] == "车"
    samples.append(("车", "d", [1, 0, 0]))
    assert 1 not in match_local_candidates(query, [True, False, False, False], samples)


def test_server_checkpoint_and_gate_unchanged_when_local_candidate_added(deployed, monkeypatch):
    from system.backend import dinov3_learning
    manifest, _, raw = deployed
    monkeypatch.setenv("NERI_DINO_STATE_DIR",str(manifest.parent/"candidate-state"))
    payload = json.loads(manifest.read_text("utf8"))
    payload.pop("calibration", None)
    payload.pop("calibration_sha256", None)
    payload["local_learning_mode"] = "candidate_memory_v1"
    manifest.write_text(json.dumps(payload), encoding="utf8")
    samples = []
    monkeypatch.setattr(dinov3_learning, "local_candidate_samples", lambda payload: list(samples))
    runtime = load_dinov3_model(manifest, encoder_factory=lambda *args, **kwargs: object())
    rng = np.random.default_rng(44)
    images = np.vstack([raw[:2], rng.normal(size=(32, 768)).astype(np.float32)])
    before = runtime.classifier.classify_features(images)
    rejected = next(i for i, pred in enumerate(before) if not pred.accepted)
    samples.append(("local class", "s1", images[rejected]))
    after = runtime.classifier.classify_features(images)
    for old, new in zip(before, after):
        assert old.as_candidate() == new.as_candidate()
        if old.accepted:
            assert old.candidates == new.candidates
    assert after[rejected].candidates[0]["name"] == "local class"
    assert before[rejected].candidates == after[rejected].candidates[1:]


def test_selected_component_follows_replacement_but_respects_a_new_user_choice(tmp_path, monkeypatch):
    from system.backend import dinov3_maintenance as maintenance
    root = tmp_path / "component"
    root.mkdir()
    settings = tmp_path / "settings.json"
    previous = root / "old.neri.json"
    settings.write_text(json.dumps({"selected_classification_model": str(previous), "video_mode": "fast"}))
    monkeypatch.setattr(maintenance, "_settings_file_path", lambda: settings)
    monkeypatch.setattr(maintenance, "_component_root", lambda: root)
    context = maintenance._capture_selected_classification_context()
    new = root / "new.neri.json"
    new.write_text(json.dumps({"local_learning_mode": "candidate_memory_v1"}))
    maintenance._migrate_selected_classification_model(context, {"manifest": new.name})
    assert json.loads(settings.read_text()) == {"selected_classification_model": str(new), "video_mode": "fast"}
    settings.write_text(json.dumps({"selected_classification_model": "other"}))
    maintenance._migrate_selected_classification_model(context, {"manifest": new.name})
    assert json.loads(settings.read_text())["selected_classification_model"] == "other"


def test_confirmed_samples_follow_release_and_remain_editable_without_calibration(ready, tmp_path):
    from system.backend import dinov3_learning as learning
    from system.dinov3.runtime import read_manifest, resolve_manifest_asset
    old, _, _, encoder = ready
    photo = tmp_path/"photo.jpg"
    _write_image(photo, 130)
    stage(old, photo, "人员", "original")
    learning.update_model(old)
    old_payload = read_manifest(old)
    resolve_manifest_asset(old, old_payload["calibration"]).unlink()
    payload = dict(old_payload, local_learning_mode="candidate_memory_v1")
    payload.pop("calibration")
    payload.pop("calibration_sha256")
    first = tmp_path/"first.neri.json"
    second = tmp_path/"second.neri.json"
    for release in (first, second):
        release.write_text(json.dumps(payload))
    assert learning.learning_status(first)["learned_species_counts"] == {"人员": 1}
    calls = encoder.calls
    stage(first, photo, "person corrected", "correction")
    assert learning.update_model(second)["updated_count"] == 1
    assert learning.learning_status(second)["learned_species_counts"] == {"person corrected": 1}
    assert encoder.calls == calls
    stage(second, photo, "test correction", "undo-this")
    learning.revert_staged_feedback(second, "undo-this")
    learning.update_model(first)
    assert learning.learning_status(first)["learned_species_counts"] == {"person corrected": 1}
    stage(second, photo, "Unknown", "withdraw")
    learning.update_model(first)
    assert learning.local_candidate_samples(payload) == []
    assert read_manifest(first) == read_manifest(second) == payload
