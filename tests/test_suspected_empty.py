"""Empty-photo ranking is advisory only. All media in these tests is undecodable."""
from __future__ import annotations

import base64
from contextlib import closing
import json
import sqlite3

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from system.backend import suspected_empty as ep
from system.backend.dino_feedback_api import dino_feedback_router
from system.detection_db import get_db_path
from system.dinov3.observation_support import make_dinov3_observation_id


def box(track="track", *, event="burst", **values):
    return {
        "物种": "Unknown", "accepted": False, "raw_det_conf": .32,
        "边界框": [10., 10., 50., 50.], "event_id": event, "track_id": track,
        "model_fingerprint": "a"*64 + ":" + "1"*64, **values,
    }


def add(folder, name, *boxes, label=None, vector=b"\x7f\0", verified=None, **extra):
    folder.mkdir(exist_ok=True)
    path = folder / name
    path.write_bytes(b"no image data")
    for i, b in enumerate(boxes):
        b["observation_id"] = make_dinov3_observation_id(path, i, b["边界框"])
    record = {"检测框": boxes, "width": 400, "height": 300, "物种名称": label or "Unknown"}
    if label:
        record["image_annotation"] = {"species": label, "source": "human"}
    if vector:
        record["fp_features"] = {
            str(i): {"bbox": b["边界框"], "int8": base64.b64encode(vector).decode()}
            for i, b in enumerate(boxes)
        }
    record.update(extra)
    with closing(sqlite3.connect(get_db_path(str(folder)))) as conn, conn:
        conn.execute("CREATE TABLE IF NOT EXISTS detections(image_filename TEXT PRIMARY KEY, detection_json TEXT)")
        conn.execute("CREATE TABLE IF NOT EXISTS validation(image_filename TEXT PRIMARY KEY, is_validated INTEGER)")
        conn.execute("INSERT INTO detections VALUES(?,?)", (name, json.dumps(record)))
        conn.execute("INSERT INTO validation VALUES(?,?)", (name, bool(label) if verified is None else verified))
    return [b["observation_id"] for b in boxes]


def history(folder):
    add(folder, "empty.jpg", box("old", event="prev", 物种="空"), label="空")
    add(folder, "fox.jpg", box("fox", event="prev", 物种="赤狐"), label="赤狐", vector=b"\0\x7f")


def test_endpoint_uses_saved_features_and_deduplicates_without_writes(tmp_path):
    history(tmp_path)
    a = add(tmp_path, "a.jpg", box())
    b = add(tmp_path, "b.jpg", box())
    c = add(tmp_path, "c.jpg", box(event="later", raw_det_conf=.6))
    video = add(tmp_path, "v.mov", box())
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as client:
        body = {"input_path": str(tmp_path), "tracks": [c, b, a, video]}
        response = client.post("/api/dino/feedback/empty-priority", json=body)
        assert response.status_code == 200
        priority = response.json()["priority"]
        assert [s["id"] for s in priority] == [b[0], c[0]]
        assert all(set(s) == {"id", "reason"} for s in priority)
        for tracks in [[a, a], [[]], [[""]]]:
            response = client.post("/api/dino/feedback/empty-priority", json={**body, "tracks": tracks})
            assert response.status_code == 422
    assert ep.rank_tracks(tmp_path, [a+b]) == [{"id": a[0], "reason": "与同机位已确认空片相似"}]
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


@pytest.mark.parametrize("guard", [
    {"accepted": True}, {"sequence_accepted": True}, {"raw_det_conf": .90},
    {"物种": "家羊"}, {"feedback_status": "confirmed"}, {"detector_category": "person"},
    {"best_known_species": "车辆"}, {"moving": True}, {"track_reliable": False},
    {"false_positive_protected": True}, {"raw_det_conf": None},
])
def test_protects_other_box_and_even_unrequested_track_member(tmp_path, guard):
    history(tmp_path)
    member = add(tmp_path, "a.jpg", box())
    other = add(tmp_path, "b.jpg", box(**guard))
    mixed = add(tmp_path, "c.jpg", box("c"), box("separate", **guard))
    assert ep.rank_tracks(tmp_path, [member, mixed[:1]]) == []
    assert ep.rank_tracks(tmp_path, [member + other]) == []


def test_contrast_missing_corrupt_or_mismatched_features_do_not_invent_evidence(tmp_path):
    history(tmp_path)
    real = add(tmp_path, "real.jpg", box("1"), vector=b"\0\x7f")
    no_vector = add(tmp_path, "missing.jpg", box("2"), vector=None)
    stale = add(tmp_path, "stale.jpg", box("3"), fp_features={"0": {"bbox": [1,2,3,4], "int8": "fwA="}})
    other_model = add(tmp_path, "encoder.jpg", box("4", model_fingerprint="b"*64 + ":" + "2"*64))
    lone = add(tmp_path, "lone.jpg", box("5"))
    assert ep.rank_tracks(tmp_path, [real, no_vector, stale, other_model, lone+["bogus"]]) == []
    matching = add(tmp_path, "match.jpg", box("6"))
    # The cover matches a historical empty photo but another member matches a fox.
    assert ep.rank_tracks(tmp_path, [matching + real]) == []


def test_co_visible_track_with_a_known_animal_elsewhere_protects_the_photo(tmp_path):
    history(tmp_path)
    targets = add(tmp_path, "a.jpg", box("weak"), box("animal"))
    add(tmp_path, "b.jpg", box("animal", accepted=True, 物种="赤狐"))
    assert ep.rank_tracks(tmp_path, [targets[:1]]) == []


def test_isolated_cameras_and_no_use_of_unverified_labels(tmp_path):
    first, second = tmp_path / "one", tmp_path / "two"
    history(first)
    a = add(first, "a.jpg", box())
    b = add(second, "a.jpg", box())
    add(second, "guess.jpg", box("old"), label="空", verified=False)
    assert [r["id"] for r in ep.rank_tracks(tmp_path, [a,b])] == a
    assert ep.rank_tracks(second, [a]) == []
    assert ep.rank_tracks(tmp_path, [a+b]) == []
    with pytest.raises(InterruptedError):
        ep.rank_tracks(tmp_path, [a], lambda: True)


def test_geometry_only_requires_static_weak_repeat_and_valid_size_stamp(tmp_path, monkeypatch):
    add(tmp_path, "old.jpg", box("old"), label="空", vector=None, width=None)
    a = add(tmp_path, "a.jpg", box(), vector=None, width=None)
    b = add(tmp_path, "b.jpg", box(), vector=None, width=None)
    index = tmp_path / "index.sqlite3"
    monkeypatch.setattr(ep.storage, "index_path", lambda _: index)
    with closing(sqlite3.connect(index)) as conn, conn:
        conn.execute("CREATE TABLE dimensions(name,size,mtime,width,height)")
        for path in tmp_path.glob("*.jpg"):
            stat = path.stat()
            conn.execute("INSERT INTO dimensions VALUES(?,?,?,400,300)",
                         (path.name,stat.st_size,stat.st_mtime_ns))
    assert ep.rank_tracks(tmp_path, [a+b])[0]["id"] == a[0]
    (tmp_path / "b.jpg").write_bytes(b"changed")
    assert ep.rank_tracks(tmp_path, [a+b]) == []


def test_fusion_rewards_agreement_and_only_displays_supported_tracks():
    scores = [ep._Score("a", .90, .1, "one"), ep._Score("b", .8, .8, "two"),
              ep._Score("c", .50, .9, "three"), ep._Score("d", .65, .40, "")]
    assert [r["id"] for r in ep._fuse(scores)] == ["b", "a", "c"]
