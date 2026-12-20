import json
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image, ImageDraw
import pytest

import system.backend.false_positive as false_positive_memory
import system.backend.false_positive_match as false_positive_match
from system.backend.false_positive import strip_false_positive_markers
from system.backend.false_positive_match import (
    evaluate_camera,
    evidence_id,
    find_candidates,
)
from system.backend.duplicate_recommender import recommend_keep, record_feedback


WIDTH = 320
HEIGHT = 240


def test_size_recommendation_requires_positive_area_overlap():
    connection = sqlite3.connect(":memory:")
    current = [0.1, 0.1, 0.2, 0.2]

    assert recommend_keep(
        current,
        [{"bbox": [0.3, 0.3, 0.4, 0.4]}],
        connection=connection,
    ) is None
    assert recommend_keep(
        current,
        [{"bbox": [0.2, 0.1, 0.3, 0.2]}],
        connection=connection,
    ) is None
    assert recommend_keep(
        current,
        [{"bbox": [0.19, 0.1, 0.3, 0.2]}],
        connection=connection,
    ) == {
        "keep": "larger",
        "confidence": 0.5,
        "model": "几何兜底",
    }


def test_size_feedback_ignores_non_overlapping_companions():
    connection = sqlite3.connect(":memory:")
    count = record_feedback(
        connection,
        current_bbox=[0.1, 0.1, 0.2, 0.2],
        other_boxes=[{"bbox": [0.3, 0.3, 0.4, 0.4]}],
        keep_size="larger",
    )

    assert count == 0
    assert connection.execute(
        "SELECT COUNT(*) FROM duplicate_i_feedback"
    ).fetchone()[0] == 0


def _background_draw(image, background, accent, style):
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, WIDTH, HEIGHT), fill=background)
    if style == 0:
        draw.rectangle((0, 0, WIDTH, 28), fill=accent)
        for x in range(24, WIDTH, 64):
            draw.rectangle((x, 40, x + 10, HEIGHT), fill=accent)
    elif style == 1:
        for y in range(0, HEIGHT, 32):
            draw.rectangle((0, y, WIDTH, y + 14), fill=accent)
    elif style == 2:
        for x in range(0, WIDTH, 40):
            for y in range(0, HEIGHT, 40):
                if (x // 40 + y // 40) % 2 == 0:
                    draw.rectangle((x, y, x + 39, y + 39), fill=accent)
    else:
        draw.ellipse((25, 30, 150, 150), fill=accent)
        draw.rectangle((210, 60, 300, 180), fill=accent)
    return draw


def _target_draw(draw, box, target):
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    if target == "red_square":
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(196, 42, 36))
        draw.rectangle(
            (x1 + width // 4, y1 + height // 5, x1 + width * 2 // 3, y1 + height * 3 // 5),
            fill=(245, 228, 185),
        )
        draw.ellipse(
            (x1 + width // 2, y1 + height // 2, x1 + width * 5 // 6, y1 + height * 5 // 6),
            fill=(32, 28, 30),
        )
    elif target == "same_red_square":
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(196, 42, 36))
        draw.rectangle(
            (x1 + width // 4, y1 + height // 5, x1 + width * 2 // 3, y1 + height * 3 // 5),
            fill=(245, 228, 185),
        )
        draw.ellipse(
            (x1 + width // 2, y1 + height // 2, x1 + width * 5 // 6, y1 + height * 5 // 6),
            fill=(32, 28, 30),
        )
    elif target == "cyan_stripes":
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(22, 188, 210))
        for offset in range(height // 5, height, height // 4):
            draw.rectangle((x1, y1 + offset, x2 - 1, y1 + offset + 6), fill=(12, 20, 55))
        draw.rectangle((x1 + width // 8, y1 + height // 8, x1 + width // 3, y1 + height // 2), fill=(250, 250, 250))
    elif target == "yellow_cross":
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=(242, 205, 24))
        draw.line((x1, y1, x2, y2), fill=(70, 20, 100), width=max(3, width // 8))
        draw.line((x1, y2, x2, y1), fill=(10, 110, 60), width=max(3, width // 8))
    else:
        draw.rectangle((x1, y1, x2 - 1, y2 - 1), fill=target)


def _make_image(
    path,
    *,
    boxes,
    targets,
    background=(44, 112, 68),
    accent=(18, 64, 46),
    background_style=0,
):
    path = Path(path)
    image = Image.new("RGB", (WIDTH, HEIGHT), background)
    draw = _background_draw(image, background, accent, background_style)
    for box, target in zip(boxes, targets):
        _target_draw(draw, box, target)
    image.save(path)
    return path


def _box(bbox, **extra):
    return {"物种": "Unknown", "边界框": list(bbox), **extra}


def _empty_box(bbox, **extra):
    return {
        "物种": "空",
        "feedback_status": "confirmed",
        "label_source": "box_annotation",
        "边界框": list(bbox),
        **extra,
    }


def _record(*boxes, **extra):
    return {"width": WIDTH, "height": HEIGHT, "检测框": list(boxes), **extra}


def _settings(**extra):
    return {
        "enabled": True,
        "min_events": 3,
        "position": "high",
        "appearance": "high",
        "ignored_evidence": [],
        **extra,
    }


def _scene_record(
    directory,
    name,
    *,
    boxes,
    targets,
    box_payloads,
    background=(44, 112, 68),
    accent=(18, 64, 46),
    background_style=0,
    record_extra=None,
):
    path = _make_image(
        directory / name,
        boxes=boxes,
        targets=targets,
        background=background,
        accent=accent,
        background_style=background_style,
    )
    return path, _record(*box_payloads, **(record_extra or {}))


def test_burst_candidates_cover_iou_drift_and_reject_conflicts(tmp_path):
    base_box = (100, 60, 180, 140)
    drifted_box = (138, 60, 218, 140)
    seed_path, seed_record = _scene_record(
        tmp_path,
        "seed.png",
        boxes=[base_box],
        targets=["red_square"],
        box_payloads=[_box(base_box)],
    )
    drift_path, drift_record = _scene_record(
        tmp_path,
        "drift.png",
        boxes=[drifted_box],
        targets=["same_red_square"],
        box_payloads=[_box(drifted_box)],
    )
    conflict_path, conflict_record = _scene_record(
        tmp_path,
        "conflict.png",
        boxes=[drifted_box],
        targets=["cyan_stripes"],
        box_payloads=[_box(drifted_box)],
    )
    manual_path, manual_record = _scene_record(
        tmp_path,
        "manual.png",
        boxes=[drifted_box],
        targets=["same_red_square"],
        box_payloads=[
            _box(
                drifted_box,
                物种="赤狐",
                feedback_status="confirmed",
                label_source="box_annotation",
            )
        ],
    )
    validated_path, validated_record = _scene_record(
        tmp_path,
        "validated.png",
        boxes=[drifted_box],
        targets=["same_red_square"],
        box_payloads=[_box(drifted_box)],
    )
    adjacent_box = (225, 60, 305, 140)
    two_path, two_record = _scene_record(
        tmp_path,
        "two_boxes.png",
        boxes=[drifted_box, adjacent_box],
        targets=["same_red_square", "cyan_stripes"],
        box_payloads=[_box(drifted_box), _box(adjacent_box)],
    )
    records = {
        seed_path: seed_record,
        drift_path: drift_record,
        conflict_path: conflict_record,
        manual_path: manual_record,
        validated_path: validated_record,
        two_path: two_record,
    }
    results = find_candidates(
        records,
        (seed_path, 0),
        burst=True,
        settings=_settings(),
        validated={validated_path},
    )
    assert results[0]["path"] == str(seed_path)
    assert results[0]["index"] == 0
    assert results[0]["score"] == pytest.approx(1.0)
    assert [item["score"] for item in results] == sorted(
        (item["score"] for item in results), reverse=True
    )
    by_path = {item["path"]: item for item in results}
    assert str(drift_path) in by_path
    assert "连拍" in by_path[str(drift_path)]["reason"]
    assert "IoU=0.36" in by_path[str(drift_path)]["reason"]
    assert str(two_path) in by_path
    assert by_path[str(two_path)]["index"] == 0
    assert str(conflict_path) not in by_path
    assert str(manual_path) not in by_path
    assert str(validated_path) not in by_path


def test_cross_event_requires_target_background_and_unmarked_boxes(tmp_path):
    box = (100, 60, 180, 140)
    seed_path, seed_record = _scene_record(
        tmp_path,
        "seed.png",
        boxes=[box],
        targets=["red_square"],
        box_payloads=[_box(box)],
    )
    same_path, same_record = _scene_record(
        tmp_path,
        "same.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box)],
    )
    changed_background_path, changed_background_record = _scene_record(
        tmp_path,
        "changed_background.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box)],
        background=(28, 60, 150),
        accent=(230, 190, 50),
        background_style=2,
    )
    changed_target_path, changed_target_record = _scene_record(
        tmp_path,
        "changed_target.png",
        boxes=[box],
        targets=["yellow_cross"],
        box_payloads=[_box(box)],
    )
    manual_path, manual_record = _scene_record(
        tmp_path,
        "manual_empty.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_empty_box(box)],
    )
    whole_path, whole_record = _scene_record(
        tmp_path,
        "whole_image.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box)],
        record_extra={"image_annotation": {"species": "赤狐", "source": "human"}},
    )
    validated_path, validated_record = _scene_record(
        tmp_path,
        "validated.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box)],
    )
    records = {
        seed_path: seed_record,
        same_path: same_record,
        changed_background_path: changed_background_record,
        changed_target_path: changed_target_record,
        manual_path: manual_record,
        whole_path: whole_record,
        validated_path: validated_record,
    }
    results = find_candidates(
        records,
        (seed_path, 0),
        burst=False,
        settings=_settings(),
        validated={validated_path},
    )
    by_path = {item["path"]: item for item in results}
    assert str(same_path) in by_path
    # Camera-wide searches can also return frames of the same burst.
    assert "同机位同位置" in by_path[str(same_path)]["reason"]
    assert "跨事件" not in by_path[str(same_path)]["reason"]
    assert str(changed_background_path) not in by_path
    assert str(changed_target_path) not in by_path
    assert str(manual_path) not in by_path
    assert str(whole_path) not in by_path
    assert str(validated_path) not in by_path
    assert str(seed_path) in by_path


def test_explicit_features_and_video_candidates(tmp_path):
    box = [0.25, 0.25, 0.55, 0.55]
    seed_path = tmp_path / "seed.jpg"
    feature_same_path = tmp_path / "feature_same.jpg"
    feature_conflict_path = tmp_path / "feature_conflict.jpg"
    video_ok_path = tmp_path / "clip.mp4.neri-frame-000000000003"
    video_far_path = tmp_path / "clip_far.mp4.neri-frame-000000000004"
    seed_target = [1.0, 0.0, 0.0]
    seed_background = [0.0, 1.0, 0.0]
    records = {
        seed_path: {
            "capture_time": "2026-01-01T00:00:00+00:00",
            "检测框": [
                _box(
                    box,
                    raw_embedding=seed_target,
                    background_embedding=seed_background,
                )
            ],
        },
        feature_same_path: {
            "检测框": [
                _box(
                    box,
                    raw_embedding=seed_target,
                    background_embedding=seed_background,
                )
            ],
        },
        feature_conflict_path: {
            "检测框": [
                _box(
                    box,
                    raw_embedding=[0.0, 0.0, 1.0],
                    background_embedding=seed_background,
                )
            ],
        },
        video_ok_path: {
            "media_type": "video",
            "capture_time": "2026-01-01T00:00:05+00:00",
            "检测框": [
                _box(
                    box,
                    raw_embedding=seed_target,
                    background_embedding=seed_background,
                )
            ],
        },
        video_far_path: {
            "media_type": "video",
            "capture_time": "2026-01-01T01:00:00+00:00",
            "检测框": [
                _box(
                    box,
                    raw_embedding=seed_target,
                    background_embedding=seed_background,
                )
            ],
        },
    }
    results = find_candidates(
        records,
        (seed_path, 0),
        burst=False,
        settings=_settings(),
        validated=set(),
    )
    by_path = {item["path"]: item for item in results}
    assert str(feature_same_path) in by_path
    assert str(feature_conflict_path) not in by_path
    assert str(video_ok_path) in by_path
    assert "视频待复核" in by_path[str(video_ok_path)]["reason"]
    assert by_path[str(video_ok_path)]["score"] <= 0.88
    assert str(video_far_path) not in by_path


def test_evaluate_camera_builds_high_rule_and_appends_to_rules(tmp_path):
    box = (100, 60, 180, 140)
    records = {}
    source_ids = set()
    for index in range(1, 5):
        path, record = _scene_record(
            tmp_path,
            f"event_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"e{index}")],
        )
        records[path] = record
        source_ids.add(evidence_id(path, 0, record["检测框"][0]))
    candidate_path, candidate_record = _scene_record(
        tmp_path,
        "candidate.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box, event_id="e5")],
    )
    records[candidate_path] = candidate_record
    rules = []
    results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=rules,
    )
    assert len(rules) == 1
    rule = rules[0]
    assert {"rule_id", "level", "events", "score", "reason", "evidence"} <= set(rule)
    assert rule["level"] == "high"
    assert rule["events"] == 4
    assert set(rule["evidence"]) == source_ids
    assert isinstance(rule["rule_id"], str) and rule["rule_id"]
    assert set(results) == {(candidate_path, 0)}
    matched = results[(candidate_path, 0)]
    assert matched["rule_id"] == rule["rule_id"]
    assert matched["level"] == "high"
    assert matched["events"] == 4
    assert set(matched["evidence"]) == source_ids
    assert matched["score"] > 0
    assert matched["reason"]
    evidence_only_rules = []
    evidence_only = {path: record for path, record in records.items() if path != candidate_path}
    assert evaluate_camera(
        evidence_only,
        settings=_settings(),
        validated=set(),
        rules=evidence_only_rules,
    ) == {}
    assert len(evidence_only_rules) == 1
    assert {"rule_id", "events", "reason", "evidence"} <= set(evidence_only_rules[0])


def test_evaluate_camera_event_priority_and_time_event_dedup(tmp_path):
    box = (100, 60, 180, 140)
    records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"shared_event_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[
                _empty_box(box, event_id="same-event", empty_burst_id=f"batch-{index}")
            ],
        )
        records[path] = record
    first_rules = []
    assert evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=first_rules,
    ) == {}
    assert first_rules == []
    for index in range(2):
        path, record = _scene_record(
            tmp_path,
            f"independent_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"independent-event-{index}")],
        )
        records[path] = record
    formed_rules = []
    evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=formed_rules,
    )
    assert len(formed_rules) == 1
    assert formed_rules[0]["events"] == 3
    assert len(formed_rules[0]["evidence"]) == 3
    assert formed_rules[0]["level"] == "high"
    empty_burst_records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"empty_burst_only_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, empty_burst_id="bulk-only")],
        )
        empty_burst_records[path] = record
    empty_burst_rules = []
    assert evaluate_camera(
        empty_burst_records,
        settings=_settings(),
        validated=set(),
        rules=empty_burst_rules,
    ) == {}
    assert empty_burst_rules == []
    shared_records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"shared_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id="shared-event")],
        )
        shared_records[path] = record
    shared_rules = []
    assert evaluate_camera(
        shared_records,
        settings=_settings(),
        validated=set(),
        rules=shared_rules,
    ) == {}
    assert shared_rules == []
    timed_records = {}
    for index, minute in enumerate((0, 5, 10)):
        path, record = _scene_record(
            tmp_path,
            f"timed_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box)],
            record_extra={"capture_time": f"2026-02-01T10:{minute:02d}:00+00:00"},
        )
        timed_records[path] = record
    timed_rules = []
    assert evaluate_camera(
        timed_records,
        settings=_settings(),
        validated=set(),
        rules=timed_rules,
    ) == {}
    assert timed_rules == []
    for index, hour in enumerate((11, 12)):
        path, record = _scene_record(
            tmp_path,
            f"timed_far_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box)],
            record_extra={"capture_time": f"2026-02-01T{hour:02d}:00:00+00:00"},
        )
        timed_records[path] = record
    far_rules = []
    evaluate_camera(
        timed_records,
        settings=_settings(),
        validated=set(),
        rules=far_rules,
    )
    assert len(far_rules) == 1
    assert far_rules[0]["events"] == 3
    assert far_rules[0]["level"] == "high"


def test_evaluate_camera_missing_event_info_is_hint_only(tmp_path):
    box = (100, 60, 180, 140)
    records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"IMG_20260101_120000_00{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box)],
        )
        records[path] = record
    candidate_path, candidate_record = _scene_record(
        tmp_path,
        "IMG_20260101_120005_001.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box)],
    )
    records[candidate_path] = candidate_record
    rules = []
    results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=rules,
    )
    assert all(rule["level"] != "high" for rule in rules)
    assert (candidate_path, 0) not in results or results[(candidate_path, 0)]["level"] != "high"
    for index in range(2):
        path, record = _scene_record(
            tmp_path,
            f"reliable_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"reliable-event-{index}")],
        )
        records[path] = record
    mixed_rules = []
    mixed_results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=mixed_rules,
    )
    assert len(mixed_rules) == 1
    assert mixed_rules[0]["level"] == "suspect"
    assert mixed_rules[0]["events"] == 3
    assert len(mixed_rules[0]["evidence"]) == 3
    assert (candidate_path, 0) in mixed_results
    assert mixed_results[(candidate_path, 0)]["level"] == "suspect"


def test_historical_confirmed_positive_without_label_source_is_protected(tmp_path):
    box = (100, 60, 180, 140)
    records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"empty_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"empty-{index}")],
        )
        records[path] = record
    positive_path, positive_record = _scene_record(
        tmp_path,
        "historical_positive.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[
            _box(
                box,
                物种="岩羊",
                feedback_status="confirmed",
                event_id="historical-positive",
            )
        ],
    )
    candidate_path, candidate_record = _scene_record(
        tmp_path,
        "candidate.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box, event_id="candidate")],
    )
    records[positive_path] = positive_record
    records[candidate_path] = candidate_record
    rules = []
    results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=rules,
    )
    assert (candidate_path, 0) not in results
    assert (positive_path, 0) not in results
    assert all(rule["level"] != "high" for rule in rules)


def test_protected_keep_with_unknown_species_still_vetoes_rule(tmp_path):
    box = (100, 60, 180, 140)
    records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"empty_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"empty-{index}")],
        )
        records[path] = record
    protected_path, protected_record = _scene_record(
        tmp_path,
        "protected_unknown.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[
            _box(
                box,
                物种="Unknown",
                false_positive_protected=True,
                feedback_status="confirmed",
                label_source="box_annotation",
                event_id="protected",
            )
        ],
    )
    candidate_path, candidate_record = _scene_record(
        tmp_path,
        "candidate.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box, event_id="candidate")],
    )
    records[protected_path] = protected_record
    records[candidate_path] = candidate_record
    rules = []
    results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=rules,
    )
    assert (candidate_path, 0) not in results
    assert (protected_path, 0) not in results
    assert all(rule["level"] != "high" for rule in rules)


def test_whole_image_nonempty_allows_explicit_box_empty_but_whole_image_empty_does_not(tmp_path):
    box = (100, 60, 180, 140)
    explicit_records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"imag1697_{index}.png",
            boxes=[box, (232, 150, 292, 220)],
            targets=["red_square", "red_square"],
            box_payloads=[_empty_box(box, event_id=f"explicit-{index}"),
                          _box((232, 150, 292, 220), 物种="赤狐")],
            record_extra={
                "image_annotation": {"species": "赤狐", "count": "1", "source": "human"}
            },
        )
        explicit_records[path] = record
    explicit_rules = []
    evaluate_camera(
        explicit_records,
        settings=_settings(),
        validated=set(),
        rules=explicit_rules,
    )
    assert len(explicit_rules) == 1
    assert explicit_rules[0]["level"] == "high"
    assert explicit_rules[0]["events"] == 3
    for data in explicit_records.values():
        data["检测框"].pop()
    conflicting_rules = []
    assert evaluate_camera(explicit_records, settings=_settings(), validated=set(),
                           rules=conflicting_rules) == {}
    assert conflicting_rules == []
    whole_empty_records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"whole_empty_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"whole-empty-{index}")],
            record_extra={
                "image_annotation": {"species": "空", "count": "0", "source": "human"}
            },
        )
        whole_empty_records[path] = record
    whole_empty_rules = []
    assert evaluate_camera(
        whole_empty_records,
        settings=_settings(),
        validated=set(),
        rules=whole_empty_rules,
    ) == {}
    assert whole_empty_rules == []


def test_video_evidence_and_candidates_are_review_only(tmp_path):
    box = [0.2, 0.2, 0.6, 0.6]
    records = {}
    for index in range(3):
        path = tmp_path / f"photo_rule_{index}.png"
        records[path] = {
            "检测框": [
                _empty_box(
                    box,
                    event_id=f"photo-rule-{index}",
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        }
    video_candidate = tmp_path / "clip.mp4.neri-frame-000000000007"
    records[video_candidate] = {
        "media_type": "video",
        "检测框": [
            _box(
                box,
                raw_embedding=[1.0, 0.0, 0.0],
                background_embedding=[0.0, 1.0, 0.0],
            )
        ],
    }
    rules = []
    results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=rules,
    )
    assert len(rules) == 1
    assert rules[0]["level"] == "high"
    assert (video_candidate, 0) in results
    assert results[(video_candidate, 0)]["level"] == "suspect"
    assert "视频" in results[(video_candidate, 0)]["reason"]
    video_records = {}
    for index in range(3):
        path = tmp_path / f"source_{index}.mp4.neri-frame-000000000001"
        video_records[path] = {
            "media_type": "video",
            "检测框": [
                _empty_box(
                    box,
                    event_id=f"video-event-{index}",
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ],
        }
    video_rules = []
    evaluate_camera(
        video_records,
        settings=_settings(),
        validated=set(),
        rules=video_rules,
    )
    assert all(rule["level"] != "high" for rule in video_rules)


def test_evaluate_camera_positive_veto_prefers_real_target(tmp_path):
    box = (100, 60, 180, 140)
    records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"empty_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"empty-{index}")],
        )
        records[path] = record
    positive_path, positive_record = _scene_record(
        tmp_path,
        "positive.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[
            _box(
                box,
                物种="岩羊",
                feedback_status="confirmed",
                label_source="box_annotation",
                event_id="positive",
            )
        ],
    )
    candidate_path, candidate_record = _scene_record(
        tmp_path,
        "candidate.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box, event_id="candidate")],
    )
    records[positive_path] = positive_record
    records[candidate_path] = candidate_record
    rules = []
    results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        rules=rules,
    )
    assert (candidate_path, 0) not in results
    assert (positive_path, 0) not in results
    assert all(rule["level"] != "high" for rule in rules)


def test_evaluate_camera_missing_visual_is_suspect_and_background_changes_reject(tmp_path):
    box = [0.25, 0.2, 0.55, 0.55]
    missing_records = {}
    for index in range(3):
        path = tmp_path / f"missing_{index}.jpg"
        missing_records[path] = _record(_empty_box(box, event_id=f"missing-{index}"))
    candidate_path = tmp_path / "missing_candidate.jpg"
    missing_records[candidate_path] = _record(_box(box, event_id="missing-candidate"))
    missing_rules = []
    missing_results = evaluate_camera(
        missing_records,
        settings=_settings(),
        validated=set(),
        rules=missing_rules,
    )
    assert len(missing_rules) == 1
    assert missing_rules[0]["level"] == "suspect"
    assert (candidate_path, 0) in missing_results
    assert missing_results[(candidate_path, 0)]["level"] == "suspect"
    changed_backgrounds = {}
    for index, (bg, accent, style) in enumerate(
        (
            ((40, 110, 60), (18, 60, 42), 0),
            ((30, 60, 160), (230, 190, 40), 2),
            ((120, 40, 90), (40, 190, 170), 1),
        )
    ):
        path, record = _scene_record(
            tmp_path,
            f"bg_change_{index}.png",
            boxes=[(100, 60, 180, 140)],
            targets=["red_square"],
            box_payloads=[_empty_box((100, 60, 180, 140), event_id=f"bg-{index}")],
            background=bg,
            accent=accent,
            background_style=style,
        )
        changed_backgrounds[path] = record
    background_rules = []
    background_results = evaluate_camera(
        changed_backgrounds,
        settings=_settings(appearance="standard"),
        validated=set(),
        rules=background_rules,
    )
    assert background_results == {}
    assert background_rules == []


def test_evaluate_camera_forgetting_only_ignores_evidence_ids(tmp_path):
    box = (100, 60, 180, 140)
    records = {}
    ids = []
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"old_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"old-{index}")],
        )
        records[path] = record
        ids.append(evidence_id(path, 0, record["检测框"][0]))
    initial_rules = []
    evaluate_camera(records, settings=_settings(), validated=set(), rules=initial_rules)
    assert len(initial_rules) == 1
    forgotten_rules = []
    forgotten_results = evaluate_camera(
        records,
        settings=_settings(ignored_evidence=ids),
        validated=set(),
        rules=forgotten_rules,
    )
    assert forgotten_results == {}
    assert forgotten_rules == []
    new_ids = []
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"new_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box)],
            record_extra={"empty_burst_id": f"new-burst-{index}"},
        )
        records[path] = record
        new_ids.append(evidence_id(path, 0, record["检测框"][0]))
    reformed_rules = []
    evaluate_camera(
        records,
        settings=_settings(ignored_evidence=ids),
        validated=set(),
        rules=reformed_rules,
    )
    assert len(reformed_rules) == 1
    assert set(reformed_rules[0]["evidence"]) == set(new_ids)
    assert reformed_rules[0]["events"] == 3


def test_nearby_animals_cannot_inherit_large_or_offset_false_positives(tmp_path):
    # Normalized versions of three field geometries. Hold appearance and
    # background constant so that the spatial safeguards must do the work.
    def record(name, coords, *, empty=False):
        b = _box(coords, event_id=name, raw_embedding=[1.0, 0.0, 0.0],
                 background_embedding=[0.0, 1.0, 0.0])
        if empty:
            b.update(物种="空", label_source="box_annotation", feedback_status="confirmed")
        return {"检测框": [b]}

    source = [.10, .20, .30, .40]
    seed = tmp_path / "seed.jpg"
    repeat = tmp_path / "repeat.jpg"
    nested = tmp_path / "nested.jpg"  # IoU .3025, but < 1/3 of the area
    offset = tmp_path / "offset.jpg"  # Similar size and centre, too little overlap
    probes = {
        repeat: record("repeat", [.11, .20, .31, .40]),
        nested: record("nested", [.145, .245, .255, .355]),
        offset: record("offset", [.23, .20, .43, .40]),
    }
    found = find_candidates({seed: record("seed", source), **probes}, (seed, 0),
                            burst=False, settings=_settings(), validated=set())
    assert {Path(item["path"]) for item in found} == {seed, repeat}
    evidence = {tmp_path / f"bad{i}.jpg": record(str(i), source, empty=True)
                for i in range(3)}
    matches = evaluate_camera({**evidence, **probes}, settings=_settings(), validated=set())
    assert set(matches) == {(repeat, 0)}
    assert matches[repeat, 0]["level"] == "high"

    # Three different sizes/locations cannot form a rule just by proximity.
    rules = []
    evaluate_camera({
        seed: record("1", source, empty=True),
        nested: record("2", [.145, .245, .255, .355], empty=True),
        offset: record("3", [.23, .20, .43, .40], empty=True),
    }, settings=_settings(), validated=set(), rules=rules)
    assert not rules


def test_evaluate_camera_adjacent_same_frame_and_existing_features(tmp_path):
    box = (100, 60, 180, 140)
    adjacent_box = (185, 60, 265, 140)
    records = {}
    for index in range(3):
        path, record = _scene_record(
            tmp_path,
            f"rule_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"rule-{index}")],
        )
        records[path] = record
    candidate_path, candidate_record = _scene_record(
        tmp_path,
        "same_frame.png",
        boxes=[box, adjacent_box],
        targets=["same_red_square", "cyan_stripes"],
        box_payloads=[_box(box), _box(adjacent_box)],
    )
    records[candidate_path] = candidate_record
    results = evaluate_camera(records, settings=_settings(), validated=set())
    assert (candidate_path, 0) in results
    assert (candidate_path, 1) not in results
    assert results[(candidate_path, 0)]["level"] == "high"
    feature_box = [0.2, 0.2, 0.6, 0.6]
    feature_records = {}
    for index in range(3):
        path = tmp_path / f"feature_rule_{index}.png"
        feature_records[path] = {
            "检测框": [
                _empty_box(
                    feature_box,
                    event_id=f"feature-rule-{index}",
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        }
    feature_candidate = tmp_path / "feature_candidate.png"
    feature_records[feature_candidate] = {
        "检测框": [
            _box(
                feature_box,
                raw_embedding=[1.0, 0.0, 0.0],
                background_embedding=[0.0, 1.0, 0.0],
            )
        ]
    }
    feature_conflict = tmp_path / "feature_conflict.png"
    feature_records[feature_conflict] = {
        "检测框": [
            _box(
                feature_box,
                raw_embedding=[0.0, 0.0, 1.0],
                background_embedding=[0.0, 1.0, 0.0],
            )
        ]
    }
    feature_rules = []
    feature_results = evaluate_camera(
        feature_records,
        settings=_settings(),
        validated=set(),
        rules=feature_rules,
    )
    assert len(feature_rules) == 1
    assert feature_rules[0]["level"] == "high"
    assert (feature_candidate, 0) in feature_results
    assert feature_results[(feature_candidate, 0)]["level"] == "high"
    assert (feature_conflict, 0) not in feature_results


def test_archived_rule_prototype_restores_without_evidence_and_json_round_trips(tmp_path):
    box = (100, 60, 180, 140)
    evidence_records = {}
    for index in range(4):
        path, record = _scene_record(
            tmp_path,
            f"archived_evidence_{index}.png",
            boxes=[box],
            targets=["red_square"],
            box_payloads=[_empty_box(box, event_id=f"archived-{index}")],
        )
        evidence_records[path] = record
    exported_rules = []
    evaluate_camera(
        evidence_records,
        settings=_settings(),
        validated=set(),
        rules=exported_rules,
    )
    assert len(exported_rules) == 1
    exported = exported_rules[0]
    prototype = exported["prototype"]
    assert len(prototype["bbox"]) == 4
    assert prototype["target_visual"]
    assert prototype["background_visual"]
    assert not any("image" in key for key in prototype)
    serialized = json.dumps(exported, ensure_ascii=False)
    archived = json.loads(serialized)
    candidate_path, candidate_record = _scene_record(
        tmp_path,
        "next_batch_candidate.png",
        boxes=[box],
        targets=["same_red_square"],
        box_payloads=[_box(box, event_id="next-batch")],
    )
    restored_rules = []
    results = evaluate_camera(
        {candidate_path: candidate_record},
        settings=_settings(archived_rules=[archived]),
        validated=set(),
        rules=restored_rules,
    )
    assert (candidate_path, 0) in results
    assert results[(candidate_path, 0)]["level"] == "high"
    assert results[(candidate_path, 0)]["rule_id"] == archived["rule_id"]
    assert results[(candidate_path, 0)]["events"] == 4
    assert results[(candidate_path, 0)]["evidence"] == archived["evidence"]
    assert len(restored_rules) == 1
    assert restored_rules[0]["rule_id"] == archived["rule_id"]
    assert "prototype" in restored_rules[0]


def test_archived_rule_applies_high_thresholds_positive_veto_and_forgetting(tmp_path):
    box = [0.2, 0.2, 0.6, 0.6]
    archived = {
        "rule_id": "fp-archived-feature",
        "level": "high",
        "events": 3,
        "score": 0.95,
        "reason": "历史高可信误检规则",
        "evidence": ["archived-a", "archived-b", "archived-c"],
        "prototype": {
            "bbox": box,
            "target_feature": [1.0, 0.0, 0.0],
            "target_visual": None,
            "background_feature": [0.0, 1.0, 0.0],
            "background_visual": None,
        },
    }
    borderline_candidate = tmp_path / "borderline.jpg"
    borderline_records = {
        borderline_candidate: {
            "检测框": [
                _box(
                    box,
                    raw_embedding=[0.7, 0.7, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        }
    }
    borderline_rules = []
    borderline_results = evaluate_camera(
        borderline_records,
        settings=_settings(archived_rules=[archived]),
        validated=set(),
        rules=borderline_rules,
    )
    assert (borderline_candidate, 0) in borderline_results
    assert borderline_results[(borderline_candidate, 0)]["rule_id"] == archived["rule_id"]
    assert borderline_results[(borderline_candidate, 0)]["level"] == "suspect"
    assert borderline_rules[0]["level"] == "high"
    positive_path = tmp_path / "positive.jpg"
    candidate_path = tmp_path / "candidate.jpg"
    protected_records = {
        positive_path: {
            "检测框": [
                _box(
                    box,
                    物种="岩羊",
                    feedback_status="confirmed",
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        },
        candidate_path: {
            "检测框": [
                _box(
                    box,
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        },
    }
    protected_rules = []
    protected_results = evaluate_camera(
        protected_records,
        settings=_settings(archived_rules=[archived]),
        validated=set(),
        rules=protected_rules,
    )
    assert (candidate_path, 0) not in protected_results
    assert (positive_path, 0) not in protected_results
    assert len(protected_rules) == 1
    assert protected_rules[0]["level"] == "suspect"
    forgotten_rules = []
    forgotten_results = evaluate_camera(
        protected_records,
        settings=_settings(archived_rules=[archived], ignored_evidence=["archived-b"]),
        validated=set(),
        rules=forgotten_rules,
    )
    assert forgotten_results == {}
    assert forgotten_rules == []


def test_match_context_image_cache_is_small_lru_and_video_frames_are_distinct(tmp_path, monkeypatch):
    video_path = tmp_path / "clip.mp4"
    video_path.write_bytes(b"placeholder")
    context = false_positive_match._MatchContext({})
    calls = []

    def fake_read(path, frame_index):
        calls.append((path, frame_index))
        return np.full((8, 8, 3), int(frame_index or 0) % 255, dtype=np.uint8)

    monkeypatch.setattr(context, "_read_frame_image", fake_read)

    def box_ref(path, frame_index):
        return false_positive_match._BoxRef(
            path,
            0,
            {"边界框": [0, 0, 1, 1], "frame_index": frame_index},
            {"media_type": "video", "frame_index": frame_index},
        )

    first = context.reduced_image(box_ref(video_path, 0))
    second = context.reduced_image(box_ref(video_path, 1))
    repeated = context.reduced_image(box_ref(video_path, 0))
    assert calls == [(video_path, 0), (video_path, 1)]
    assert np.array_equal(first, repeated)
    assert not np.array_equal(first, second)
    for index in range(20):
        path = tmp_path / f"clip_{index}.mp4"
        path.write_bytes(b"placeholder")
        context.reduced_image(box_ref(path, index))
    assert len(context.image_cache) <= 12


def test_strip_false_positive_markers_is_copy_on_write(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    photo = tmp_path / "camera" / "one.jpg"
    untouched = _box([10, 10, 50, 50])
    original = {
        "检测框": [
            _box([10, 10, 50, 50], false_positive={"exclude": True}),
            untouched,
        ]
    }
    cleaned = strip_false_positive_markers(original)
    assert cleaned is not original
    assert cleaned["检测框"] is not original["检测框"]
    assert "false_positive" not in cleaned["检测框"][0]
    assert original["检测框"][0]["false_positive"] == {"exclude": True}
    assert cleaned["检测框"][1] == untouched
    assert cleaned["检测框"][1] is not untouched
    plain = {"检测框": [_box([10, 10, 50, 50])]}
    assert strip_false_positive_markers(plain) is plain

    projected = false_positive_memory.annotate_records({photo: original}, set())
    assert "false_positive" not in projected[photo]["检测框"][0]
    assert "false_positive" in original["检测框"][0]


def test_annotate_records_progress_uses_each_camera_file_count(tmp_path, monkeypatch):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    first = tmp_path / "first"
    second = tmp_path / "second"
    records = {
        **{first / f"{index}.jpg": _record() for index in range(2)},
        **{second / f"{index}.jpg": _record() for index in range(3)},
    }
    calls = []
    false_positive_memory.annotate_records(
        records,
        set(),
        progress=lambda done, total: calls.append((done, total)),
    )
    assert (0, 2) in calls and (2, 2) in calls
    assert (0, 3) in calls and (3, 3) in calls
    assert all(total in {2, 3} for _, total in calls)


def test_evaluate_camera_reports_file_progress(tmp_path):
    box = [0.2, 0.2, 0.6, 0.6]
    records = {}
    for index in range(4):
        path = tmp_path / f"evidence_{index}.jpg"
        records[path] = {
            "检测框": [
                _empty_box(
                    box,
                    event_id=f"progress-{index}",
                    empty_review_version=2,
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        }
    candidate = tmp_path / "candidate.jpg"
    records[candidate] = {
        "检测框": [
            _box(
                box,
                event_id="progress-candidate",
                raw_embedding=[1.0, 0.0, 0.0],
                background_embedding=[0.0, 1.0, 0.0],
            )
        ]
    }
    calls = []
    results = evaluate_camera(
        records,
        settings=_settings(),
        validated=set(),
        progress=lambda done, total: calls.append((done, total)),
    )
    assert (candidate, 0) in results
    assert calls
    assert calls[0] == (0, len(records))
    assert calls[-1] == (len(records), len(records))
    assert all(isinstance(done, int) and isinstance(total, int) for done, total in calls)
    assert all(total == len(records) for _, total in calls)
    assert [done for done, _ in calls] == sorted(done for done, _ in calls)
    assert any(0 < done < len(records) for done, _ in calls)


def test_evaluate_camera_cancels_before_further_descriptor_images(tmp_path, monkeypatch):
    box = [0.2, 0.2, 0.6, 0.6]
    records = {}
    for index in range(3):
        path = tmp_path / f"visual_{index}.jpg"
        path.write_bytes(b"placeholder")
        records[path] = {
            "检测框": [
                _empty_box(
                    box,
                    event_id=f"visual-{index}",
                    empty_review_version=2,
                )
            ]
        }
    state = {"cancelled": False}
    reduced = []

    def fake_reduce(source):
        reduced.append(source)
        state["cancelled"] = True
        return (WIDTH, HEIGHT), np.zeros((8, 8, 3), dtype=np.uint8)

    monkeypatch.setattr(false_positive_match, "_reduce_photo", fake_reduce)
    with pytest.raises(RuntimeError, match=r"^Preview scan superseded$"):
        evaluate_camera(
            records,
            settings=_settings(),
            validated=set(),
            cancelled=lambda: state["cancelled"],
        )
    assert reduced == [sorted(records)[0]]


def test_match_context_checks_cancellation_before_video_frame(tmp_path, monkeypatch):
    video = tmp_path / "clip.mp4"
    video.write_bytes(b"placeholder")
    record = {
        "media_type": "video",
        "检测框": [_box([0.2, 0.2, 0.6, 0.6], frame_index=0)],
    }
    context = false_positive_match._MatchContext({video: record})
    context._cancelled = lambda: True
    calls = []
    monkeypatch.setattr(
        context,
        "_read_frame_image",
        lambda *args: calls.append(args),
    )
    ref = false_positive_match._BoxRef(
        video,
        0,
        record["检测框"][0],
        record,
    )
    with pytest.raises(RuntimeError, match=r"^Preview scan superseded$"):
        context.reduced_image(ref)
    assert calls == []


def test_annotate_records_cancellation_skips_rule_store_and_passes_callbacks(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    camera = tmp_path / "camera"
    box = [0.2, 0.2, 0.6, 0.6]
    records = {}
    for index in range(3):
        records[camera / f"empty_{index}.jpg"] = {
            "检测框": [
                _empty_box(
                    box,
                    event_id=f"stored-{index}",
                    empty_review_version=2,
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        }
    state = {"cancelled": False}
    seen = {}
    original_evaluate = false_positive_match.evaluate_camera
    original_load = false_positive_memory._load
    loads = []
    stores = []

    def evaluate_then_cancel(items, **kwargs):
        seen.update(kwargs)
        results = original_evaluate(items, **kwargs)
        state["cancelled"] = True
        return results

    def tracked_load(path):
        loads.append(path)
        return original_load(path)

    def tracked_store(*args, **kwargs):
        stores.append((args, kwargs))
        return True

    cancelled = lambda: state["cancelled"]
    progress_calls = []
    progress = lambda done, total: progress_calls.append((done, total))
    monkeypatch.setattr(false_positive_match, "evaluate_camera", evaluate_then_cancel)
    monkeypatch.setattr(false_positive_memory, "_load", tracked_load)
    monkeypatch.setattr(false_positive_memory, "_store", tracked_store)
    with pytest.raises(RuntimeError, match=r"^Preview scan superseded$"):
        false_positive_memory.annotate_records(
            records,
            set(),
            cancelled=cancelled,
            progress=progress,
        )
    assert seen["cancelled"] is cancelled
    assert seen["progress"] is progress
    assert loads == [camera]
    assert stores == []
    assert all(total == len(records) for _, total in progress_calls)
    assert progress_calls[-1] == (len(records), len(records))


def test_annotate_records_progress_total_uses_camera_files_for_sparse_matching(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    camera = tmp_path / "camera"
    box = [0.2, 0.2, 0.6, 0.6]
    records = {
        camera / f"empty_{index}.jpg": {
            "检测框": [
                _empty_box(
                    box,
                    event_id=f"sparse-{index}",
                    empty_review_version=2,
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        }
        for index in range(3)
    }
    records[camera / "no_boxes.jpg"] = _record()
    calls = []
    false_positive_memory.annotate_records(
        records,
        set(),
        progress=lambda done, total: calls.append((done, total)),
    )
    assert calls
    assert all(total == len(records) for _, total in calls)
    assert calls[-1] == (len(records), len(records))


def test_annotate_records_does_not_swallow_superseded_check_current(
    tmp_path, monkeypatch,
):
    monkeypatch.setenv("NERI_DINO_STATE_DIR", str(tmp_path / "state"))
    camera = tmp_path / "camera"
    box = [0.2, 0.2, 0.6, 0.6]
    records = {
        camera / f"empty_{index}.jpg": {
            "检测框": [
                _empty_box(
                    box,
                    event_id=f"superseded-{index}",
                    empty_review_version=2,
                    raw_embedding=[1.0, 0.0, 0.0],
                    background_embedding=[0.0, 1.0, 0.0],
                )
            ]
        }
        for index in range(3)
    }
    checks = []
    stores = []

    def check_current():
        checks.append(True)
        raise RuntimeError("Preview scan superseded")

    monkeypatch.setattr(
        false_positive_memory,
        "_store",
        lambda *args, **kwargs: stores.append((args, kwargs)) or True,
    )
    with pytest.raises(RuntimeError, match=r"^Preview scan superseded$"):
        false_positive_memory.annotate_records(
            records,
            set(),
            check_current=check_current,
        )
    assert checks == [True]
    assert stores == []
