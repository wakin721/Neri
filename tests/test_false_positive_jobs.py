"""Background false-positive search jobs, cancellation races, and routes."""
from __future__ import annotations

import threading
import time
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from system.backend import false_positive_jobs, false_positive_review
from system.backend.dino_feedback_api import dino_feedback_router
from system.backend.false_positive_jobs import (
    FalsePositiveSearchJobs,
    JobNotFound,
    SearchCancelled,
    SearchCapacityError,
)


FP = "/api/dino/feedback/false-positives/"


class FakeClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def request_body(tmp_path, *, scope: str = "camera", burst_paths=None) -> dict:
    return {
        "input_path": str(tmp_path),
        "file_path": str(tmp_path / "seed.jpg"),
        "classification_model_path": str(tmp_path / "model.neri.json"),
        "observation_id": "seed-observation",
        "bbox": [10.0, 20.0, 30.0, 40.0],
        "scope": scope,
        "burst_paths": burst_paths or [],
    }


def wait_for(predicate, *, timeout: float = 5.0, interval: float = 0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition was not met before timeout")


def wait_terminal(client, job_id: str, *, timeout: float = 5.0) -> dict:
    def poll():
        response = client.get(FP + "search/" + job_id)
        assert response.status_code == 200, response.text
        payload = response.json()
        return payload if payload["state"] != "running" else None

    return wait_for(poll, timeout=timeout)


@pytest.fixture
def make_manager(monkeypatch):
    managers: list[FalsePositiveSearchJobs] = []

    def factory(**kwargs):
        clock = kwargs.pop("clock", FakeClock())
        manager = FalsePositiveSearchJobs(clock=clock, **kwargs)
        managers.append(manager)
        monkeypatch.setattr(
            false_positive_jobs,
            "get_job_manager",
            lambda manager=manager: manager,
        )
        return manager, clock

    yield factory
    for manager in managers:
        manager.close(wait=True)


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(dino_feedback_router())
    with TestClient(app) as test_client:
        yield test_client


def test_camera_search_runs_in_background_and_reports_global_progress(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager()
    progressed = threading.Event()
    release = threading.Event()
    calls = {}

    def fake_preview(request, *, progress, cancelled, photos_only, inventory):
        calls["scope"] = request.scope
        calls["thread"] = threading.current_thread().name
        inventory(2562, 853)
        progress("正在提取照片特征", 2, 6, 0.25)
        progress("照片候选已就绪", 2, 2, 0.5, photos_ready=True, photo_count=3)
        progressed.set()
        assert release.wait(5)
        assert cancelled() is False
        assert photos_only() is False
        progress("正在生成视频预览", 6, 6, 0.95, photos_ready=True, photo_count=3)
        return {
            "review_id": "review-bg",
            "candidates": [{"observation_id": "other-box", "seed": False}],
        }

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    response = client.post(FP + "search", json=request_body(tmp_path))
    assert response.status_code == 200, response.text
    initial = response.json()
    job_id = initial["job_id"]
    assert job_id
    assert initial == {
        "job_id": job_id,
        "state": "running",
        "phase": "准备查找相似框",
        "completed": 0,
        "total": 0,
        "progress": 0.0,
        "photos_ready": False,
        "photo_count": 0,
    }

    assert progressed.wait(5)
    running = client.get(FP + "search/" + job_id)
    assert running.status_code == 200
    running_payload = running.json()
    assert running_payload["state"] == "running"
    assert running_payload["phase"] == "照片候选已就绪"
    assert running_payload["completed"] == 2
    assert running_payload["total"] == 2
    assert running_payload["progress"] == 0.5
    assert running_payload["photos_ready"] is True
    assert running_payload["photo_count"] == 3
    assert running_payload["camera_photo_total"] == 2562
    assert running_payload["camera_video_total"] == 853
    assert "result" not in running_payload
    assert "error" not in running_payload

    release.set()
    done = wait_terminal(client, job_id)
    assert done["state"] == "done"
    assert done["phase"] == "查找完成"
    assert done["completed"] == 6
    assert done["total"] == 6
    assert done["progress"] == 1.0
    assert done["photos_ready"] is True
    assert done["photo_count"] == 3
    assert done["camera_photo_total"] == 2562
    assert done["camera_video_total"] == 853
    assert done["result"] == {
        "review_id": "review-bg",
        "candidates": [{"observation_id": "other-box", "seed": False}],
    }
    assert "error" not in done
    assert calls["scope"] == "camera"
    assert calls["thread"].startswith("neri-fp-search")


def test_burst_search_stays_synchronous_and_review_route_is_unchanged(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager()
    called_threads = []

    def fake_preview(request, *, progress=None, cancelled=None, photos_only=None, inventory=None):
        called_threads.append(threading.current_thread().name)
        if progress is not None:
            progress("处理连拍", 1, 1, 1.0)
        return {
            "review_id": f"burst-{len(called_threads)}",
            "candidates": [{"observation_id": "burst-box"}],
        }

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    burst_paths = [str(tmp_path / "seed.jpg"), str(tmp_path / "next.jpg")]
    body = request_body(tmp_path, scope="burst", burst_paths=burst_paths)

    direct = client.post(FP + "review", json=body)
    assert direct.status_code == 200, direct.text
    assert direct.json() == {
        "review_id": "burst-1",
        "candidates": [{"observation_id": "burst-box"}],
    }

    wrapped = client.post(FP + "search", json=body)
    assert wrapped.status_code == 200, wrapped.text
    payload = wrapped.json()
    assert payload["state"] == "done"
    assert payload["phase"] == "查找完成"
    assert payload["progress"] == 1.0
    assert payload["photos_ready"] is True
    assert payload["result"] == {
        "review_id": "burst-2",
        "candidates": [{"observation_id": "burst-box"}],
    }
    assert all(not name.startswith("neri-fp-search") for name in called_threads)


def test_cancel_race_discards_late_review_and_worker_error(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager()
    entered = threading.Event()
    release = threading.Event()
    worker_finished = threading.Event()
    discarded = []

    def fake_preview(request, *, progress, cancelled, photos_only, inventory):
        progress("正在收尾", 9, 10, 0.9, photos_ready=True, photo_count=4)
        entered.set()
        try:
            assert release.wait(5)
            assert cancelled() is True
            return {"review_id": "late-review", "candidates": []}
        finally:
            worker_finished.set()

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    monkeypatch.setattr(
        false_positive_review,
        "discard_review",
        lambda review_id: discarded.append(review_id) or {"discarded": True},
    )

    started = client.post(FP + "search", json=request_body(tmp_path))
    assert started.status_code == 200
    job_id = started.json()["job_id"]
    assert entered.wait(5)
    cancelled = client.delete(FP + "search/" + job_id)
    assert cancelled.status_code == 200
    payload = cancelled.json()
    assert payload["state"] == "cancelled"
    assert payload["phase"] == "已取消"
    assert payload["photos_ready"] is True
    assert payload["photo_count"] == 4
    assert "result" not in payload
    assert "error" not in payload

    release.set()
    assert worker_finished.wait(5)
    wait_for(lambda: discarded == ["late-review"])
    after = client.get(FP + "search/" + job_id).json()
    assert after["state"] == "cancelled"
    assert "result" not in after
    assert "error" not in after
    assert discarded == ["late-review"]


def test_search_cancelled_exception_completes_as_cancelled(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager(max_workers=1)
    entered = threading.Event()
    discarded = []

    def fake_preview(request, *, progress, cancelled, photos_only, inventory):
        entered.set()
        while not cancelled():
            time.sleep(0.005)
        raise SearchCancelled("用户取消")

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    monkeypatch.setattr(
        false_positive_review,
        "discard_review",
        lambda review_id: discarded.append(review_id) or {"discarded": True},
    )

    started = client.post(FP + "search", json=request_body(tmp_path))
    job_id = started.json()["job_id"]
    assert entered.wait(5)
    cancelled = client.delete(FP + "search/" + job_id)
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == "cancelled"
    queue_drain = false_positive_jobs.get_job_manager()._executor.submit(lambda: None)
    queue_drain.result(timeout=5)
    assert false_positive_jobs.get_job_manager().get(job_id)["state"] == "cancelled"
    assert discarded == []


def test_cancelled_search_ignores_late_preview_error(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager(max_workers=1)
    entered = threading.Event()
    release = threading.Event()

    def fake_preview(request, *, progress, cancelled, photos_only, inventory):
        entered.set()
        assert release.wait(5)
        raise ValueError("late failure")

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    started = client.post(FP + "search", json=request_body(tmp_path))
    job_id = started.json()["job_id"]
    assert entered.wait(5)
    assert client.delete(FP + "search/" + job_id).json()["state"] == "cancelled"
    release.set()
    queue_drain = false_positive_jobs.get_job_manager()._executor.submit(lambda: None)
    queue_drain.result(timeout=5)
    after = client.get(FP + "search/" + job_id).json()
    assert after["state"] == "cancelled"
    assert "error" not in after
    assert "result" not in after


def test_delete_completed_job_discards_review_and_is_idempotent(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager()
    discarded = []
    monkeypatch.setattr(
        false_positive_review,
        "preview_review",
        lambda request, **kwargs: {
            "review_id": "finished-review",
            "candidates": [],
        },
    )
    monkeypatch.setattr(
        false_positive_review,
        "discard_review",
        lambda review_id: discarded.append(review_id) or {"discarded": True},
    )

    started = client.post(FP + "search", json=request_body(tmp_path))
    job_id = started.json()["job_id"]
    done = wait_terminal(client, job_id)
    assert done["state"] == "done"
    assert done["result"]["review_id"] == "finished-review"

    first_delete = client.delete(FP + "search/" + job_id)
    assert first_delete.status_code == 200
    payload = first_delete.json()
    assert payload["state"] == "cancelled"
    assert payload["phase"] == "已取消"
    assert "result" not in payload
    assert discarded == ["finished-review"]

    second_delete = client.delete(FP + "search/" + job_id)
    assert second_delete.status_code == 200
    assert second_delete.json()["state"] == "cancelled"
    assert discarded == ["finished-review"]
    assert client.get(FP + "search/" + job_id).json()["state"] == "cancelled"


def test_photos_request_only_takes_effect_after_photos_ready(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager()
    entered = threading.Event()
    allow_ready = threading.Event()
    observed = {}

    def fake_preview(request, *, progress, cancelled, photos_only, inventory):
        progress("正在分析照片", 1, 4, 0.1)
        observed["before_ready"] = photos_only()
        entered.set()
        assert allow_ready.wait(5)
        progress("照片候选已就绪", 2, 2, 0.5, photos_ready=True, photo_count=4)
        observed["after_ready"] = photos_only()
        progress("跳过视频预览", 2, 2, 0.75, photos_ready=True, photo_count=4)
        return {"review_id": "photos-review", "candidates": []}

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    started = client.post(FP + "search", json=request_body(tmp_path))
    job_id = started.json()["job_id"]
    assert entered.wait(5)

    requested = client.post(FP + "search/" + job_id + "/photos")
    assert requested.status_code == 200
    requested_payload = requested.json()
    assert requested_payload["state"] == "running"
    assert requested_payload["photos_ready"] is False
    assert "result" not in requested_payload

    allow_ready.set()
    done = wait_terminal(client, job_id)
    assert done["state"] == "done"
    assert observed == {"before_ready": False, "after_ready": True}
    assert done["photos_ready"] is True
    assert done["photo_count"] == 4
    assert done["result"]["review_id"] == "photos-review"

    after_done = client.post(FP + "search/" + job_id + "/photos")
    assert after_done.status_code == 200
    assert after_done.json()["state"] == "done"
    assert after_done.json()["result"]["review_id"] == "photos-review"


def test_preview_error_is_reported_without_result(
    client, tmp_path, make_manager, monkeypatch
):
    make_manager()

    def fake_preview(request, *, progress, cancelled, photos_only, inventory):
        raise ValueError("目标位置已改变")

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    started = client.post(FP + "search", json=request_body(tmp_path))
    assert started.status_code == 200
    job_id = started.json()["job_id"]
    failed = wait_terminal(client, job_id)
    assert failed["state"] == "error"
    assert failed["phase"] == "查找失败"
    assert failed["error"] == "目标位置已改变"
    assert "result" not in failed


def test_missing_jobs_return_404(client, make_manager):
    make_manager()
    assert client.get(FP + "search/missing").status_code == 404
    assert client.delete(FP + "search/missing").status_code == 404
    assert client.post(FP + "search/missing/photos").status_code == 404


def test_manager_limits_concurrency_and_reaps_terminal_proposals(
    tmp_path, monkeypatch
):
    clock = FakeClock()
    manager = FalsePositiveSearchJobs(
        max_workers=1,
        max_active=2,
        terminal_ttl=10.0,
        max_terminal=1,
        clock=clock,
    )
    first_release = threading.Event()
    guard = threading.Lock()
    active = 0
    max_active = 0
    started = []
    discarded = []

    def fake_preview(request, *, progress, cancelled, photos_only, inventory):
        nonlocal active, max_active
        with guard:
            index = len(started)
            started.append(index)
            active += 1
            max_active = max(max_active, active)
        try:
            if index == 0:
                assert first_release.wait(5)
            return {"review_id": f"review-{index}", "candidates": []}
        finally:
            with guard:
                active -= 1

    monkeypatch.setattr(false_positive_review, "preview_review", fake_preview)
    monkeypatch.setattr(
        false_positive_review,
        "discard_review",
        lambda review_id: discarded.append(review_id) or {"discarded": True},
    )

    try:
        request = SimpleNamespace(**request_body(tmp_path))
        first = manager.start(request)
        second = manager.start(request)
        assert first["state"] == "running"
        assert second["state"] == "running"
        with pytest.raises(SearchCapacityError):
            manager.start(request)

        first_release.set()

        def second_done():
            try:
                payload = manager.get(second["job_id"])
            except JobNotFound:
                return None
            return payload if payload["state"] == "done" else None

        wait_for(second_done)
        wait_for(lambda: "review-0" in discarded)
        assert max_active == 1
        assert started == [0, 1]
        with pytest.raises(JobNotFound):
            manager.get(first["job_id"])
        assert manager.get(second["job_id"])["state"] == "done"

        clock.advance(10.1)
        with pytest.raises(JobNotFound):
            manager.get(second["job_id"])
        wait_for(lambda: "review-1" in discarded)
    finally:
        manager.close(wait=True)
