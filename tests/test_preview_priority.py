"""Concurrent foreground and root scans must make progress independently."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest
from fastapi.testclient import TestClient

from system.backend import preview_priority


def test_background_waits_for_last_foreground_even_on_error():
    reached = Event()

    def cancelled():
        reached.set()
        return False

    check = preview_priority.background_cancelled(cancelled)
    with ThreadPoolExecutor(max_workers=1) as pool:
        with preview_priority.foreground_scan():
            with pytest.raises(ValueError), preview_priority.foreground_scan():
                work = pool.submit(check)
                assert reached.wait(3)
                raise ValueError("failed preview")
            assert not work.done()
        assert work.result(timeout=3) is False


@pytest.mark.parametrize("cancel", [False, True])
def test_root_scan_yields_to_camera_and_can_be_cancelled(monkeypatch, cancel):
    from system.backend import main_core as backend

    root_started, camera_started = Event(), Event()
    checking, release = Event(), Event()

    def preview(path, output_dir, *, cancelled, progress, **kwargs):
        if path == "root":
            root_started.set()
            assert camera_started.wait(5)
            checking.set()
            if cancelled():
                raise RuntimeError("Preview scan superseded")
        else:
            progress("indexing", 0, 1)
            camera_started.set()
            assert release.wait(5)
        return []

    monkeypatch.setattr(backend, "preview_media_items", preview)
    client = TestClient(backend.app)
    root_id = f"root-{cancel}"

    def request(path, token, background):
        return client.get("/api/preview", params={
            "input_path": path, "scan_id": token, "background": background,
            "defer_false_positives": True,
        })

    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            root = pool.submit(request, "root", root_id, True)
            assert root_started.wait(5)
            camera = pool.submit(request, "camera", "visible", False)
            assert checking.wait(5)
            progress = client.get("/api/preview/progress", params={"scan_id": "visible"})
            assert progress.json() == {"stage": "indexing", "processed": 0, "total": 1}
            assert not root.done()
            if cancel:
                client.delete("/api/preview/progress", params={"scan_id": root_id})
                assert root.result(timeout=3).status_code == 409
        finally:
            release.set()
        assert camera.result(timeout=3).status_code == 200
        if not cancel:
            assert root.result(timeout=3).status_code == 200
