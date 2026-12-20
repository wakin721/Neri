from pathlib import Path

import pytest

from system.backend.preview_directories import preview_directories


def touch(root: Path, relative: str):
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    return path


def test_directory_index_omits_ancestors_and_non_media_folders(tmp_path):
    touch(tmp_path, 'root.jpg')
    touch(tmp_path, '2021/site/overview.jpg')
    first = touch(tmp_path, '2021/site/2/photo.JPG').parent
    second = touch(tmp_path, '2021/site/10/video.MP4').parent
    touch(tmp_path, '2021/site/2/cache/detections.db')
    touch(tmp_path, 'reports/readme.txt')
    (tmp_path / 'empty').mkdir()
    assert set(preview_directories(str(tmp_path))) == {str(first), str(second)}
    assert preview_directories(str(first)) == []


def test_directory_index_refreshes_after_media_move(tmp_path):
    original = touch(tmp_path, 'camera/photo.jpg')
    assert preview_directories(str(tmp_path)) == [str(original.parent)]
    nested = touch(tmp_path, 'camera/new/photo.jpg')
    assert preview_directories(str(tmp_path)) == [str(nested.parent)]
    nested.unlink()
    assert preview_directories(str(tmp_path)) == [str(original.parent)]


def test_directory_index_rejects_missing_root(tmp_path):
    with pytest.raises(ValueError, match='输入文件夹不存在'):
        preview_directories(str(tmp_path / 'missing'))


def test_unreadable_child_does_not_hide_other_cameras(tmp_path, monkeypatch):
    import system.backend.preview_directories as module

    accessible = touch(tmp_path, 'good/photo.jpg').parent
    blocked = touch(tmp_path, 'blocked/photo.jpg').parent
    scandir = module.os.scandir

    def guarded(path):
        if Path(path) == blocked:
            raise PermissionError('blocked')
        return scandir(path)

    monkeypatch.setattr(module.os, 'scandir', guarded)
    assert preview_directories(str(tmp_path)) == [str(accessible)]


@pytest.mark.parametrize(
    "first_background,second_background,expected_status",
    [(True, False, 200), (False, True, 200),
     (False, False, 409), (True, True, 409)],
)
def test_preview_requests_cancel_only_their_own_lane(
    monkeypatch, first_background, second_background, expected_status,
):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event

    from fastapi.testclient import TestClient
    from system.backend import main_core_legacy as backend

    started = Event()
    release = Event()

    def preview(input_path, output_dir, *, include_cached, cancelled):
        if input_path == "parent":
            started.set()
            assert release.wait(5), "The test must release the pending scan"
            if cancelled():
                raise RuntimeError("Preview scan superseded")
        return []

    monkeypatch.setattr(backend, "preview_media_items", preview)
    client = TestClient(backend.app)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            pending = executor.submit(
                client.get, "/api/preview",
                params={"input_path": "parent", "background": str(first_background).lower()},
            )
            try:
                assert started.wait(5), "The first request must still be scanning"
                response = client.get(
                    "/api/preview",
                    params={"input_path": "child", "background": str(second_background).lower()},
                )
                assert response.status_code == 200
            finally:
                release.set()
            assert pending.result(timeout=5).status_code == expected_status
    finally:
        client.close()


def test_same_directory_joins_and_switch_cancels_without_waiting_for_another_get(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from time import monotonic, sleep
    from fastapi.testclient import TestClient
    from system.backend import main_core_legacy as backend

    started, stopped = Event(), Event()
    calls = []

    def read(path, output_dir, *, include_cached, cancelled, progress, defer_false_positives):
        assert defer_false_positives
        calls.append(path)
        progress("indexing", 23, 50)
        started.set()
        end = monotonic() + 5
        while not cancelled() and monotonic() < end:
            sleep(.005)
        if cancelled():
            stopped.set()
            raise RuntimeError("cancelled")
        return []

    monkeypatch.setattr(backend, "preview_media_items", read)
    with TestClient(backend.app) as client, ThreadPoolExecutor(2) as pool:
        def fetch(token):
            return client.get("/api/preview", params={
                "input_path": "camera", "scan_id": token, "defer_false_positives": True,
            })

        status = "/api/preview/progress"
        first = pool.submit(fetch, "first")
        assert started.wait(2)
        second = pool.submit(fetch, "second")
        for _ in range(100):
            response = client.get(status, params={"scan_id": "second"})
            if response.status_code == 200:
                break
            sleep(.005)
        assert response.json() == {"stage": "indexing", "processed": 23, "total": 50}
        client.delete(status, params={"scan_id": "first"})
        assert not stopped.is_set()
        client.delete(status, params={"scan_id": "second"})
        assert stopped.wait(2)
        assert first.result(timeout=2).status_code == second.result(timeout=2).status_code == 409
        assert calls == ["camera"]
        assert client.get(status, params={"scan_id": "second"}).status_code == 204
        client.delete(status, params={"scan_id": "late"})
        assert fetch("late").status_code == 409
        assert calls == ["camera"]
