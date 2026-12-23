"""File identity and concurrent callers of the shared model digest cache."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
import threading

import pytest

from system.dinov3 import encoder, tensorrt_video


def test_replaced_asset_invalidates_both_loaders(tmp_path):
    path = tmp_path / "weights.bin"
    path.write_bytes(b"first")
    stamp = path.stat()
    before = encoder.asset_version(path)
    assert tensorrt_video._sha256(path) == hashlib.sha256(b"first").hexdigest()
    replacement = tmp_path / "new"
    replacement.write_bytes(b"other")
    os.utime(replacement, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    replacement.replace(path)
    assert path.stat().st_mtime_ns == stamp.st_mtime_ns
    assert encoder.asset_version(path) != before
    expected = hashlib.sha256(b"other").hexdigest()
    assert encoder.sha256(path) == tensorrt_video._sha256(path) == expected


def test_digest_not_cached_if_file_changes_while_reading(tmp_path, monkeypatch):
    path = tmp_path / "encoder.bin"
    path.write_bytes(b"before")
    digest = hashlib.file_digest

    def append_during_read(stream, algorithm):
        result = digest(stream, algorithm)
        with path.open("ab") as other:
            other.write(b"-changed")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(hashlib, "file_digest", append_during_read)
        with pytest.raises(OSError, match="changed during verification"):
            encoder.sha256(path)
    assert encoder.sha256(path) == hashlib.sha256(b"before-changed").hexdigest()


def test_parallel_cold_loads_read_asset_once(tmp_path, monkeypatch):
    path = tmp_path / "encoder.bin"
    data = b"weights" * 100000
    path.write_bytes(data)
    digest = hashlib.file_digest
    calls = []
    start = threading.Barrier(6)

    def counted(stream, algorithm):
        calls.append(stream.name)
        return digest(stream, algorithm)

    def load(_):
        start.wait(timeout=10)
        return encoder.sha256(path)

    monkeypatch.setattr(hashlib, "file_digest", counted)
    with ThreadPoolExecutor(max_workers=6) as pool:
        assert list(pool.map(load, range(6))) == [hashlib.sha256(data).hexdigest()] * 6
    assert len(calls) == 1
