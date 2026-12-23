"""Exact sparse video sampling, recovery and stable parallel inference order."""
from fractions import Fraction
from pathlib import Path
import threading
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from system.backend import video_frames as vf


@pytest.fixture
def sparse_movie(tmp_path):
    av = pytest.importorskip("av")
    path = tmp_path / "采样.mp4"
    # Nonzero start, several GOPs and colored pixels (channel/range regressions).
    with av.open(str(path), "w") as output:
        stream = output.add_stream("mpeg4", rate=25)
        codec = stream.codec_context
        codec.width, codec.height = 128, 96
        codec.pix_fmt = "yuv420p"
        codec.gop_size = 12
        for i in range(101):
            pixels = np.full((96, 128, 3), (i + 20, 120, 230 - 2 * i), np.uint8)
            pixels[:, i:i+16] = (240, 15, 63)
            frame = av.VideoFrame.from_ndarray(pixels, format="bgr24")
            frame.pts = i + 5
            frame.time_base = Fraction(1, 25)
            output.mux(stream.encode(frame))
        output.mux(stream.encode())
    return path


def _opencv_reference(path, points):
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        expected = []
        for index in range(max(points) + 1):
            assert capture.grab()
            if index in points:
                ok, image = capture.retrieve()
                assert ok
                expected.append(image)
        return expected
    finally:
        capture.release()


def _unexpected(*args, **kwargs):
    pytest.fail("unexpected decoder")


def test_sparse_read_uses_pyav_and_matches_sequential_bgr(sparse_movie, monkeypatch):
    points = [0, 50, 100]
    expected = _opencv_reference(sparse_movie, points)
    monkeypatch.setattr(vf, "_open_video", _unexpected)
    frames = []
    info = vf.sample_video_frames(sparse_movie, 3, lambda *args: frames.append(args))
    assert info["frame_points"] == points
    assert (info["width"], info["height"], info["total_frames"], info["fps"]) == (128, 96, 101, 25)
    for n, (bgr, index, order, fps) in enumerate(frames):
        assert (index, order, fps) == (points[n], n, 25)
        np.testing.assert_array_equal(bgr, expected[n])


def test_narrow_mjpeg_frames_are_packed_for_review_digests(tmp_path, monkeypatch):
    import hashlib

    pytest.importorskip("av")
    path = tmp_path / "narrow.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (96, 64))
    assert writer.isOpened()
    try:
        for index in range(100):
            writer.write(np.full((64, 96, 3), (20, 50, index * 2), np.uint8))
    finally:
        writer.release()
    expected = _opencv_reference(path, [0, 50, 99])
    monkeypatch.setattr(vf, "_open_video", _unexpected)
    hashes = []

    def digest(bgr, *args):
        hashes.append(hashlib.sha256(memoryview(bgr)).digest())

    vf.sample_video_frames(path, 3, digest)
    assert hashes == [hashlib.sha256(memoryview(image)).digest() for image in expected]


@pytest.mark.parametrize("kind", ["missing", "seek", "timestamp", "dense"])
def test_opencv_recovery_never_repeats_a_frame(sparse_movie, monkeypatch, kind):
    opens = []
    original = vf._open_video
    sample = vf._sparse_frames

    def fallback(*args):
        opens.append(True)
        return original(*args)

    def interrupted(*args):
        frames = sample(*args)
        try:
            yield next(frames)
            if kind == "seek":
                raise OSError("seek failed")
            # An unverifiable timestamp ends the generator without a frame.
        finally:
            frames.close()

    monkeypatch.setattr(vf, "_open_video", fallback)
    if kind == "missing":
        monkeypatch.setattr(vf, "_pyav", lambda: None)
    elif kind != "dense":
        monkeypatch.setattr(vf, "_sparse_frames", interrupted)
    count = 8 if kind == "dense" else 3
    points = vf.fast_frame_points(101, count)
    frames = []
    info = vf.sample_video_frames(sparse_movie, count, lambda *args: frames.append(args))
    assert opens and info["frame_points"] == points
    assert [f[2] for f in frames] == list(range(count))
    for (bgr, index, _, _), expected in zip(frames, _opencv_reference(sparse_movie, points)):
        np.testing.assert_array_equal(bgr, expected)


def test_stride_uses_only_opencv(sparse_movie, monkeypatch):
    monkeypatch.setattr(vf, "_pyav", _unexpected)
    frames = []
    info = vf.sample_video_frames(sparse_movie, 3, lambda *args: frames.append(args), frame_stride=10)
    assert info["frame_points"] == list(range(0, 101, 10))
    assert len(frames) == 11


@pytest.mark.parametrize("case", ["variable-rate", "rotated", "corrupt", "off-target", "duration"])
def test_unverifiable_stream_does_not_emit_guessed_frames(case):
    rate = Fraction(25)
    stream = SimpleNamespace(
        average_rate=rate, base_rate=Fraction(30) if case == "variable-rate" else rate,
        time_base=Fraction(1, 1000), frames=101, start_time=0,
        duration=4010 if case == "duration" else 4040, codec_context=SimpleNamespace(),
    )

    class Container:
        streams = SimpleNamespace(video=[stream])

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def decode(self, selected):
            assert selected is stream
            yield SimpleNamespace(
                pts=4 if case == "off-target" else 0, time_base=stream.time_base,
                is_corrupt=case == "corrupt", format=SimpleNamespace(name="yuv420p"),
                color_range=1, interlaced_frame=False, rotation=90 if case == "rotated" else 0,
                side_data=[], to_ndarray=_unexpected,
            )

    fake_av = SimpleNamespace(open=lambda path: Container())
    assert list(vf._sparse_frames(fake_av, "clip.mp4", 3, 1)) == []


@pytest.mark.parametrize("kind", ["consumer", "cancel", "modified"])
def test_decoder_does_not_mask_cancellation_or_consumer_failure(sparse_movie, monkeypatch, kind):
    monkeypatch.setattr(vf, "_open_video", _unexpected)
    frames = []

    def emit(*args):
        frames.append(args[1])
        if kind == "consumer":
            raise ValueError("consumer rejected the frame")
        if kind == "modified" and len(frames) == 1:
            # Compare the source stamp without writing to the video stream.
            import os
            stat = sparse_movie.stat()
            os.utime(sparse_movie, ns=(stat.st_atime_ns, stat.st_mtime_ns + 2_000_000_000))

    def check():
        if kind == "cancel" and frames:
            raise vf.VideoPipelineCancelled("cancelled")

    error, message = {
        "consumer": (ValueError, "consumer rejected"),
        "cancel": (vf.VideoPipelineCancelled, "cancelled"),
        "modified": (RuntimeError, "源文件在解码期间已变化"),
    }[kind]
    with pytest.raises(error, match=message):
        vf.sample_video_frames(sparse_movie, 3, emit, check_cancelled=check)
    if kind != "modified":
        assert frames == [0]


def test_parallel_samples_are_batched_in_file_order_even_when_first_file_is_slow(monkeypatch):
    second_started = threading.Event()

    def sample(path, count, emit, **kwargs):
        index = int(path.stem)
        if index == 0:
            assert second_started.wait(3)
        for j in range(count):
            emit(np.full((8, 8, 3), index, np.uint8), j * 25, j, 25)
            if index == 1:
                second_started.set()
        return {"frame_points": [j * 25 for j in range(count)]}

    monkeypatch.setattr(vf, "sample_video_frames", sample)
    events = list(vf.prepared_video_batches(
        [Path(f"{i}.mov") for i in range(7)], sample_count=3, batch_size=4,
        workers=3, decoder_threads=1, preload=lambda frames: (frames,), buffer_bytes=1,
    ))
    results = [x for x in events if isinstance(x, vf.VideoSampleResult)]
    batches = [x.frames for x in events if isinstance(x, vf.PreparedVideoBatch)]
    assert [r.video_index for r in results if not r.error] == list(range(7))
    assert [len(b) for b in batches] == [4, 4, 4, 4, 4, 1]
    assert [(f.video_index, f.frame_order) for b in batches for f in b] == [
        (i, j) for i in range(7) for j in range(3)
    ]
