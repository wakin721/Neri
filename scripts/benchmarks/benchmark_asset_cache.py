"""Time layered and concurrent SHA-256 checks on an unchanged local model."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
from threading import Barrier
from time import perf_counter

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from system.dinov3.encoder import sha256


def uncached(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def benchmark(path, workers, repeats):
    expected = uncached(path)
    sizes = {"uncached": workers, "cold": 1, "warm": 0}
    samples = {name: [] for name in sizes}
    reads = {name: [] for name in sizes}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(repeats + 1):
            order = list(sizes)
            for mode in order[i % 3:] + order[:i % 3]:
                sha256.cache_clear()
                if mode == "warm":
                    assert sha256(path) == expected
                before = sha256.cache_info().misses
                barrier = Barrier(workers + 1, timeout=30)

                def check():
                    barrier.wait()
                    return uncached(path) if mode == "uncached" else sha256(path)

                calls = [pool.submit(check) for _ in range(workers)]
                start = perf_counter()
                barrier.wait()
                results = [call.result() for call in calls]
                elapsed = (perf_counter() - start) * 1000
                count = workers if mode == "uncached" else sha256.cache_info().misses - before
                if results != [expected] * workers or count != sizes[mode]:
                    raise AssertionError(f"unexpected digest or read count: {mode} {count}")
                if i:
                    samples[mode].append(elapsed)
                    reads[mode].append(count)
    return dict(python=platform.python_version(), platform=platform.platform(),
                bytes=path.stat().st_size, sha256=expected, workers=workers,
                repeats=repeats, warmups=1, full_reads=reads, samples_ms=samples,
                median_ms={k: statistics.median(v) for k, v in samples.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT /
                        "res/model/cls/bundled/Neri1.2preview-litert-assets/encoder.tflite")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.workers <= 32 or args.repeats < 1:
        parser.error("workers must be 1..32, repeats must be positive")
    print(json.dumps(benchmark(args.model, args.workers, args.repeats), indent=2))
