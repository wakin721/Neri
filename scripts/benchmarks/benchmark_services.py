"""Local synthetic benchmarks for model distribution and training broker paths."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import platform
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server.training_broker.app as training_app
from server.model_distribution.service import DistributionService
from server.model_distribution.storage import RemoteEntry, UpstreamLink


class MemoryDrive:
    def __init__(self):
        self.files = {}
        self.sessions = {}
        self.cancelled = []
        self.folders = set()

    def mkdir(self, path):
        self.folders.add(path)

    def create_session(self, path, size):
        url = 'https://my.microsoftpersonalcontent.com/upload/' + str(len(self.sessions) + 1)
        self.sessions[url] = (path, size)
        return {'upload_url': url, 'chunk_size': 5242880}

    def stat(self, path):
        return {'size': self.files[path], 'is_dir': False} if path in self.files else None

    def delete(self, path):
        self.files.pop(path, None)

    def cancel(self, url):
        self.cancelled.append(url)


class CountingStore:
    def __init__(self):
        self.files = {
            '/Neri_Data/Model/detect/a.pt': {
                'data': b'aaa',
                'modified': '1',
            },
        }
        self.detect_lists = 0
        self.read_count = 0

    def list_dir(self, path):
        if path.endswith('/detect'):
            self.detect_lists += 1
        prefix = path.rstrip('/') + '/'
        rows = []
        for full, meta in self.files.items():
            if not full.startswith(prefix):
                continue
            rest = full[len(prefix):]
            if '/' not in rest:
                rows.append(RemoteEntry(rest, len(meta['data']), meta.get('modified'), False))
        return rows

    def stat(self, path):
        meta = self.files.get(path)
        if meta is None:
            return None
        return RemoteEntry(Path(path).name, len(meta['data']), meta.get('modified'), False)

    def resolve_link(self, path):
        return UpstreamLink('https://example.invalid/' + Path(path).name, {})

    def iter_bytes(self, link, range_header=None):
        self.read_count += 1
        name = Path(link.url).name
        for full, meta in self.files.items():
            if Path(full).name == name:
                yield meta['data']
                return
        raise KeyError(name)


def measure_broker_create(repeats: int, species_count: int):
    durations = []
    transactions = []
    revision_updates = []
    targets = []
    original = training_app.write_transaction

    for _ in range(repeats):
        species = [f'species-{index}' for index in range(species_count)]
        device_secret = 'd' * 43
        data = training_app.Submission(
            device_secret=device_secret,
            device_id=hashlib.sha256(device_secret.encode()).hexdigest()[:32],
            sample_id='a' * 32,
            revision=1,
            secret='s' * 43,
            species=species,
            image_bytes=1,
            annotation_bytes={name: 24 for name in species},
            classes_bytes={name: 16 for name in species},
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            config = training_app.BrokerConfig(
                state_dir=Path(temp_dir),
                requests_per_minute=1000,
                daily_ip_bytes=10**9,
                daily_total_bytes=10**9,
            )
            broker = training_app.Broker(config, MemoryDrive(), clock=lambda: 1000.0)
            tx_count = [0]
            statements = []

            @contextmanager
            def counted(path, *, timeout=5):
                tx_count[0] += 1
                with original(path, timeout=timeout) as db:
                    db.set_trace_callback(statements.append)
                    yield db

            with patch.object(training_app, 'write_transaction', counted):
                started = time.perf_counter()
                response = broker.create(data, 'client1')
                durations.append((time.perf_counter() - started) * 1000)
            targets.append(len(response['targets']))
            transactions.append(tx_count[0])
            revision_updates.append(sum(
                statement.lstrip().upper().startswith('UPDATE REVISIONS')
                for statement in statements
            ))

    return {
        'species': species_count,
        'targets': targets[0],
        'sqlite_transactions': transactions[0],
        'revision_target_updates': revision_updates[0],
        'median_ms': round(statistics.median(durations), 3),
    }


def measure_manifest_cache(repeats: int, queries: int):
    builds = []
    reads = []
    durations = []
    for _ in range(repeats):
        with tempfile.TemporaryDirectory() as temp_dir:
            store = CountingStore()
            service = DistributionService(
                Path(temp_dir),
                store,
                manifest_ttl_seconds=60,
                clock=lambda: 100.0,
            )
            started = time.perf_counter()
            snapshots = [service.manifest() for _ in range(queries)]
            durations.append((time.perf_counter() - started) * 1000)
            builds.append(store.detect_lists)
            reads.append(store.read_count)
            assert all(snapshot is snapshots[0] for snapshot in snapshots)

    return {
        'queries': queries,
        'manifest_builds': builds[0],
        'model_stream_reads': reads[0],
        'median_ms': round(statistics.median(durations), 3),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeats', type=int, default=15)
    parser.add_argument('--species', type=int, default=8)
    parser.add_argument('--queries', type=int, default=100)
    args = parser.parse_args()
    report = {
        'python': platform.python_version(),
        'broker_create': measure_broker_create(args.repeats, args.species),
        'manifest_cache': measure_manifest_cache(args.repeats, args.queries),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
