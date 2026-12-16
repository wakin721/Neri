"""Warm the same local cache used by camera review during recognition."""
from __future__ import annotations

from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import wraps
from io import BytesIO
import logging
from pathlib import Path
from threading import Lock

from . import false_positive_match as match
from . import false_positive_index as storage
from .false_positive_index import camera_index
from .false_positive_review import _camera_db, _sync_camera_index

log = logging.getLogger(__name__)


class _Cancelled(Exception):
    pass


def _optional(fn):
    @wraps(fn)
    def run(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except _Cancelled:
            return
        except Exception:
            log.warning("Review cache step %s failed", fn.__name__, exc_info=True)
    return run


def _geometry_record(path, data):
    # Keep box order (including invalid entries) and manual masks, without
    # keeping every camera's model scores and embeddings in memory twice.
    boxes = [None] * len(data["检测框"]) if isinstance(data["检测框"], list) else []
    for i, box in match._record_box_entries(data):
        boxes[i] = {
            "边界框": match._raw_bbox_values(box),
            "frame_index": match._frame_index(path, data, box),
            "false_positive_protected": match._manual_box(box),
        }
    record = {"检测框": boxes, "is_video": match._is_video(path, data)}
    size = match._MatchContext.record_dimensions(data)
    if size:
        record["width"], record["height"] = size
    return record


class ReviewPrebuilder:
    """One job, one bounded worker. Never write to the source database."""

    def __init__(self, cancelled):
        self.cancelled = cancelled
        self._lock = Lock()
        self._photos = OrderedDict()
        self._bytes = 0
        self._frames = OrderedDict()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="neri-review")
        self._pending = None

    def _check(self):
        if self.cancelled():
            raise _Cancelled

    @_optional
    def remember_photo(self, path, encoded, stamp):
        # Preload threads may run ahead of inference. Keep compressed bytes
        # only until boxes are known, so empty photos need no second decode.
        with self._lock:
            self._pop_photo(path)
            self._photos[Path(path)] = (encoded, stamp)
            self._bytes += len(encoded)
            while self._bytes > 64 * 1024 * 1024:
                self._bytes -= len(self._photos.popitem(last=False)[1][0])

    def _pop_photo(self, path):
        entry = self._photos.pop(Path(path), None)
        if entry:
            self._bytes -= len(entry[0])
        return entry

    @_optional
    def remember_frame(self, path, frame_index, bgr):
        self._frames[Path(path), frame_index] = match._reduce_frame(bgr)
        if len(self._frames) > 128:
            self._frames.popitem(last=False)

    @_optional
    def photos(self, items, collector):
        batch = defaultdict(list)
        for item in items:
            path = Path(item.path)
            with self._lock:
                entry = self._pop_photo(path)
            if entry and not item.error:
                boxes = [{"边界框": list(c.bbox)} for c in collector.get_crops_for_path(path)]
                if boxes:
                    encoded, stamp = entry
                    batch[path.parent].append((path, stamp, {"检测框": boxes}, encoded))
        if batch:
            self._submit(batch)

    @_optional
    def video(self, path, data, stamp):
        # Background masks include the other boxes in the whole video.
        frames = {k: self._frames.pop(k) for k in list(self._frames) if k[0] == path}
        if frames and stamp and data.get("检测框"):
            self._submit({path.parent: [(path, tuple(stamp), data, frames)]})

    def _submit(self, batch):
        if self._pending:
            self._pending.result()
        if not self.cancelled():
            self._pending = self._worker.submit(self._stage, batch)

    def _stage(self, batch):
        for directory, entries in batch.items():
            try:
                self._check()
                with camera_index(directory.resolve()) as index:
                    if index is None:
                        continue
                    dimensions = []
                    for path, stamp, data, source in entries:
                        self._check()
                        stat = path.stat()
                        if stamp != (stat.st_size, stat.st_mtime_ns):
                            continue
                        index.stamps[path] = stamp
                        if isinstance(source, bytes):
                            size = index.conn.execute(
                                "SELECT width,height FROM dimensions WHERE name=? AND size=? AND mtime=?",
                                (path.name, *stamp),
                            ).fetchone()
                            if not size:
                                size, image = match._reduce_photo(BytesIO(source))
                                dimensions.append((path.name, *stamp, *size))
                                source = {(path, None): image}
                            index.sizes[path] = size
                        self._warm(index, path, data, source)
                    with index.conn:
                        index.conn.executemany(
                            "INSERT OR REPLACE INTO dimensions VALUES(?,?,?,?,?)", dimensions,
                        )
            except _Cancelled:
                return
            except Exception:
                log.warning("Could not stage review features for %s", directory, exc_info=True)

    def _warm(self, index, path, data, images=None):
        # Release pixel and descriptor arrays after each file, even for
        # cameras with tens of thousands of frames.
        context = match._MatchContext({path: data})
        index.configure(context)
        for i, box in context.boxes(path, data):
            self._check()
            ref = match._BoxRef(path, i, box, data)
            if match._manual_box(box) or context.geometry(ref) is None:
                continue
            if isinstance(images, bytes):
                # A repeated run can reuse both dimensions and descriptors.
                # Only decode on a cache miss, e.g. if a neighbour moved.
                if index.get(ref, index.feature_key(context, ref)) is not None:
                    continue
                _, image = match._reduce_photo(BytesIO(images))
                images = {(path, None): image}
            if images is not None:
                key = context._image_cache_key(ref)
                if key not in images:
                    continue
                context._store_image(key, images[key])
            context._ensure_visual(ref)

    @_optional
    def finish(self, paths, report=lambda *_: None):
        """Reconcile provisional boxes with the committed sequence results."""
        if self._pending:
            self._pending.result()
        cameras = defaultdict(set)
        for path in paths:
            self._check()
            cameras[path.parent].add(path.name)
        for root, names in cameras.items():
            try:
                self._check()
                directory = root.resolve()
                db = _camera_db(directory)
                with camera_index(directory) as index:
                    if index is None:
                        continue

                    def prepare(records, validated):
                        for i, (path, data) in enumerate(records.items()):
                            if i % 64 == 0:
                                self._check()
                                report("核对相似框特征", i, len(records), None)
                            if path.name in names and path not in validated:
                                self._warm(index, path, data)
                        self._check()

                    _sync_camera_index(
                        index, directory, db, check=self._check, report=report,
                        prepare=prepare,
                    )
                    index.flush()
                    selected_rows = storage.read_db_rows(db, names=names)
                    current_names = {
                        name for name in selected_rows if directory / name in index.stamps
                    }
                    selected, selected_validated = storage.project_database_rows(
                        directory, selected_rows, current_names,
                    )
                    for path, data in selected.items():
                        self._check()
                        if path not in selected_validated:
                            self._warm(index, path, data)
                    if index.signature(db) != index.published_signature:
                        raise ValueError("Camera changed during review prebuild")
            except _Cancelled:
                return
            except Exception:
                log.warning("Could not prebuild camera review for %s", root, exc_info=True)

    @_optional
    def close(self):
        self._worker.shutdown(wait=True, cancel_futures=True)
        with self._lock:
            self._photos.clear()
            self._bytes = 0
        self._frames.clear()
