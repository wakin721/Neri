"""Shared camera database selection for rejection search, thumbnails and review."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing, contextmanager
from functools import lru_cache
import json
import logging
import os
from pathlib import Path
import sqlite3
from typing import Callable

from system.detection_db import DB_FILENAME, get_db_path

logger = logging.getLogger(__name__)


def _case_insensitive_paths() -> bool:
    return os.path.normcase("Aa") == os.path.normcase("aa")


def _filename_key(value: str) -> str:
    return os.path.normcase(value)


def _sql_filename_key(value):
    return _filename_key(value) if isinstance(value, str) else value


def _install_filename_key(conn: sqlite3.Connection) -> None:
    conn.create_function("neri_filename_key", 1, _sql_filename_key, deterministic=True)


def camera_databases(directory: Path) -> list[Path]:
    from .job_manager import _candidate_detection_dbs_for_roots

    return _candidate_detection_dbs_for_roots([directory], recursive=False, strict=True)


def discover_databases(
    root: Path, *, skipped_directories: list[Path] | None = None,
    media_stamps: dict[Path, int] | None = None,
    file_counts: dict[Path, int] | None = None,
    progress: Callable[[int], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> list[Path]:
    """Follow the same media scope as the job. Keep canonical rows ahead of archives."""
    from .job_manager import _is_generated_favorite_export_path
    from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS

    root = root.expanduser().resolve(strict=True)
    if _is_generated_favorite_export_path(root):
        return []
    if root.is_file():
        return camera_databases(root.parent)

    root_key = _filename_key(os.path.abspath(os.fspath(root)))
    skipped_keys: set[str] = set()

    def failed(exc: OSError):
        failed_path = Path(exc.filename) if exc.filename else root
        failed_key = _filename_key(os.path.abspath(os.fspath(failed_path)))
        if failed_key == root_key:
            raise OSError(f"无法扫描相似检索目录：{failed_path}") from exc
        if failed_key not in skipped_keys:
            skipped_keys.add(failed_key)
            if skipped_directories is not None:
                skipped_directories.append(failed_path)
            logger.warning("Skipping unreadable similar-search directory %s: %s", failed_path, exc)

    found = []
    extension_scope = None
    walked = 0
    for dirname, subdirs, filenames in os.walk(root, onerror=failed):
        if check_cancelled is not None:
            check_cancelled()
        folder = Path(dirname)
        subdirs[:] = sorted(
            child for child in subdirs
            if child not in {".git", "__pycache__"}
            and not _is_generated_favorite_export_path(folder / child)
            and not os.path.isjunction(folder / child)
        )
        # Reuse the directory listing for warm searches. Deleting a photo
        # changes the membership even when neither SQLite nor its WAL changes.
        previous_count = len(found)
        for name in sorted((f for f in filenames if f.lower().endswith(".db")),
                           key=lambda f: (os.path.normcase(f) != os.path.normcase(DB_FILENAME), f.casefold())):
            db = folder / name
            if not db.is_symlink() and db.is_file():
                found.append(db)
        if len(found) != previous_count:
            if extension_scope is None:
                extension_scope = SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS
            if media_stamps is not None:
                media_stamps[folder] = hash(frozenset(
                    name for name in filenames if name.lower().endswith(extension_scope)
                ))
            if file_counts is not None:
                file_counts[folder] = sum(
                    1 for name in filenames if name.lower().endswith(extension_scope)
                )
        walked += 1
        if progress is not None:
            progress(walked)
    return found


def _folder_names(folder: Path) -> dict[str, str]:
    with os.scandir(folder) as entries:
        return {_filename_key(entry.name): entry.name for entry in entries
                if entry.is_file(follow_symlinks=False)}


def _actual_media_path(path: Path) -> Path:
    if not _case_insensitive_paths():
        return path
    try:
        return path.expanduser().resolve(strict=True)
    except OSError:
        return path


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {r[0].casefold() for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name COLLATE NOCASE IN ('detections','validation')"
    )}


def _reader(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=3)


@lru_cache(maxsize=512)
def _archive_kind(path: Path, version: tuple) -> str:
    """Inspect a nonstandard DB only when its main file or WAL changes."""
    with closing(_reader(path)) as conn:
        tables = _tables(conn)
        if not tables:
            return "unrelated"
        for table, required in (
            ("detections", {"image_filename", "detection_json"}),
            ("validation", {"image_filename", "is_validated"}),
        ):
            if table in tables:
                columns = {r[1].casefold() for r in conn.execute(f"PRAGMA table_info({table})")}
                if not required <= columns:
                    return "unsupported"
        return "camera"


def search_databases(
    paths: Iterable[Path],
    stamp,
    *,
    progress: Callable[[int, int], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
):
    """Exclude unrelated writes from index invalidation. Retry read errors."""
    paths = list(paths)
    total = len(paths)
    tracked, usable, versions = [], [], []
    for index, path in enumerate(paths, 1):
        if check_cancelled is not None:
            check_cancelled()
        version = stamp(path)
        kind = "camera"
        if path.name.casefold() != DB_FILENAME.casefold():
            try:
                kind = _archive_kind(path, version)
            except (OSError, sqlite3.Error):
                # The regular reader reports unavailable databases and avoids
                # caching a transiently incomplete result.
                pass
        if kind == "unrelated":
            continue
        tracked.append(path)
        versions.append(version)
        if kind == "camera":
            usable.append(path)
        if progress is not None:
            progress(index, total)
    return tracked, usable, tuple(versions)


def _validation_rows(conn, names=None):
    if "validation" not in _tables(conn):
        return []
    if names is None:
        return conn.execute(
            "SELECT image_filename, is_validated FROM validation WHERE is_validated != 0"
        ).fetchall()
    values = sorted({str(name) for name in names if isinstance(name, str) and name})
    if not values:
        return []
    payload = json.dumps(values, ensure_ascii=False)
    rows = conn.execute(
        "SELECT image_filename, is_validated FROM validation "
        "WHERE image_filename IN (SELECT value FROM json_each(?))",
        (payload,),
    ).fetchall()
    if not _case_insensitive_paths():
        return rows
    wanted = {_filename_key(name) for name in values}
    found = {_filename_key(row[0]) for row in rows if isinstance(row[0], str)}
    missing = sorted(wanted - found)
    if not missing:
        return rows
    _install_filename_key(conn)
    extra = conn.execute(
        "SELECT image_filename, is_validated FROM validation "
        "WHERE neri_filename_key(image_filename) IN (SELECT value FROM json_each(?))",
        (json.dumps(missing, ensure_ascii=False),),
    ).fetchall()
    return [*rows, *extra]


def _matching_filenames(conn, table: str, names: Iterable[str]) -> list[str]:
    values = sorted({str(name) for name in names if isinstance(name, str) and name})
    if not values:
        return []
    payload = json.dumps(values, ensure_ascii=False)
    rows = conn.execute(
        f"SELECT image_filename FROM {table} "
        "WHERE image_filename IN (SELECT value FROM json_each(?))",
        (payload,),
    ).fetchall()
    found = [row[0] for row in rows if isinstance(row[0], str)]
    if not _case_insensitive_paths():
        return found
    wanted = {_filename_key(name) for name in values}
    seen = {_filename_key(name) for name in found}
    missing = sorted(wanted - seen)
    if not missing:
        return found
    _install_filename_key(conn)
    rows = conn.execute(
        f"SELECT image_filename FROM {table} "
        "WHERE neri_filename_key(image_filename) IN (SELECT value FROM json_each(?))",
        (json.dumps(missing, ensure_ascii=False),),
    ).fetchall()
    found.extend(row[0] for row in rows if isinstance(row[0], str))
    return found


def _read_rows(conn, names=None):
    tables = _tables(conn)
    if "detections" not in tables:
        return
    join = "validation" in tables
    sql = ("SELECT d.image_filename, d.detection_json, " + ("v.is_validated" if join else "NULL")
           + " FROM detections d")
    if join:
        sql += " LEFT JOIN validation v ON v.image_filename = d.image_filename"
    if names is None:
        rows = conn.execute(sql)
        if not (join and _case_insensitive_paths()):
            yield from rows
            return
        validation_flags = None
        for filename, raw, validated in rows:
            if validated is None and isinstance(filename, str):
                if validation_flags is None:
                    validation_flags = {
                        _filename_key(name): flag
                        for name, flag in conn.execute(
                            "SELECT image_filename, is_validated FROM validation"
                        )
                        if isinstance(name, str)
                    }
                validated = validation_flags.get(_filename_key(filename), validated)
            yield filename, raw, validated
        return
    values = sorted({str(name) for name in names if isinstance(name, str) and name})
    if not values:
        return
    payload = json.dumps(values, ensure_ascii=False)
    rows = conn.execute(
        sql + " WHERE d.image_filename IN (SELECT value FROM json_each(?))",
        (payload,),
    ).fetchall()
    if _case_insensitive_paths():
        wanted = {_filename_key(name) for name in values}
        found = {_filename_key(row[0]) for row in rows if isinstance(row[0], str)}
        missing = sorted(wanted - found)
        if missing:
            _install_filename_key(conn)
            extra = conn.execute(
                sql + " WHERE neri_filename_key(d.image_filename) IN (SELECT value FROM json_each(?))",
                (json.dumps(missing, ensure_ascii=False),),
            ).fetchall()
            rows.extend(extra)
    if rows and join and _case_insensitive_paths():
        unresolved = sorted({
            row[0] for row in rows if row[2] is None and isinstance(row[0], str) and row[0]
        })
        if unresolved:
            flags = {
                _filename_key(name): value
                for name, value in _validation_rows(conn, unresolved)
                if isinstance(name, str)
            }
            rows = [
                (
                    filename,
                    raw,
                    flags.get(_filename_key(filename), validated)
                    if isinstance(filename, str) else validated,
                )
                for filename, raw, validated in rows
            ]
    yield from rows


def _report_unreadable(path, skipped, exc):
    if path not in skipped:
        logger.warning("Skipping unreadable camera database %s: %s", path, exc)
        skipped.add(path)


def search_records(
    db_paths: Iterable[Path], *, only: Path | None, skipped: set[Path],
    total_files: int | None = None,
    progress: Callable[[int, int], None] | None = None,
    check_cancelled: Callable[[], None] | None = None,
) -> Iterator[tuple[Path, str]]:
    """Stream the first row for each local filename, including unlabelled legacy rows."""
    grouped = defaultdict(list)
    for db in db_paths:
        grouped[db.parent].append(db)
    if only is not None:
        only = _actual_media_path(only)
    total = max(0, int(total_files)) if total_files is not None else 0
    completed = 0

    def report() -> None:
        if progress is not None:
            reported = min(completed, total) if total > 0 else completed
            progress(reported, total)

    if progress is not None:
        report()
        from system.config import SUPPORTED_IMAGE_EXTENSIONS, SUPPORTED_VIDEO_EXTENSIONS
        media_extensions = SUPPORTED_IMAGE_EXTENSIONS + SUPPORTED_VIDEO_EXTENSIONS
    else:
        media_extensions = ()
    for folder, paths in grouped.items():
        if check_cancelled is not None:
            check_cancelled()
        ordered = sorted(paths, key=lambda db: db.name.casefold() != DB_FILENAME.casefold())
        names = {only.name} if only is not None else None
        # A separate validation-only database can mark a legacy row as reviewed.
        # A single database already joins its own validation table.
        protected = set()
        if len(ordered) > 1:
            for db in ordered:
                try:
                    with closing(_reader(db)) as conn:
                        for filename, validated in _validation_rows(conn, names):
                            if validated and isinstance(filename, str):
                                protected.add(_filename_key(filename))
                except (OSError, sqlite3.Error) as exc:
                    _report_unreadable(db, skipped, exc)
        seen: set[str] | None = set() if len(ordered) > 1 or _case_insensitive_paths() else None
        try:
            disk_names = _folder_names(folder) if only is None else {
                _filename_key(only.name): only.name
            }
        except OSError as exc:
            for db in ordered:
                _report_unreadable(db, skipped, exc)
            continue
        processed_media: set[str] = set()

        def count_file(key: str) -> None:
            nonlocal completed
            if progress is None or key in processed_media or key not in disk_names:
                return
            name = disk_names[key]
            if not name.lower().endswith(media_extensions):
                return
            processed_media.add(key)
            completed += 1
            report()

        for db in ordered:
            if check_cancelled is not None:
                check_cancelled()
            if db in skipped:
                continue
            try:
                with closing(_reader(db)) as conn:
                    conn.execute("BEGIN")
                    for filename, raw, validated in _read_rows(conn, names):
                        if check_cancelled is not None:
                            check_cancelled()
                        if not isinstance(filename, str) or not filename or Path(filename).name != filename:
                            continue
                        key = _filename_key(filename)
                        if key not in disk_names:
                            continue
                        count_file(key)
                        if seen is not None:
                            if key in seen:
                                continue
                            seen.add(key)
                        if len(ordered) > 1:
                            # An explicit reopen in the active camera takes
                            # precedence over an old archive's validation flag.
                            current = db.name.casefold() == DB_FILENAME.casefold()
                            if key in protected and not (current and validated is not None):
                                continue
                        if not validated and isinstance(raw, str):
                            yield folder / disk_names[key], raw
            except (OSError, sqlite3.Error) as exc:
                _report_unreadable(db, skipped, exc)
        if check_cancelled is not None:
            check_cancelled()
        if progress is not None:
            remaining = sum(
                1 for key, name in disk_names.items()
                if key not in processed_media and name.lower().endswith(media_extensions)
            )
            if remaining:
                completed += remaining
                report()


def _lookup_order(folder: Path) -> Iterator[Path]:
    # Most thumbnails need just one indexed lookup. Discover other databases
    # only after the normal one has no record for the requested media.
    canonical = Path(get_db_path(str(folder)))
    if canonical.is_symlink():
        raise ValueError("不可使用链接的标注数据库")
    if canonical.is_file():
        yield canonical
    for db in camera_databases(folder):
        if db != canonical:
            yield db


def review_json(path: Path) -> str:
    """Read the current geometry without creating an empty local database."""
    path = _actual_media_path(path)
    for db in _lookup_order(path.parent):
        try:
            with closing(_reader(db)) as conn:
                if "detections" not in _tables(conn):
                    continue
                row = conn.execute("SELECT detection_json FROM detections WHERE image_filename=?",
                                   (path.name,)).fetchone()
                if row is None and _case_insensitive_paths():
                    wanted = _filename_key(path.name)
                    _install_filename_key(conn)
                    row = conn.execute(
                        "SELECT detection_json FROM detections "
                        "WHERE neri_filename_key(image_filename)=? LIMIT 1",
                        (wanted,),
                    ).fetchone()
                if row is not None:
                    return row[0]
        except sqlite3.Error as exc:
            if db.name.casefold() == DB_FILENAME:
                raise
            logger.warning("Skipping unreadable preview database %s: %s", db, exc)
    raise FileNotFoundError("未找到该文件的检测记录")


def prepare_review_rows(
    targets_by_file: Mapping[Path, list], *, upgrades: set[Path] | None = None,
) -> dict[Path, str]:
    """Plan legacy imports without creating or changing a database.

    The editable copy belongs in detections.db, beside other validation writes.
    Never replace a canonical row or update the source archive. Copy the *original*
    data so a failed review, rollback or interrupted recovery has an intact preimage.
    """
    copies: dict[Path, str] = {}
    grouped = defaultdict(dict)
    for path, targets in targets_by_file.items():
        grouped[path.parent][path.name] = targets
    for folder, selection in grouped.items():
        canonical = Path(get_db_path(str(folder)))
        if canonical.is_symlink():
            raise ValueError("不可写入链接的标注数据库")
        requested_by_key = {_filename_key(name): name for name in selection}
        missing = set(requested_by_key)
        check_flags = set(requested_by_key)
        upgrade = False
        if canonical.is_file():
            with closing(_reader(canonical)) as conn:
                tables = _tables(conn)
                columns = {row[1].casefold() for row in conn.execute("PRAGMA table_info(detections)")}
                if "detections" in tables and not {"image_filename", "detection_json"} <= columns:
                    raise ValueError("当前机位识别记录格式不支持写入")
                upgrade = "validation" not in tables or not {"base_name", "updated_at"} <= columns
                if "detections" in tables:
                    missing.difference_update(
                        _filename_key(name)
                        for name in _matching_filenames(conn, "detections", selection)
                    )
                if "validation" in tables:
                    for filename, validated in _validation_rows(conn, selection):
                        if validated == 0 and isinstance(filename, str):
                            check_flags.discard(_filename_key(filename))
        for db in camera_databases(folder) if missing or check_flags else ():
            if db == canonical:
                continue
            with _archive_for_review(db) as conn:
                conn.execute("BEGIN")
                if check_flags and "validation" in _tables(conn):
                    check_names = sorted(requested_by_key[key] for key in check_flags)
                    for filename, validated in _validation_rows(conn, check_names):
                        if validated and isinstance(filename, str) and _filename_key(filename) in check_flags:
                            raise ValueError(f"{filename} 已经校验，请刷新")
                if not missing:
                    continue
                missing_names = sorted(requested_by_key[key] for key in missing)
                for filename, raw, validated in _read_rows(conn, missing_names):
                    key = _filename_key(filename)
                    if key not in missing:
                        continue
                    if validated:
                        raise ValueError(f"{filename} 已经校验，请刷新")
                    data = json.loads(raw)
                    if not isinstance(data, dict) or not isinstance(data.get("检测框"), list):
                        raise ValueError(f"{filename} 检测记录无效，请刷新")
                    copies[_actual_media_path(folder / requested_by_key[key])] = raw
                    missing.remove(key)
        if missing:
            raise ValueError("检测结果已变更，请刷新")
        if upgrades is not None and (upgrade or not canonical.is_file()):
            upgrades.add(folder)
    return copies


@contextmanager
def _archive_for_review(db: Path):
    try:
        with closing(_reader(db)) as conn:
            yield conn
    except (OSError, sqlite3.Error) as exc:
        # A damaged archive might contain a manual validation flag. Never
        # silently copy a fallback row over a label we could not check.
        raise ValueError(f"无法核实旧数据库 {db.name} 的校验状态，请检查后重试") from exc


def review_snapshot_rows(targets_by_file, copies):
    """Read all selected rows before an old camera needs any DDL or new files."""
    rows = {path: (raw, None) for path, raw in copies.items()}
    grouped = defaultdict(dict)
    for path in targets_by_file:
        grouped[path.parent][_filename_key(path.name)] = path
    for folder, paths in grouped.items():
        canonical = Path(get_db_path(str(folder)))
        if not canonical.is_file():
            continue
        with closing(_reader(canonical)) as conn:
            conn.execute("BEGIN")
            # An older canonical DB can contain a validation table only.
            # Its explicit reopen flag survives the archive import.
            archived = [path.name for path in paths.values() if path in copies]
            if archived:
                for name, flag in _validation_rows(conn, archived):
                    path = paths[_filename_key(name)]
                    rows[path] = (copies[path], None if flag is None else int(bool(flag)))
            for name, raw, validated in _read_rows(conn, [p.name for p in paths.values()]):
                path = paths[_filename_key(name)]
                if path in rows or not isinstance(raw, str):
                    raise ValueError("旧数据库中的检测记录重复或无效，请检查后重试")
                rows[path] = (raw, None if validated is None else int(bool(validated)))
    if len(rows) != len(targets_by_file):
        raise ValueError("检测结果已变更，请刷新")
    return rows


def upgrade_review_schema(conn, prefix: str):
    """Upgrade legacy detection keys inside the guarded camera transaction."""
    columns = {row[1].casefold() for row in conn.execute(f"PRAGMA {prefix}table_info(detections)")}
    if not columns:
        conn.execute(f"CREATE TABLE {prefix}detections (base_name TEXT PRIMARY KEY, "
                     "image_filename TEXT NOT NULL, detection_json TEXT NOT NULL, updated_at INTEGER)")
        conn.execute(f"CREATE INDEX {prefix}idx_det_imgfile ON detections(image_filename)")
    elif "base_name" not in columns:
        # Do not pick a winner when two old filenames have the same stem.
        conn.create_function("neri_stem", 1, lambda name: Path(name).stem if name else None)
        conn.execute(f"ALTER TABLE {prefix}detections ADD COLUMN base_name TEXT")
        conn.execute(f"UPDATE {prefix}detections SET base_name=neri_stem(image_filename)")
        try:
            conn.execute(f"CREATE UNIQUE INDEX {prefix}idx_neri_base_name ON detections(base_name)")
        except sqlite3.IntegrityError as exc:
            raise ValueError("旧数据库中存在同名媒体，无法唯一定位检测记录") from exc
    if columns and "updated_at" not in columns:
        conn.execute(f"ALTER TABLE {prefix}detections ADD COLUMN updated_at INTEGER")
    conn.execute(f"CREATE TABLE IF NOT EXISTS {prefix}validation ("
                 "image_filename TEXT PRIMARY KEY, is_validated INTEGER NOT NULL)")


def insert_review_copy(connection, prefix: str, path: Path, raw: str) -> None:
    """Stage the original inside the review transaction, so a rejected batch leaves no rows."""
    cursor = connection.execute(
        f"INSERT INTO {prefix}detections(base_name,image_filename,detection_json,updated_at) "
        "SELECT ?,?,?,strftime('%s','now') WHERE NOT EXISTS "
        f"(SELECT 1 FROM {prefix}detections WHERE base_name=? OR image_filename=?)",
        (path.stem, path.name, raw, path.stem, path.name),
    )
    if cursor.rowcount != 1:
        raise ValueError(f"{path.name} 与已有记录冲突，请刷新")
