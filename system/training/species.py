"""Resolve user-facing Chinese species names to YOLO-safe training class names."""
from __future__ import annotations

import re
import sqlite3
import unicodedata
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from system.utils import resource_path


@lru_cache(maxsize=4)
def _load_scientific_name_map(db_path: str, size: int, mtime_ns: int) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with closing(sqlite3.connect(db_path)) as db:
        for chinese_name, scientific_name in db.execute("SELECT 中文名, 学名 FROM species"):
            key = str(chinese_name or "").strip()
            value = str(scientific_name or "").strip()
            if key and value and key not in mapping:
                mapping[key] = value
    return mapping


class SpeciesNameResolver:
    def __init__(self, db_path: Path | None = None):
        self.db_path = Path(db_path) if db_path is not None else Path(
            resource_path("res/species_database.db")
        )

    @staticmethod
    def _safe_name(value: str) -> str:
        normalized = unicodedata.normalize("NFKC", str(value or "").strip())
        normalized = re.sub(r"\s+", "_", normalized)
        normalized = re.sub(r"[^A-Za-z0-9_.-]+", "_", normalized)
        normalized = re.sub(r"_+", "_", normalized).strip("_.-")
        return normalized

    @staticmethod
    def _pinyin(value: str) -> str:
        try:
            from pypinyin import Style, lazy_pinyin

            syllables = lazy_pinyin(
                value,
                style=Style.NORMAL,
                errors=lambda chars: list(chars),
            )
        except ImportError as error:
            raise RuntimeError("pypinyin_dependency_missing") from error
        parts = []
        for syllable in syllables:
            safe = SpeciesNameResolver._safe_name(syllable).lower()
            if safe:
                parts.append(safe)
        return "_".join(parts)

    def resolve(self, chinese_name: str) -> str:
        name = str(chinese_name or "").strip()
        if name == "空照片":
            return "background"
        if not name:
            return "unknown"

        scientific = ""
        try:
            stat = self.db_path.stat()
            mapping = _load_scientific_name_map(str(self.db_path.resolve()), stat.st_size, stat.st_mtime_ns)
            scientific = mapping.get(name, "")
        except (sqlite3.Error, OSError):
            scientific = ""

        safe_scientific = self._safe_name(scientific)
        if safe_scientific:
            return safe_scientific

        fallback = self._pinyin(name)
        return fallback or "unknown"

    def resolve_many(self, names: list[str]) -> dict[str, str]:
        return {name: self.resolve(name) for name in names}
