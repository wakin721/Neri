"""Construct LiteRT interpreters without depending on the native path encoding."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path


def _native_path(path: Path) -> str:
    name = str(path)
    if os.name == "nt" and path.is_absolute() and not name.isascii():
        # The portable backend runs in its application directory. If only
        # that prefix needs Unicode, keep file mapping even on legacy systems.
        try:
            relative = str(path.relative_to(Path.cwd()))
        except (OSError, ValueError):
            return name
        if relative.isascii():
            return relative
    return name


def create_interpreter(path, *, num_threads: int, interpreter_factory=None, expected_sha256=None):
    if interpreter_factory is None:
        from ai_edge_litert.interpreter import Interpreter

        interpreter_factory = Interpreter

    path = Path(path)
    try:
        # Keep native file mapping for large models whenever it works.
        return interpreter_factory(model_path=_native_path(path), num_threads=num_threads)
    except (ValueError, RuntimeError) as exc:
        # On some Windows code pages LiteRT cannot open a valid Unicode
        # filename. Do not turn a malformed model or tensor error into a retry.
        if str(path).isascii() or not str(exc).lower().startswith(("could not open ", "failed to open ")):
            raise

    content = path.read_bytes()
    if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("LiteRT model SHA-256 changed before loading")
    return interpreter_factory(model_content=content, num_threads=num_threads)
