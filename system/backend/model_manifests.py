"""Shared DINOv3 model manifest loading."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def read_classification_manifest(
    path: str | Path,
    *,
    strict_read: bool = False,
) -> dict[str, Any] | None:
    """Read and validate a DINOv3 manifest without duplicating JSON handling."""
    manifest_path = Path(path).expanduser()
    if not manifest_path.name.endswith(".neri.json"):
        return None
    try:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        if strict_read:
            raise ValueError(f"模型 manifest 无法读取: {exc}") from exc
        return None
    if not isinstance(payload, dict) or payload.get("backend") != "dinov3":
        return None
    try:
        from system.dinov3.runtime import validate_manifest

        return validate_manifest(manifest_path, payload)
    except (OSError, UnicodeError, ValueError) as exc:
        raise ValueError(f"DINOv3联合模型无效: {exc}") from exc


def dino_manifest_payload(model_path: str | Path | None) -> dict[str, Any] | None:
    """Return a validated DINOv3 manifest when the selected path exists."""
    if not model_path:
        return None
    path = Path(model_path).expanduser()
    if not path.is_file():
        return None
    return read_classification_manifest(path)
