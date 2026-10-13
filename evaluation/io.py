"""Strict I/O helpers shared by all evaluation tasks."""

from __future__ import annotations

import base64
import hashlib
import io
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    source = Path(path).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{source}:{line_number}: JSONL row must be an object")
            rows.append(value)
    require_unique_ids(rows, source)
    return rows


def require_unique_ids(rows: Iterable[dict[str, Any]], source: Path) -> None:
    seen: set[str] = set()
    for index, row in enumerate(rows, 1):
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"{source}: row {index} has no non-empty id")
        if sample_id in seen:
            raise ValueError(f"{source}: duplicate id {sample_id!r}")
        seen.add(sample_id)


def rows_by_id(rows: Iterable[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["id"]): row for row in rows}


def write_json(path: str | Path, payload: Any) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return destination


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    destination = Path(path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return destination


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_from_manifest(value: str, manifest_path: str | Path) -> Path:
    """Resolve release paths from project root; absolute paths remain supported."""
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


def load_mask(
    value: Any,
    manifest_path: str | Path | None = None,
    *,
    color_map: dict[tuple[int, int, int], int] | None = None,
) -> np.ndarray:
    """Load a single-channel class-id mask from a path, base64 PNG, or array."""
    if isinstance(value, list):
        array = np.asarray(value)
    elif isinstance(value, dict) and "base64" in value:
        array = np.asarray(Image.open(io.BytesIO(base64.b64decode(value["base64"]))))
    elif isinstance(value, str):
        if manifest_path is None:
            path = Path(value).expanduser().resolve()
        else:
            path = resolve_from_manifest(value, manifest_path)
        array = np.asarray(Image.open(path))
    else:
        raise ValueError("mask must be a path, {'base64': ...}, or nested array")
    if array.ndim == 3:
        if array.shape[2] == 1:
            array = array[..., 0]
        elif np.array_equal(array[..., 0], array[..., 1]) and np.array_equal(array[..., 1], array[..., 2]):
            array = array[..., 0]
        elif color_map is not None and array.shape[2] >= 3:
            rgb = array[..., :3]
            mapped = np.full(rgb.shape[:2], -1, dtype=np.int64)
            for color, class_id in color_map.items():
                mapped[np.all(rgb == np.asarray(color, dtype=rgb.dtype), axis=-1)] = class_id
            if np.any(mapped < 0):
                unknown = np.unique(rgb[mapped < 0].reshape(-1, 3), axis=0).tolist()
                raise ValueError(f"RGB label mask contains undeclared colors: {unknown[:10]}")
            array = mapped
        else:
            raise ValueError("RGB label mask requires an explicit task color_map")
    if array.ndim != 2:
        raise ValueError(f"mask must be 2-D, got shape {array.shape}")
    return array.astype(np.int64, copy=False)


def sha256_file(path: str | Path, block_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(block_size):
            digest.update(block)
    return digest.hexdigest()
