"""Dataset preparation helpers for change detection."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json


DEFAULT_ANNOTATION = "annotations.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".ppm"}
MASK_EXTENSIONS = {".png", ".tif", ".tiff", ".bmp", ".pgm"}


def load_detection_annotations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load explicit annotations or scan LEVIR-style folders."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")

    annotation_path = _annotation_path(root, annotation_file)
    if annotation_path and annotation_path.is_file():
        payload = json.loads(annotation_path.read_text(encoding="utf-8"))
        records = _records_from_payload(payload)
        if not records:
            raise ValueError(f"no detection annotations found in {annotation_path}")
        return records
    return scan_levir_folders(root)


def prepare_detection_manifest(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Convert annotations into absolute-path training manifest rows."""
    root = Path(data_root).expanduser().resolve()
    annotations = load_detection_annotations(root, annotation_file)
    prepared: list[dict[str, Any]] = []
    for item in annotations:
        before = _resolve_existing_file(root, _first_present(
            item,
            ("image_t1", "before", "image1", "A"),
        ), "image_t1")
        after = _resolve_existing_file(root, _first_present(
            item,
            ("image_t2", "after", "image2", "B"),
        ), "image_t2")
        mask = _resolve_existing_file(root, _first_present(
            item,
            ("mask", "label", "change_mask", "target"),
        ), "mask")
        prepared.append({
            "id": str(item.get("id") or before.stem),
            "image_t1": str(before),
            "image_t2": str(after),
            "images": [str(before), str(after)],
            "mask": str(mask),
        })
    if not prepared:
        raise ValueError("no change-detection samples were prepared")
    return prepared


def write_jsonl(records: Iterable[dict[str, Any]], output: str | Path) -> int:
    """Write manifest rows to JSONL and return the row count."""
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def scan_levir_folders(root: Path) -> list[dict[str, Any]]:
    """Scan A/B/label folders when annotations.json is not available."""
    folder_a = _first_existing_dir(root, ("A", "before", "image_t1"))
    folder_b = _first_existing_dir(root, ("B", "after", "image_t2"))
    folder_mask = _first_existing_dir(root, ("label", "labels", "mask", "masks"))
    records = []
    for before in sorted(folder_a.iterdir()):
        if before.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        after = _match_by_stem(folder_b, before.stem, IMAGE_EXTENSIONS)
        mask = _match_by_stem(folder_mask, before.stem, MASK_EXTENSIONS)
        if after and mask:
            records.append({
                "id": before.stem,
                "image_t1": str(before),
                "image_t2": str(after),
                "mask": str(mask),
            })
    if not records:
        raise ValueError(f"no A/B/mask triplets found under {root}")
    return records


def _annotation_path(root: Path, annotation_file: str | Path | None) -> Path | None:
    if annotation_file is None:
        default = root / DEFAULT_ANNOTATION
        return default if default.is_file() else None
    path = Path(annotation_file).expanduser()
    if not path.is_absolute():
        path = root / path
    return path.resolve()


def _records_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("annotations", "images", "data"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]
    raise ValueError("annotation file must contain a JSON object or list")


def _first_present(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value:
            return value
    raise ValueError(f"missing required field; expected one of: {', '.join(keys)}")


def _resolve_existing_file(root: Path, value: str, field_name: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} file not found: {path}")
    return path


def _first_existing_dir(root: Path, names: tuple[str, ...]) -> Path:
    for name in names:
        path = root / name
        if path.is_dir():
            return path
    raise FileNotFoundError(
        f"missing data folder under {root}; expected one of: {', '.join(names)}"
    )


def _match_by_stem(
    folder: Path,
    stem: str,
    allowed_extensions: set[str],
) -> Path | None:
    for candidate in folder.iterdir():
        if (
            candidate.stem == stem
            and candidate.suffix.lower() in allowed_extensions
            and candidate.is_file()
        ):
            return candidate
    return None
