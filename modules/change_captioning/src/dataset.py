"""Dataset preparation helpers for change captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json
import random

from modules.change_captioning.src.utils import build_prompt


DEFAULT_ANNOTATION = "annotations.json"


def load_caption_annotations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load LEVIR-MCI style caption annotations."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")
    annotation_path = _resolve_annotation_path(root, annotation_file)
    payload = json.loads(annotation_path.read_text(encoding="utf-8"))
    records = _records_from_payload(payload)
    if not records:
        raise ValueError(f"no caption annotations found in {annotation_path}")
    return records


def prepare_caption_conversations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
    *,
    language: str = "zh",
    detailed: bool = True,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Convert annotations into Qwen2-VL dual-image conversation records."""
    root = Path(data_root).expanduser().resolve()
    annotations = load_caption_annotations(root, annotation_file)
    if split is not None:
        annotations = [item for item in annotations if _source_split(item) == split]
        if not annotations:
            raise ValueError(f"no caption annotations found for split: {split}")
    return _prepare_records(root, annotations, language=language, detailed=detailed)


def prepare_round2_split_files(
    data_root: str | Path,
    annotation_file: str | Path,
    fit_output: str | Path,
    dev_output: str | Path,
    *,
    split_seed: int,
    dev_fraction: float,
    language: str = "en",
) -> dict[str, Any]:
    """Write a deterministic, change-stratified pair-level fit/dev split."""
    if not 0 < dev_fraction < 1:
        raise ValueError("dev_fraction must be between 0 and 1")
    root = Path(data_root).expanduser().resolve()
    annotations = [
        item
        for item in load_caption_annotations(root, annotation_file)
        if _source_split(item) == "train"
    ]
    if not annotations:
        raise ValueError("official train split is empty")

    by_flag: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
    for item in annotations:
        by_flag[_changeflag(item)].append(item)
    if not all(by_flag.values()):
        raise ValueError("round2 split requires changed and no-change pairs")

    rng = random.Random(split_seed)
    dev_ids: set[str] = set()
    for flag in (0, 1):
        candidates = list(by_flag[flag])
        rng.shuffle(candidates)
        dev_count = round(len(candidates) * dev_fraction)
        dev_count = max(1, min(len(candidates) - 1, dev_count))
        dev_ids.update(_pair_id(item) for item in candidates[:dev_count])

    fit_annotations = [item for item in annotations if _pair_id(item) not in dev_ids]
    dev_annotations = [item for item in annotations if _pair_id(item) in dev_ids]
    fit_records = _prepare_records(
        root, fit_annotations, language=language, detailed=True
    )
    dev_records = _prepare_records(
        root, dev_annotations, language=language, detailed=True
    )
    write_jsonl(fit_records, fit_output)
    write_jsonl(dev_records, dev_output)
    return {
        "source_split": "train",
        "split_seed": split_seed,
        "dev_fraction": dev_fraction,
        "language": language,
        "pairs": {
            "fit": _pair_counts(fit_annotations),
            "dev": _pair_counts(dev_annotations),
        },
        "captions": {"fit": len(fit_records), "dev": len(dev_records)},
    }


def prepare_evaluation_pairs(
    data_root: str | Path,
    annotation_file: str | Path,
    *,
    split: str,
) -> list[dict[str, Any]]:
    """Return one official MCI/LEVIR-CC evaluation row per image pair."""
    root = Path(data_root).expanduser().resolve()
    annotations = [
        item
        for item in load_caption_annotations(root, annotation_file)
        if _source_split(item) == split
    ]
    if not annotations:
        raise ValueError(f"no caption annotations found for split: {split}")
    pairs: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for item in annotations:
        sample_id = _pair_id(item)
        if sample_id in seen_ids:
            raise ValueError(f"duplicate evaluation pair id: {sample_id}")
        seen_ids.add(sample_id)
        before, after = _resolve_image_pair(root, item)
        pairs.append({
            "id": sample_id,
            "image_t1": str(before),
            "image_t2": str(after),
            "references": _captions_from_record(item),
            "changeflag": _changeflag(item),
            "source_split": split,
        })
    return pairs


def _prepare_records(
    root: Path,
    annotations: list[dict[str, Any]],
    *,
    language: str,
    detailed: bool,
) -> list[dict[str, Any]]:
    """Expand pair annotations into one row per reference caption."""
    prompt = build_prompt(language, detailed)
    prepared: list[dict[str, Any]] = []

    for item in annotations:
        before, after = _resolve_image_pair(root, item)
        captions = _captions_from_record(item)
        base_id = _pair_id(item)
        for index, caption in enumerate(captions):
            prepared.append({
                "id": base_id,
                "caption_index": index,
                "source_split": _source_split(item),
                "changeflag": _changeflag(item, required=False),
                "image_t1": str(before),
                "image_t2": str(after),
                "images": [str(before), str(after)],
                "caption": caption,
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": caption},
                ],
            })

    if not prepared:
        raise ValueError("no caption training samples were prepared")
    return prepared


def _pair_counts(annotations: list[dict[str, Any]]) -> dict[str, int]:
    flags = [_changeflag(item) for item in annotations]
    return {
        "total": len(annotations),
        "changed": flags.count(1),
        "no_change": flags.count(0),
    }


def write_jsonl(records: Iterable[dict[str, Any]], output: str | Path) -> int:
    """Write prepared records to JSONL and return the row count."""
    output_path = Path(output).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


def _resolve_annotation_path(
    root: Path,
    annotation_file: str | Path | None,
) -> Path:
    path = Path(annotation_file or DEFAULT_ANNOTATION).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"annotation file not found: {path}")
    return path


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


def _pair_id(item: dict[str, Any]) -> str:
    value = item.get("id") or item.get("filename") or item.get("imgid")
    if value is None or str(value) == "":
        raise ValueError("caption record must include id, filename, or imgid")
    return Path(str(value)).stem


def _source_split(item: dict[str, Any]) -> str:
    return str(item.get("split") or item.get("filepath") or "")


def _changeflag(item: dict[str, Any], *, required: bool = True) -> int | None:
    raw = item.get("changeflag")
    if raw in (0, 1, False, True):
        return int(raw)
    if required:
        raise ValueError("caption record must include changeflag 0 or 1")
    return None


def _resolve_image_pair(
    root: Path,
    item: dict[str, Any],
) -> tuple[Path, Path]:
    filename = item.get("filename")
    split = _source_split(item)
    if isinstance(filename, str) and filename and split:
        return (
            _resolve_existing_file(
                root, str(root / "images" / split / "A" / filename), "image_t1"
            ),
            _resolve_existing_file(
                root, str(root / "images" / split / "B" / filename), "image_t2"
            ),
        )
    return (
        _resolve_existing_file(
            root,
            _first_present(item, ("image_t1", "before", "image1", "A")),
            "image_t1",
        ),
        _resolve_existing_file(
            root,
            _first_present(item, ("image_t2", "after", "image2", "B")),
            "image_t2",
        ),
    )


def _resolve_existing_file(root: Path, value: str, field_name: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = root / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} file not found: {path}")
    return path


def _captions_from_record(item: dict[str, Any]) -> list[str]:
    raw = (
        item.get("captions")
        or item.get("references")
        or item.get("sentences")
        or item.get("caption")
    )
    if isinstance(raw, str):
        captions = [raw]
    elif isinstance(raw, list):
        captions = []
        for value in raw:
            text = value.get("raw") if isinstance(value, dict) else value
            if text is not None and str(text).strip():
                captions.append(str(text))
    else:
        captions = []
    captions = [" ".join(caption.split()) for caption in captions]
    if not captions:
        raise ValueError("caption record must include caption(s) or references")
    return captions
