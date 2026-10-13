"""Dataset preparation helpers for image captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable
import json
import re

from modules.image_captioning.src.utils import build_prompt


DEFAULT_ANNOTATION_CANDIDATES = (
    "VRSBench_train.json",
    "annotations.json",
    "captions.json",
    "caption.json",
    "VRSBench_EVAL_Cap.json",
)
IMAGE_DIR_CANDIDATES = (
    "Images_train",
    "Images_train/Images_train",
    "Images_val",
    "Images_val/Images_val",
    "Images",
    "images",
)


def load_caption_annotations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Load and normalize VRSBench-style image-caption annotations."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")
    annotation_path = _resolve_annotation_path(root, annotation_file)
    payload = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    records = _records_from_payload(payload)
    annotations: list[dict[str, Any]] = []
    for item in records:
        annotations.extend(_expand_caption_record(item))
    if not annotations:
        raise ValueError(f"no caption annotations found in {annotation_path}")
    return annotations


def prepare_caption_conversations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
    *,
    language: str = "zh",
    style: str = "detailed",
    source_dataset: str = "VRSBench",
) -> list[dict[str, Any]]:
    """Convert caption annotations into Qwen2-VL single-image conversations."""
    root = Path(data_root).expanduser().resolve()
    annotations = load_caption_annotations(root, annotation_file)
    prompt = build_prompt(language=language, style=style)
    prepared: list[dict[str, Any]] = []

    for item in annotations:
        image = _resolve_existing_file(
            root,
            _first_present(
                item,
                ("image", "image_id", "image_path", "filename", "file_name", "img", "img_path"),
            ),
            "image",
            item,
        )
        captions = _captions_from_record(item)
        base_id = str(
            item.get("question_id")
            or item.get("id")
            or item.get("image_id")
            or image.stem
        )
        for index, caption in enumerate(captions):
            caption_index = item.get("caption_index", index)
            prepared.append({
                "id": base_id,
                "caption_index": int(caption_index),
                "image": str(image),
                "images": [str(image)],
                "caption": caption,
                "language": language,
                "style": style,
                "source_dataset": str(
                    item.get("source_dataset")
                    or item.get("dataset")
                    or source_dataset
                ),
                "messages": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": caption},
                ],
            })

    if not prepared:
        raise ValueError("no caption training samples were prepared")
    return prepared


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
    if annotation_file:
        candidates = [Path(annotation_file).expanduser()]
    else:
        candidates = [Path(name) for name in DEFAULT_ANNOTATION_CANDIDATES]
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else root / candidate
        resolved = path.resolve()
        if resolved.is_file():
            return resolved
    first = candidates[0]
    missing = first if first.is_absolute() else root / first
    raise FileNotFoundError(f"annotation file not found: {missing.resolve()}")


def _records_from_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    if isinstance(payload, dict):
        for key in ("annotations", "images", "data", "samples"):
            value = payload.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [payload]
    raise ValueError("annotation file must contain a JSON object or list")


def _expand_caption_record(item: dict[str, Any]) -> list[dict[str, Any]]:
    conversations = item.get("conversations")
    if isinstance(conversations, list):
        return _caption_records_from_conversations(item, conversations)
    if _is_non_caption_eval_record(item):
        return []
    return [item]


def _caption_records_from_conversations(
    item: dict[str, Any],
    conversations: list[Any],
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for index in range(0, len(conversations) - 1, 2):
        user = conversations[index]
        assistant = conversations[index + 1]
        if not isinstance(user, dict) or not isinstance(assistant, dict):
            continue
        prompt = str(user.get("value", ""))
        if not _is_caption_prompt(prompt):
            continue
        caption = _normalize_text(str(assistant.get("value", "")))
        if not caption:
            continue
        record = {
            key: value
            for key, value in item.items()
            if key != "conversations"
        }
        record["caption"] = caption
        record["caption_index"] = len(records)
        records.append(record)
    return records


def _is_caption_prompt(value: str) -> bool:
    return bool(re.search(r"\[caption\]", value, flags=re.IGNORECASE))


def _is_non_caption_eval_record(item: dict[str, Any]) -> bool:
    value = item.get("type") or item.get("task_type")
    if not isinstance(value, str) or not value.strip():
        return False
    return "caption" not in value.lower()


def _first_present(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return _normalize_text(value)
    raise ValueError(f"missing required field; expected one of: {', '.join(keys)}")


def _resolve_existing_file(
    root: Path,
    value: str,
    field_name: str,
    item: dict[str, Any],
) -> Path:
    path = Path(value).expanduser()
    candidates: list[Path] = [path] if path.is_absolute() else [root / path]
    if not path.is_absolute():
        for image_dir in IMAGE_DIR_CANDIDATES:
            candidates.append(root / image_dir / path)
            candidates.append(root / image_dir / path.name)
        item_id = str(item.get("id") or "").strip()
        if item_id:
            for image_dir in IMAGE_DIR_CANDIDATES:
                candidates.append(root / image_dir / item_id / path.name)

    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        f"{field_name} file not found: {candidates[0].resolve()}"
    )


def _captions_from_record(item: dict[str, Any]) -> list[str]:
    raw = (
        item.get("captions")
        or item.get("references")
        or item.get("sentences")
        or item.get("caption")
        or item.get("ground_truth")
        or item.get("description")
    )
    if isinstance(raw, str):
        captions = [raw]
    elif isinstance(raw, list):
        captions = [str(value) for value in raw if str(value).strip()]
    else:
        captions = []
    captions = [_normalize_text(caption) for caption in captions]
    captions = [caption for caption in captions if caption]
    if not captions:
        raise ValueError("caption record must include caption(s) or ground_truth")
    return captions


def _normalize_text(value: str) -> str:
    return " ".join(value.split())
