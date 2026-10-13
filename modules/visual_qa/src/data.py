"""Dataset preparation helpers for visual question answering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping
import json
import random
import re

from modules.visual_qa.src.utils import build_prompt, classify_question_type


DEFAULT_ANNOTATION = "annotations.json"


def load_vqa_annotations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
    *,
    source_dataset: str = "VRSBench",
) -> list[dict[str, Any]]:
    """Load VRSBench/MME-style VQA annotations."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"data root not found: {root}")
    annotation_path = _resolve_annotation_path(root, annotation_file)
    payload = json.loads(annotation_path.read_text(encoding="utf-8-sig"))
    type_lookup = _load_vrsbench_type_lookup(root, annotation_path)
    records = _records_from_payload(payload, type_lookup=type_lookup)
    if not records:
        raise ValueError(f"no VQA annotations found in {annotation_path}")
    return records


def prepare_vqa_conversations(
    data_root: str | Path,
    annotation_file: str | Path | None = None,
    *,
    language: str = "zh",
    refusal_enabled: bool = True,
    source_dataset: str = "VRSBench",
) -> list[dict[str, Any]]:
    """Convert VQA annotations into Qwen2-VL single-image conversations."""
    root = Path(data_root).expanduser().resolve()
    annotations = load_vqa_annotations(
        root,
        annotation_file,
        source_dataset=source_dataset,
    )
    prepared: list[dict[str, Any]] = []

    for item in annotations:
        item = _normalize_vrsbench_record(item)
        if item is None:
            continue
        if _is_mme_dataset(source_dataset) and not _is_remote_sensing_mme(item):
            continue
        image = _resolve_existing_file(root, _first_present(
            item,
            ("image", "image_id", "image_path", "filename", "file_name"),
        ), "image")
        question = _first_present(item, ("question", "query", "prompt"))
        answer = _answer_from_record(item)
        question_type = str(
            item.get("question_type")
            or item.get("type")
            or classify_question_type(question)
        )
        question_type = canonicalize_question_type(question_type)
        raw_question_type = str(
            item.get("raw_question_type")
            or item.get("type")
            or question_type
        )
        sample_language = str(item.get("language") or language)
        refusal = _is_refusal_record(item, answer)
        refusal_labeled = _has_refusal_label(item)
        if refusal:
            answer = _refusal_answer(sample_language)
        prompt = build_prompt(
            question=question,
            question_type=question_type,
            language=sample_language,
            refusal_enabled=refusal_enabled,
        )
        prepared.append({
            "id": str(item.get("id") or item.get("question_id") or image.stem),
            "image": str(image),
            "images": [str(image)],
            "question": question,
            "answer": answer,
            "question_type": question_type,
            "raw_question_type": raw_question_type,
            "language": sample_language,
            "refusal": refusal,
            "refusal_labeled": refusal_labeled,
            "source_dataset": str(item.get("source_dataset") or source_dataset),
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
        })

    if not prepared:
        raise ValueError("no VQA training samples were prepared")
    _require_unique_sample_ids(prepared)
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


def split_records_by_image(
    records: list[dict[str, Any]],
    *,
    dev_ratio: float,
    seed: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create a deterministic image-disjoint train/dev split."""
    if not 0.0 < dev_ratio < 1.0:
        raise ValueError("dev_ratio must be between 0 and 1")
    grouped: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        image = str(record.get("image") or "")
        if not image:
            raise ValueError("each VQA record must include image for grouped split")
        grouped.setdefault(image, []).append(record)
    if len(grouped) < 2:
        raise ValueError("at least two distinct images are required for train/dev split")
    image_keys = sorted(grouped)
    random.Random(seed).shuffle(image_keys)
    dev_image_count = max(1, round(len(image_keys) * dev_ratio))
    dev_image_count = min(dev_image_count, len(image_keys) - 1)
    dev_images = set(image_keys[:dev_image_count])
    train_records: list[dict[str, Any]] = []
    dev_records: list[dict[str, Any]] = []
    for image in sorted(grouped):
        target = dev_records if image in dev_images else train_records
        target.extend(grouped[image])
    return train_records, dev_records


def rebalance_records_by_type(
    records: list[dict[str, Any]],
    *,
    type_weights: Mapping[str, float],
    seed: int,
) -> list[dict[str, Any]]:
    """Deterministically duplicate samples according to canonical type weights."""
    rng = random.Random(seed)
    balanced: list[dict[str, Any]] = []
    for record in records:
        question_type = canonicalize_question_type(
            str(record.get("question_type") or "scene")
        )
        weight = float(type_weights.get(question_type, 1.0))
        if weight <= 0:
            raise ValueError(f"type weight must be positive: {question_type}={weight}")
        copies = int(weight)
        if rng.random() < weight - copies:
            copies += 1
        for occurrence in range(copies):
            duplicated = dict(record)
            duplicated["sampling_occurrence"] = occurrence
            balanced.append(duplicated)
    rng.shuffle(balanced)
    if not balanced:
        raise ValueError("type rebalancing produced an empty training set")
    return balanced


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


def _records_from_payload(
    payload: Any,
    *,
    type_lookup: Mapping[tuple[str, str], tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return _expand_records(
            [item for item in payload if isinstance(item, dict)],
            type_lookup=type_lookup,
        )
    if isinstance(payload, dict):
        for key in ("annotations", "questions", "data", "samples"):
            value = payload.get(key)
            if isinstance(value, list):
                return _expand_records(
                    [item for item in value if isinstance(item, dict)],
                    type_lookup=type_lookup,
                )
        return _expand_records([payload], type_lookup=type_lookup)
    raise ValueError("annotation file must contain a JSON object or list")


def _expand_records(
    records: list[dict[str, Any]],
    *,
    type_lookup: Mapping[tuple[str, str], tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    for record_index, item in enumerate(records):
        conversations = item.get("conversations")
        if not isinstance(conversations, list):
            expanded.append(item)
            continue
        for index in range(0, len(conversations) - 1, 2):
            user = conversations[index]
            assistant = conversations[index + 1]
            if not isinstance(user, dict) or not isinstance(assistant, dict):
                continue
            question = str(user.get("value", ""))
            if "[vqa]" not in question.lower():
                continue
            answer = str(assistant.get("value", "")).strip()
            if not answer:
                continue
            clean_question = _clean_vrsbench_question(question)
            image_value = item.get("image") or item.get("image_id")
            lookup_key = (
                Path(str(image_value or "")).name,
                _question_key(clean_question),
            )
            matched_type = (type_lookup or {}).get(lookup_key)
            if matched_type is None:
                question_type = classify_question_type(clean_question)
                raw_question_type = question_type
            else:
                question_type, raw_question_type = matched_type
            expanded.append({
                # VRSBench releases use a shared top-level id for many rows.
                # The source-record index and conversation offset make the
                # generated identifier stable and globally unique within the
                # immutable annotation file.
                "id": (
                    f"{item.get('id') or item.get('question_id') or item.get('image') or 'sample'}"
                    f":{record_index}:{index}"
                ),
                "image": image_value,
                "question": clean_question,
                "answer": answer,
                "question_type": question_type,
                "raw_question_type": raw_question_type,
                "source_dataset": item.get("dataset", "VRSBench"),
            })
    return expanded


def _normalize_vrsbench_record(item: dict[str, Any]) -> dict[str, Any] | None:
    normalized = dict(item)
    if "Question_id" in normalized or "Text" in normalized:
        normalized = _normalize_mme_record(normalized)
    if "question" not in normalized:
        return normalized
    if "answer" not in normalized:
        for key in ("ground_truth", "gt_answer", "label", "target"):
            value = normalized.get(key)
            if isinstance(value, str) and value.strip():
                normalized["answer"] = value
                break
    if "question_type" not in normalized and isinstance(normalized.get("type"), str):
        raw_type = str(normalized["type"])
        normalized["raw_question_type"] = raw_type
        normalized["question_type"] = canonicalize_question_type(raw_type)
    return normalized


def _clean_vrsbench_question(value: str) -> str:
    text = value.replace("<image>", " ")
    text = re.sub(r"\[(?:vqa|caption|refer)\]", " ", text, flags=re.IGNORECASE)
    text = text.replace("A short answer to the question is", " ")
    return " ".join(text.split()).strip(" .")


def canonicalize_question_type(value: str) -> str:
    """Map VRSBench/MME labels to the canonical ten VQA categories."""
    text = value.lower().strip()
    canonical = text.replace("-", "_").replace(" ", "_")
    if canonical in {
        "object_category",
        "presence",
        "quantity",
        "color",
        "shape",
        "size",
        "position",
        "direction",
        "scene",
        "reasoning",
    }:
        return canonical
    if "color" in text:
        return "color"
    if "quantity" in text or "count" in text or "number" in text:
        return "quantity"
    if "position" in text or "location" in text:
        return "position"
    if "direction" in text:
        return "direction"
    if "shape" in text:
        return "shape"
    if "size" in text:
        return "size"
    if "reason" in text or "why" in text:
        return "reasoning"
    if "exist" in text or "presence" in text:
        return "presence"
    if "category" in text or "object" in text:
        return "object_category"
    if "scene" in text or text in {"image", "rural or urban"}:
        return "scene"
    return "scene"


def _map_vrsbench_question_type(value: str) -> str:
    """Backward-compatible alias for the canonical type mapper."""
    return canonicalize_question_type(value)


def _load_vrsbench_type_lookup(
    root: Path,
    annotation_path: Path,
) -> dict[tuple[str, str], tuple[str, str]]:
    """Load human-authored VRSBench QA types keyed by image and question."""
    if annotation_path.name.lower() != "vrsbench_train.json":
        return {}
    sidecar_dir = root / "Annotations_train"
    if not sidecar_dir.is_dir():
        return {}
    lookup: dict[tuple[str, str], tuple[str, str]] = {}
    # The released archive nests the extracted annotation directory once
    # (Annotations_train/Annotations_train/*.json).  Recursive discovery also
    # supports the flat layout used by the original fixtures.
    for path in sorted(sidecar_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        image_name = Path(str(payload.get("image") or path.stem)).name
        qa_pairs = payload.get("qa_pairs")
        if not isinstance(qa_pairs, list):
            continue
        for qa_pair in qa_pairs:
            if not isinstance(qa_pair, dict):
                continue
            question = qa_pair.get("question")
            raw_type = qa_pair.get("type")
            if not isinstance(question, str) or not isinstance(raw_type, str):
                continue
            lookup[(image_name, _question_key(question))] = (
                canonicalize_question_type(raw_type),
                raw_type,
            )
    return lookup


def _question_key(question: str) -> str:
    return " ".join(question.casefold().split()).strip(" .")


def _require_unique_sample_ids(records: Iterable[Mapping[str, Any]]) -> None:
    """Reject prepared records that would be collapsed by ID-keyed evaluation."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for record in records:
        sample_id = str(record.get("id") or "")
        if not sample_id:
            raise ValueError("prepared VQA sample is missing an id")
        if sample_id in seen:
            duplicates.append(sample_id)
            if len(duplicates) >= 3:
                break
        seen.add(sample_id)
    if duplicates:
        examples = ", ".join(sorted(set(duplicates)))
        raise ValueError(f"duplicate prepared VQA sample id(s): {examples}")


def _normalize_mme_record(item: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(item)
    choices = normalized.get("Answer choices")
    question = str(normalized.get("Text") or "").strip()
    if isinstance(choices, list) and choices:
        choice_text = "\n".join(str(choice).strip() for choice in choices)
        question = f"{question}\nChoices:\n{choice_text}"
    normalized.update({
        "id": normalized.get("Question_id"),
        "image": normalized.get("Image"),
        "question": question,
        "type": normalized.get("Category") or normalized.get("Question Type"),
        "choices": choices,
        "answer_key": normalized.get("Ground truth"),
        "subtask": normalized.get("Subtask"),
        "source_dataset": "MME-RealWorld",
    })
    return normalized


def _is_mme_dataset(source_dataset: str) -> bool:
    return "mme" in source_dataset.casefold()


def _is_remote_sensing_mme(item: Mapping[str, Any]) -> bool:
    return str(item.get("subtask") or item.get("Subtask") or "").casefold() == (
        "remote sensing"
    )


def _first_present(item: dict[str, Any], keys: tuple[str, ...]) -> str:
    for key in keys:
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    raise ValueError(f"missing required field; expected one of: {', '.join(keys)}")


def _resolve_existing_file(root: Path, value: str, field_name: str) -> Path:
    path = Path(value).expanduser()
    candidates = [path] if path.is_absolute() else [
        root / path,
        root / "Images_train" / path.name,
        root / "Images_val" / path.name,
    ]
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.is_file():
            return resolved
    raise FileNotFoundError(
        f"{field_name} file not found: {candidates[0].resolve()}"
    )


def _answer_from_record(item: dict[str, Any]) -> str:
    for key in ("answer", "gt_answer", "label", "target", "correct_answer"):
        value = item.get(key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    choices = item.get("choices") or item.get("options")
    answer_key = item.get("answer_key") or item.get("correct_option")
    if isinstance(choices, dict) and isinstance(answer_key, str):
        value = choices.get(answer_key)
        if isinstance(value, str) and value.strip():
            return " ".join(value.split())
    if isinstance(choices, list) and isinstance(answer_key, str):
        answer_key = answer_key.upper()[0]
        for choice in choices:
            match = re.match(r"^\s*\(([A-E])\)\s*(.*)$", str(choice))
            if match and match.group(1) == answer_key:
                return " ".join(match.group(2).split())
        index = ord(answer_key.upper()[0]) - ord("A")
        if 0 <= index < len(choices):
            return " ".join(str(choices[index]).split())
    raise ValueError("VQA record must include an answer or correct option")


def _is_refusal_record(item: dict[str, Any], answer: str) -> bool:
    if isinstance(item.get("refusal"), bool):
        return bool(item["refusal"])
    answer_key = str(
        item.get("answer_key")
        or item.get("correct_option")
        or ""
    ).upper()
    return answer_key == "E" or answer.strip().upper() == "E"


def _has_refusal_label(item: dict[str, Any]) -> bool:
    """Return whether refusal is an explicit annotation, not a default false."""
    if isinstance(item.get("refusal"), bool):
        return True
    answer_key = item.get("answer_key") or item.get("correct_option")
    choices = item.get("choices") or item.get("options")
    return bool(
        isinstance(answer_key, str)
        and isinstance(choices, list)
        and any(
            re.match(r"^\s*\(E\)", str(choice), flags=re.IGNORECASE)
            for choice in choices
        )
    )


def _refusal_answer(language: str) -> str:
    if language == "en":
        return "unable to answer from the image"
    return "无法根据图像回答"
