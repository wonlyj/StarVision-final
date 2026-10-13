"""Offline XLRS-Bench-lite VQA preparation, inference, and scoring.

The public XLRS-Bench-lite release contains the thirteen multiple-choice VQA
subtasks.  The other three XLRS-Bench L3 subtasks (two grounding tasks and
detailed captioning) use different models and metrics and must be evaluated in
separate result files.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import time
from typing import Any, Iterable

from evaluation.inference import default_config, load_module
from evaluation.io import PROJECT_ROOT, load_jsonl, sha256_file, write_json, write_jsonl
from evaluation.resources import ResourceSampler, environment_snapshot, latency_summary
from modules.visual_qa.src.utils import extract_answer, input_token_count
from shared.generation import generate_with_model


SUBTASKS = {
    "Overall_counting": ("OC", "perception"),
    "Regional_counting": ("RC", "perception"),
    "Overall_Land_use_classification": ("OLUC", "perception"),
    "Regional_Land_use_classification": ("RLUC", "perception"),
    "Object_classification": ("OCC", "perception"),
    "Object_color": ("OCL", "perception"),
    "Object_motion_state": ("OMS", "perception"),
    "Object_spatial_relationship": ("OSR", "perception"),
    "Route_planning": ("RP", "reasoning"),
    "Anomaly_Detection_and_Interpretation": ("AD", "reasoning"),
    "Environmental_condition_reasoning": ("ECR", "reasoning"),
    "Counting_with_complex_reasoning": ("CCR", "reasoning"),
    "Counting_with_changing_detection": ("RCCD", "reasoning"),
}
EXPECTED_ABBREVIATIONS = frozenset(value[0] for value in SUBTASKS.values())
EXPECTED_SAMPLE_COUNT = 3080
PROMPT_PROTOCOL_ID = "xlrs-bench-lite-choice-prompt-v2"
GROUP_BY_ABBREVIATION = {
    abbreviation: group for abbreviation, group in SUBTASKS.values()
}
MULTI_SELECT_SUBTASKS = frozenset({"OLUC"})
CHOICE_RE = re.compile(r"(?<![A-Z])([A-D])(?![A-Z])", re.IGNORECASE)
OPTION_LABEL_RE = re.compile(r"^\s*(?:\([A-D]\)|[A-D][.、:\-])\s*", re.IGNORECASE)


def _normalized_subtask_text(value: Any) -> str:
    """Normalize dataset labels and source paths for stable task matching."""
    text = re.sub(r"[^a-z0-9]+", "_", str(value or "").casefold())
    return text.strip("_")


def _resolve_subtask_name(item: dict[str, Any]) -> str:
    """Resolve the L3 task across both released XLRS-lite row schemas."""
    candidates = [
        item.get("l2-category"),
        item.get("category"),
        item.get("path"),
        f"{item.get('category', '')}__{item.get('l2-category', '')}",
    ]
    normalized_candidates = [
        _normalized_subtask_text(value)
        for value in candidates
        if value is not None
    ]
    for raw_name in SUBTASKS:
        expected = _normalized_subtask_text(raw_name)
        if any(
            candidate == expected
            or re.search(rf"(?:^|_){re.escape(expected)}(?:_|$)", candidate)
            for candidate in normalized_candidates
        ):
            return raw_name
    preview = {
        key: item.get(key)
        for key in ("l2-category", "category", "path")
    }
    raise ValueError(
        "unable to resolve XLRS-Bench-lite subtask from row fields: "
        f"{preview!r}"
    )


def normalize_choice(text: Any, *, multi_select: bool = False) -> str:
    """Extract an official A-D answer from a model or reference string."""
    value = str(text or "").strip().upper()
    matches = [match.upper() for match in CHOICE_RE.findall(value)]
    if not matches and value in {"A", "B", "C", "D"}:
        matches = [value]
    if not matches:
        return ""
    if not multi_select:
        return matches[0]
    return " ".join(letter for letter in "ABCD" if letter in set(matches))


def _normalized_option_text(value: Any) -> str:
    """Normalize free-form option text without losing Chinese characters."""
    unlabelled = OPTION_LABEL_RE.sub("", str(value or ""), count=1)
    return re.sub(r"[\W_]+", " ", unlabelled.casefold()).strip()


def _display_option_text(value: Any) -> str:
    """Remove labels already embedded in released XLRS option strings."""
    return OPTION_LABEL_RE.sub("", str(value), count=1).strip()


def normalize_prediction_choice(
    text: Any,
    options: Iterable[Any],
    *,
    multi_select: bool = False,
) -> str:
    """Map either answer letters or emitted option text to official labels."""
    option_values = [str(value) for value in options]
    if not option_values:
        return normalize_choice(text, multi_select=multi_select)
    valid_letters = "ABCD"[: len(option_values)]
    normalized = _normalized_option_text(text)
    prefixes = (
        "the answer is ",
        "answer is ",
        "the correct answer is ",
        "the correct option is ",
        "option ",
    )
    candidates = {normalized}
    for prefix in prefixes:
        if normalized.startswith(prefix):
            candidates.add(normalized[len(prefix):].strip())

    normalized_options = [_normalized_option_text(value) for value in option_values]
    exact = [
        valid_letters[index]
        for index, option in enumerate(normalized_options)
        if option and option in candidates
    ]
    if exact:
        return " ".join(exact) if multi_select else exact[0]

    if not multi_select and normalized:
        contained = sorted({
            valid_letters[index]
            for candidate in candidates
            if candidate
            for index, option in enumerate(normalized_options)
            if option
            and (
                re.search(rf"(?:^| ){re.escape(candidate)}(?: |$)", option)
                or re.search(rf"(?:^| ){re.escape(option)}(?: |$)", candidate)
            )
        })
        if len(contained) == 1:
            return contained[0]

    letter_answer = normalize_choice(text, multi_select=multi_select)
    if letter_answer and all(letter in valid_letters for letter in letter_answer.split()):
        return letter_answer

    if multi_select:
        matched = [
            valid_letters[index]
            for index, option in enumerate(normalized_options)
            if option and re.search(rf"(?:^| )({re.escape(option)})(?: |$)", normalized)
        ]
        if matched:
            return " ".join(matched)
    return ""


def official_prompt(question: str, options: Iterable[Any], subtask: str) -> str:
    """Build the prompt published by the XLRS-Bench authors."""
    option_values = [str(value) for value in options]
    if not 2 <= len(option_values) <= 4:
        raise ValueError(
            "XLRS-Bench VQA requires between two and four options, "
            f"got {len(option_values)}"
        )
    letters = "ABCD"[: len(option_values)]
    allowed = ", ".join(letters)
    lines = [str(question).strip(), "The choices are listed below:"]
    lines.extend(
        f"({letter}) {_display_option_text(value)}"
        for letter, value in zip(letters, option_values)
    )
    if subtask in MULTI_SELECT_SUBTASKS:
        lines.append(
            "Select the best answer(s) for the multiple-choice question based on the image. "
            "There may be more than one correct option. Only respond with the letter(s) "
            f"corresponding to the correct answer(s) ({allowed}), with multiple choices "
            "separated by spaces."
        )
    else:
        lines.append(
            "Select the best answer for the multiple-choice question based on the image. "
            f"Only respond with the letter corresponding to the correct answer ({allowed})."
        )
    lines.append("The answer is:")
    return "\n".join(lines)


def score_vqa(
    references: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
) -> dict[str, Any]:
    """Score XLRS-Bench-lite with official per-L3 accuracy and macro average."""
    reference_by_id = {str(row["id"]): row for row in references}
    prediction_by_id = {str(row["id"]): row for row in predictions}
    missing = sorted(set(reference_by_id) - set(prediction_by_id))
    unexpected = sorted(set(prediction_by_id) - set(reference_by_id))
    failed = sorted(
        sample_id
        for sample_id in set(reference_by_id) & set(prediction_by_id)
        if prediction_by_id[sample_id].get("status") != "success"
    )
    incompatible_prompt = sorted(
        sample_id
        for sample_id in set(reference_by_id) & set(prediction_by_id)
        if prediction_by_id[sample_id].get("status") == "success"
        and prediction_by_id[sample_id].get("prompt_protocol_id") != PROMPT_PROTOCOL_ID
    )
    values_by_task: dict[str, list[int]] = defaultdict(list)
    values_by_group: dict[str, list[int]] = defaultdict(list)
    for sample_id in sorted(set(reference_by_id) & set(prediction_by_id) - set(failed)):
        reference = reference_by_id[sample_id]
        prediction = prediction_by_id[sample_id]
        subtask = str(reference["subtask"])
        group = str(reference["group"])
        multi_select = subtask in MULTI_SELECT_SUBTASKS
        expected = normalize_choice(reference["answer"], multi_select=multi_select)
        observed = normalize_prediction_choice(
            prediction.get("answer", ""),
            reference.get("options", []),
            multi_select=multi_select,
        )
        if not observed:
            observed = normalize_prediction_choice(
                prediction.get("raw_answer", ""),
                reference.get("options", []),
                multi_select=multi_select,
            )
        correct = int(bool(expected) and observed == expected)
        values_by_task[subtask].append(correct)
        values_by_group[group].append(correct)
    task_metrics = {
        name: {"accuracy": sum(values) / len(values), "samples": len(values)}
        for name, values in sorted(values_by_task.items())
    }
    group_metrics: dict[str, dict[str, Any]] = {}
    for group, values in sorted(values_by_group.items()):
        group_tasks = [
            metric["accuracy"]
            for name, metric in task_metrics.items()
            if GROUP_BY_ABBREVIATION.get(name) == group
        ]
        group_metrics[group] = {
            "micro_accuracy": sum(values) / len(values),
            "macro_accuracy": sum(group_tasks) / len(group_tasks) if group_tasks else None,
            "samples": len(values),
        }
    task_accuracies = [metric["accuracy"] for metric in task_metrics.values()]
    evaluated = sum(len(values) for values in values_by_task.values())
    observed_subtasks = set(values_by_task)
    complete = (
        not missing
        and not unexpected
        and not failed
        and not incompatible_prompt
        and observed_subtasks == EXPECTED_ABBREVIATIONS
        and len(reference_by_id) == EXPECTED_SAMPLE_COUNT
        and len(reference_by_id) == len(prediction_by_id)
    )
    return {
        "benchmark": "XLRS-Bench-lite",
        "protocol_id": "xlrs-bench-lite-public-vqa-v1",
        "prompt_protocol_id": PROMPT_PROTOCOL_ID,
        "official_primary_metric": "macro average accuracy across 13 VQA L3 subtasks",
        "report_claim_eligible": complete,
        "expected_sample_count": EXPECTED_SAMPLE_COUNT,
        "coverage": {
            "reference_count": len(reference_by_id),
            "prediction_count": len(prediction_by_id),
            "evaluated_count": evaluated,
            "failed_count": len(failed),
            "missing_count": len(missing),
            "unexpected_count": len(unexpected),
            "incompatible_prompt_count": len(incompatible_prompt),
            "coverage": evaluated / len(reference_by_id) if reference_by_id else 0.0,
            "missing_ids_preview": missing[:20],
            "failed_ids_preview": failed[:20],
            "unexpected_ids_preview": unexpected[:20],
            "incompatible_prompt_ids_preview": incompatible_prompt[:20],
        },
        "subtasks": task_metrics,
        "groups": group_metrics,
        "overall_macro_accuracy": sum(task_accuracies) / len(task_accuracies) if task_accuracies else None,
        "overall_micro_accuracy": (
            sum(map(sum, values_by_task.values())) / evaluated if evaluated else None
        ),
        "observed_subtasks": sorted(observed_subtasks),
        "expected_subtasks": sorted(EXPECTED_ABBREVIATIONS),
        "scope_note": (
            "This is the public 3,080-sample XLRS-Bench-lite VQA protocol. "
            "It does not include detailed captioning or the two visual-grounding subtasks "
            "and must not be reported as the full 45,942-annotation XLRS-Bench."
        ),
    }


def _load_saved_dataset(dataset_root: Path, split: str):
    try:
        from datasets import DatasetDict, load_from_disk
    except ImportError as exc:
        raise RuntimeError(
            "XLRS evaluation requires the 'datasets' package from requirements.txt"
        ) from exc
    dataset = load_from_disk(str(dataset_root))
    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise KeyError(f"split {split!r} not found; available={list(dataset)}")
        return dataset[split]
    if split not in {"train", "all"}:
        raise KeyError("single saved Dataset supports only --split train or all")
    return dataset


def prepare_references(dataset_root: Path, split: str) -> list[dict[str, Any]]:
    """Create a small immutable reference manifest without duplicating image bytes."""
    dataset = _load_saved_dataset(dataset_root, split)
    metadata_dataset = dataset.remove_columns("image")
    rows: list[dict[str, Any]] = []
    for dataset_row, item in enumerate(metadata_dataset):
        raw_name = _resolve_subtask_name(item)
        subtask, group = SUBTASKS[raw_name]
        sample_index = item.get("index", dataset_row)
        rows.append({
            "id": f"xlrs-lite-{dataset_row:06d}",
            "dataset_row": dataset_row,
            "source_index": int(sample_index),
            "question": str(item["question"]),
            "options": [str(value) for value in item["multi-choice options"]],
            "answer": str(item["answer"]),
            "subtask": subtask,
            "group": group,
            "source_l2_category": raw_name,
        })
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("generated XLRS-Bench-lite dataset-row id is not unique")
    return rows


def _generate_one(module: Any, images: list[Any], prompt: str) -> str:
    processor = module.model.processor
    rgb_images = [image.convert("RGB") for image in images]
    content = [
        {"type": "image", "image": image}
        for image in rgb_images
    ]
    content.append({"type": "text", "text": prompt})
    chat_text = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
    )
    model_inputs = dict(
        processor(text=[chat_text], images=rgb_images, return_tensors="pt")
    )
    token_count = input_token_count(model_inputs)
    model_inputs["max_new_tokens"] = 16
    outputs = generate_with_model(module.model, model_inputs, fallback_device=module.device)
    return extract_answer(outputs, processor, input_token_count=token_count)


def repair_resume_predictions(
    references: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    *,
    required_prompt_protocol: str | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Keep successful rows, re-normalize them, and discard retryable errors."""
    reference_by_id = {str(row["id"]): row for row in references}
    repaired: list[dict[str, Any]] = []
    discarded = 0
    for prediction in predictions:
        if (
            prediction.get("status") != "success"
            or (
                required_prompt_protocol is not None
                and prediction.get("prompt_protocol_id") != required_prompt_protocol
            )
        ):
            discarded += 1
            continue
        row = dict(prediction)
        reference = reference_by_id.get(str(row["id"]))
        if reference is not None:
            source_answer = row.get("raw_answer", row.get("answer", ""))
            row["answer"] = normalize_prediction_choice(
                source_answer,
                reference.get("options", []),
                multi_select=reference.get("subtask") in MULTI_SELECT_SUBTASKS,
            )
        repaired.append(row)
    return repaired, discarded


def _merge_resource_peaks(
    previous_result: dict[str, Any],
    current: dict[str, Any],
) -> dict[str, Any]:
    """Preserve peak evidence when a failed subset is resumed later."""
    previous_generation = previous_result.get("generation", {})
    previous = (
        previous_generation.get("resources_peak_across_invocations")
        or previous_generation.get("resources_this_invocation")
        or {}
    )
    if not previous:
        return dict(current)
    merged = dict(current)
    for key in (
        "peak_process_rss_bytes",
        "peak_process_gpu_used_bytes",
        "peak_torch_allocated_bytes",
        "peak_torch_reserved_bytes",
        "peak_device_used_bytes",
    ):
        values = [value for value in (previous.get(key), current.get(key)) if value is not None]
        if values:
            merged[key] = max(values)
    merged["samples"] = int(previous.get("samples", 0)) + int(current.get("samples", 0))
    merged["aggregation"] = "maximum peaks across original and resumed invocations"
    if merged.get("peak_process_gpu_used_bytes") is not None:
        merged["report_primary_gpu_memory_field"] = "peak_process_gpu_used_bytes"
    elif merged.get("peak_torch_reserved_bytes") is not None:
        merged["report_primary_gpu_memory_field"] = "peak_torch_reserved_bytes"
    return merged


def run_vqa(args: argparse.Namespace) -> int:
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    references = load_jsonl(args.references)
    if args.max_samples is not None:
        references = references[: args.max_samples]
    dataset = _load_saved_dataset(dataset_root, args.split)
    destination = Path(args.predictions).expanduser().resolve()
    existing_all = load_jsonl(destination) if args.resume and destination.is_file() else []
    incompatible_existing = sum(
        row.get("status") == "success"
        and row.get("prompt_protocol_id") != PROMPT_PROTOCOL_ID
        for row in existing_all
    )
    existing, discarded_for_retry = repair_resume_predictions(
        references,
        existing_all,
        required_prompt_protocol=PROMPT_PROTOCOL_ID,
    )
    previous_result: dict[str, Any] = {}
    output_path = Path(args.output).expanduser().resolve()
    if args.resume and output_path.is_file():
        previous_result = json.loads(output_path.read_text(encoding="utf-8"))
    if args.resume and destination.is_file():
        write_jsonl(destination, existing)
    completed_ids = {str(row["id"]) for row in existing}
    destination.parent.mkdir(parents=True, exist_ok=True)
    config = default_config("visual_qa", PROJECT_ROOT, args.device, args.precision)
    if args.config:
        override = json.loads(Path(args.config).read_text(encoding="utf-8"))
        config.update(override)
    init_started = time.perf_counter()
    module = load_module("visual_qa", config)
    module_init_ms = (time.perf_counter() - init_started) * 1000
    mode = "a" if args.resume and destination.is_file() else "w"
    generated_count = 0
    warmup_latencies: list[float] = []
    with ResourceSampler(
        device_index=int(str(args.device).split(":")[-1]) if "cuda" in args.device else 0
    ) as sampler, destination.open(mode, encoding="utf-8", newline="\n") as handle:
        for reference in references[: max(0, args.warmup)]:
            item = dataset[int(reference["dataset_row"])]
            warmup_started = time.perf_counter()
            _generate_one(
                module,
                list(item["image"]),
                official_prompt(reference["question"], reference["options"], reference["subtask"]),
            )
            warmup_latencies.append((time.perf_counter() - warmup_started) * 1000)
        for reference in references:
            sample_id = str(reference["id"])
            if sample_id in completed_ids:
                continue
            started = time.perf_counter()
            prediction: dict[str, Any] = {"id": sample_id}
            try:
                item = dataset[int(reference["dataset_row"])]
                images = list(item["image"])
                raw_answer = _generate_one(
                    module,
                    images,
                    official_prompt(reference["question"], reference["options"], reference["subtask"]),
                )
                prediction.update({
                    "status": "success",
                    "prompt_protocol_id": PROMPT_PROTOCOL_ID,
                    "answer": normalize_prediction_choice(
                        raw_answer,
                        reference["options"],
                        multi_select=reference["subtask"] in MULTI_SELECT_SUBTASKS,
                    ),
                    "raw_answer": raw_answer,
                })
            except Exception as exc:  # retain per-sample evidence and continue
                prediction.update({
                    "status": "error",
                    "error": str(exc),
                    "error_type": type(exc).__name__,
                })
            prediction["wall_time_ms"] = round((time.perf_counter() - started) * 1000, 4)
            handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
            handle.flush()
            generated_count += 1
    predictions = load_jsonl(destination)
    result = score_vqa(references, predictions)
    successful_latencies = [
        float(row["wall_time_ms"])
        for row in predictions
        if row.get("status") == "success" and row.get("wall_time_ms") is not None
    ]
    resources_this_invocation = sampler.summary()
    result["generation"] = {
        "predictions": str(destination),
        "module_initialization_ms": round(module_init_ms, 4),
        "generated_this_invocation": generated_count,
        "resumed_existing_predictions": len(existing),
        "discarded_predictions_for_retry": discarded_for_retry,
        "discarded_incompatible_prompt_predictions": incompatible_existing,
        "warmup_samples": min(max(0, args.warmup), len(references)),
        "warmup_latency_including_lazy_load": latency_summary(warmup_latencies),
        "batch_size": 1,
        "latency": latency_summary(successful_latencies),
        "resources_this_invocation": resources_this_invocation,
        "resources_peak_across_invocations": _merge_resource_peaks(
            previous_result,
            resources_this_invocation,
        ),
        "environment": environment_snapshot(),
        "config": json.loads(json.dumps(config, default=str)),
    }
    result["inputs"] = {
        "dataset_root": "<XLRS_ROOT>/XLRS-Bench-lite",
        "split": args.split,
        "references": str(Path(args.references).resolve()),
        "references_sha256": sha256_file(args.references),
    }
    identity = {}
    for key, path in {
        "package_manifest_sha256": PROJECT_ROOT / "PACKAGE_MANIFEST.json",
        "artifact_inventory_sha256": PROJECT_ROOT / "evaluation" / "artifact-inventory.json",
    }.items():
        if path.is_file():
            identity[key] = sha256_file(path)
    result["release_identity"] = identity
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["coverage"]["failed_count"] == 0 else 1


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description=__doc__)
    subparsers = root.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare-vqa")
    prepare.add_argument("--dataset-root", required=True)
    prepare.add_argument("--split", default="train")
    prepare.add_argument("--output", required=True)
    run = subparsers.add_parser("run-vqa")
    run.add_argument("--dataset-root", required=True)
    run.add_argument("--split", default="train")
    run.add_argument("--references", required=True)
    run.add_argument("--predictions", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--device", default="cuda:0")
    run.add_argument("--precision", default="bf16")
    run.add_argument("--config")
    run.add_argument("--max-samples", type=int)
    run.add_argument("--warmup", type=int, default=1)
    run.add_argument("--resume", action="store_true")
    score = subparsers.add_parser("score-vqa")
    score.add_argument("--references", required=True)
    score.add_argument("--predictions", required=True)
    score.add_argument("--output", required=True)
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.command == "prepare-vqa":
        rows = prepare_references(Path(args.dataset_root), args.split)
        write_jsonl(args.output, rows)
        print(json.dumps({"samples": len(rows), "output": str(Path(args.output).resolve())}, indent=2))
        return 0
    if args.command == "run-vqa":
        return run_vqa(args)
    result = score_vqa(load_jsonl(args.references), load_jsonl(args.predictions))
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["coverage"]["failed_count"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
