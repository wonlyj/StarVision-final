"""Evaluation entry point for visual question answering."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.visual_qa.src.utils import (
    answers_equivalent,
    classify_question_type,
    normalize_answer,
    should_refuse,
)
from modules.visual_qa.src.data import canonicalize_question_type
from modules.visual_qa.src.module import VisualQAModule
from shared.mllm_runtime import clear_shared_mllm_runtimes


METRICS = [
    "accuracy",
    "accuracy_by_type",
    "equivalent_accuracy",
    "equivalent_accuracy_by_type",
    "sample_count_by_type",
    "prediction_coverage",
    "refusal_accuracy",
]


def build_parser() -> argparse.ArgumentParser:
    """Build the visual-QA evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate visual QA")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--data-root")
    parser.add_argument("--adapter-path", default="modules/visual_qa/weights/lora_adapter")
    parser.add_argument("--base-model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--precision",
        default="int4",
        choices=["int4", "int8", "fp16", "bf16", "fp32"],
    )
    parser.add_argument("--language", default="en", choices=["zh", "en"])
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--predictions")
    parser.add_argument("--references")
    parser.add_argument("--output")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the visual-QA metric evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "evaluate",
        "module": "visual_qa",
        "dataset": args.dataset,
        "metrics": METRICS,
        "adapter_path": args.adapter_path,
        "generate": bool(args.generate),
        "base_model": args.base_model,
        "device": args.device,
        "precision": args.precision,
        "language": args.language,
        "max_samples": args.max_samples,
        "require_complete": bool(args.require_complete),
    }
    if args.data_root:
        plan["data_root"] = args.data_root

    if args.dry_run:
        print_json(plan)
        return 0

    if not args.predictions or not args.references:
        print(
            "--predictions and --references are required unless --dry-run is used",
            file=sys.stderr,
        )
        return 2

    try:
        generation_summary = None
        if args.generate:
            generation_summary = generate_prediction_file(
                Path(args.references),
                Path(args.predictions),
                adapter_path=args.adapter_path,
                base_model=args.base_model,
                device=args.device,
                precision=args.precision,
                language=args.language,
                local_files_only=bool(args.local_files_only),
                max_samples=args.max_samples,
            )
        result = evaluate_prediction_file(
            Path(args.predictions),
            Path(args.references),
            dataset=args.dataset,
            require_complete=bool(args.require_complete),
        )
        if generation_summary is not None:
            result["generation"] = generation_summary
        if args.output:
            output = Path(args.output).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print_json(result)
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def generate_prediction_file(
    references_path: Path,
    predictions_path: Path,
    *,
    adapter_path: str,
    base_model: str,
    device: str,
    precision: str,
    language: str,
    local_files_only: bool,
    max_samples: int | None,
) -> dict[str, Any]:
    """Generate predictions through the production shared-MLLM module path."""
    rows = load_jsonl(references_path)
    if max_samples is not None:
        rows = rows[:max_samples]
    output = predictions_path.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    resolved_adapter = Path(adapter_path).expanduser()
    if not resolved_adapter.is_absolute():
        resolved_adapter = PROJECT_ROOT / resolved_adapter
    resolved_adapter = resolved_adapter.resolve()
    module = VisualQAModule({
        "mock_mode": False,
        "device": device,
        "precision": precision,
        "adapter_name": "visual_qa",
        "adapter_path": str(resolved_adapter),
        "language": language,
        "refusal_enabled": True,
        "shared_mllm": {
            "model_path": base_model,
            "device": device,
            "precision": precision,
            "fallback_precisions": [precision],
            "local_files_only": local_files_only,
        },
    })
    generated = 0
    try:
        with output.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                sample_id = str(row.get("id") or row.get("question_id") or "")
                question = str(row.get("question") or "").strip()
                image = row.get("image")
                if not image and isinstance(row.get("images"), list) and row["images"]:
                    image = row["images"][0]
                if not sample_id or not question or not image:
                    raise ValueError(
                        "generation references require id, image, and question"
                    )
                explicit_question_type = (
                    row.get("raw_question_type")
                    or row.get("question_type")
                )
                raw_question_type = str(
                    explicit_question_type
                    or classify_question_type(question)
                )
                question_type = canonicalize_question_type(raw_question_type)
                inputs = {
                    "image": str(image),
                    "question": question,
                    "language": str(row.get("language") or language),
                }
                if explicit_question_type:
                    inputs["question_type"] = question_type
                result = module(inputs)
                if result.get("status") != "success":
                    raise RuntimeError(
                        f"prediction failed for {sample_id}: "
                        f"{result.get('error', 'unknown module error')}"
                    )
                prediction = {
                    "id": sample_id,
                    "answer": str(result["answer"]),
                    "question_type": question_type,
                    "raw_question_type": raw_question_type,
                    "refusal": bool(result.get("refusal", False)),
                    "inference_time_ms": float(
                        result.get("inference_time_ms", 0.0)
                    ),
                }
                handle.write(json.dumps(prediction, ensure_ascii=False) + "\n")
                handle.flush()
                generated += 1
    finally:
        clear_shared_mllm_runtimes()
    return {
        "predictions": str(output),
        "generated_samples": generated,
        "adapter_path": str(resolved_adapter),
        "base_model": base_model,
        "device": device,
        "precision": precision,
    }


def evaluate_prediction_file(
    predictions_path: Path,
    references_path: Path,
    *,
    dataset: str = "VRSBench",
    require_complete: bool = False,
) -> dict[str, Any]:
    """Evaluate answer predictions against reference JSONL records."""
    predictions = load_predictions(predictions_path)
    references = load_references(references_path)
    missing_prediction_ids = sorted(set(references) - set(predictions))
    unexpected_prediction_ids = sorted(set(predictions) - set(references))
    if require_complete and (
        missing_prediction_ids or unexpected_prediction_ids
    ):
        raise ValueError(
            "prediction/reference id mismatch: "
            f"missing={len(missing_prediction_ids)}, "
            f"unexpected={len(unexpected_prediction_ids)}"
        )
    per_type: dict[str, list[bool]] = defaultdict(list)
    equivalent_per_type: dict[str, list[bool]] = defaultdict(list)
    refusal_matches: list[bool] = []
    matched = 0
    correct = 0
    equivalent_correct = 0

    for sample_id, prediction in predictions.items():
        reference = references.get(sample_id)
        if reference is None:
            continue
        matched += 1
        expected_answer = normalize_answer(reference["answer"])
        predicted_answer = normalize_answer(prediction["answer"])
        is_correct = expected_answer == predicted_answer
        is_equivalent = answers_equivalent(
            prediction["answer"],
            reference["answer"],
            reference.get("acceptable_answers"),
        )
        correct += int(is_correct)
        equivalent_correct += int(is_equivalent)
        question_type = canonicalize_question_type(
            str(reference.get("question_type") or "scene")
        )
        per_type[question_type].append(is_correct)
        equivalent_per_type[question_type].append(is_equivalent)
        expected_refusal = reference.get("refusal")
        if isinstance(expected_refusal, bool):
            predicted_value = prediction.get("refusal")
            predicted_refusal = (
                predicted_value
                if isinstance(predicted_value, bool)
                else should_refuse(str(prediction["answer"]))
            )
            refusal_matches.append(expected_refusal == predicted_refusal)

    if matched == 0:
        raise ValueError("no prediction ids matched reference ids")

    refusal_accuracy = None
    refusal_status = "not_computable: references have no explicit refusal labels"
    if refusal_matches:
        refusal_accuracy = round(
            sum(refusal_matches) / len(refusal_matches),
            6,
        )
        refusal_status = "computed"

    return {
        "action": "evaluate",
        "module": "visual_qa",
        "dataset": dataset,
        "evaluated_samples": matched,
        "metrics": {
            "accuracy": round(correct / matched, 6),
            "accuracy_by_type": {
                key: round(sum(values) / len(values), 6)
                for key, values in sorted(per_type.items())
            },
            "equivalent_accuracy": round(equivalent_correct / matched, 6),
            "equivalent_accuracy_by_type": {
                key: round(sum(values) / len(values), 6)
                for key, values in sorted(equivalent_per_type.items())
            },
            "sample_count_by_type": {
                key: len(values)
                for key, values in sorted(per_type.items())
            },
            "prediction_coverage": round(matched / len(references), 6),
            "reference_count": len(references),
            "prediction_count": len(predictions),
            "missing_prediction_count": len(missing_prediction_ids),
            "unexpected_prediction_count": len(unexpected_prediction_ids),
            "refusal_accuracy": refusal_accuracy,
            "refusal_status": refusal_status,
        },
    }


def load_predictions(path: Path) -> dict[str, dict[str, Any]]:
    """Load prediction answers keyed by sample id."""
    rows = load_jsonl(path)
    _require_unique_sample_ids(rows, kind="prediction")
    predictions: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("id", ""))
        answer = row.get("answer") or row.get("prediction")
        if sample_id and answer is not None:
            predictions[sample_id] = {"answer": str(answer)}
            if isinstance(row.get("refusal"), bool):
                predictions[sample_id]["refusal"] = bool(row["refusal"])
    if not predictions:
        raise ValueError(f"no predictions found in {path}")
    return predictions


def load_references(path: Path) -> dict[str, dict[str, Any]]:
    """Load reference answers keyed by sample id."""
    rows = load_jsonl(path)
    _require_unique_sample_ids(rows, kind="reference")
    references: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("id", ""))
        answer = row.get("answer") or row.get("gt_answer") or row.get("label")
        if not sample_id or answer is None:
            continue
        question = str(row.get("question", ""))
        raw_question_type = str(
            row.get("raw_question_type")
            or row.get("question_type")
            or classify_question_type(question)
        )
        question_type = canonicalize_question_type(raw_question_type)
        references[sample_id] = {
            "answer": str(answer),
            "question_type": question_type,
            "raw_question_type": raw_question_type,
        }
        acceptable_answers = row.get("acceptable_answers") or row.get("aliases")
        if isinstance(acceptable_answers, list):
            references[sample_id]["acceptable_answers"] = [
                str(value) for value in acceptable_answers
            ]
        if (
            isinstance(row.get("refusal"), bool)
            and row.get("refusal_labeled") is not False
        ):
            references[sample_id]["refusal"] = bool(row["refusal"])
    if not references:
        raise ValueError(f"no references found in {path}")
    return references


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _require_unique_sample_ids(rows: list[dict[str, Any]], *, kind: str) -> None:
    """Fail before an ID-keyed dict could silently overwrite a sample."""
    seen: set[str] = set()
    duplicates: list[str] = []
    for row in rows:
        sample_id = str(row.get("id") or row.get("question_id") or "")
        if not sample_id:
            continue
        if sample_id in seen:
            duplicates.append(sample_id)
            if len(duplicates) >= 3:
                break
        seen.add(sample_id)
    if duplicates:
        examples = ", ".join(sorted(set(duplicates)))
        raise ValueError(f"duplicate sample id(s) in {kind} JSONL: {examples}")


if __name__ == "__main__":
    raise SystemExit(main())
