"""Evaluate color-conditioned MME-RealWorld counting without rewriting history."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import re
import sys
from typing import Any, Callable, Dict, Optional, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting import ObjectCountingModule
from modules.object_counting.scripts.evaluate_mme import (
    OBJECT_PATTERNS,
    parse_mme_count_sample,
)
from modules.object_counting.src.metrics import CountingMetricAccumulator
from shared.attribute_filters import extract_color
from shared.spatial_regions import (
    contains_complex_spatial_relation,
    extract_coarse_region_bbox,
)


ModuleCallable = Callable[[Dict[str, Any]], Dict[str, Any]]


def parse_mme_color_count_sample(
    sample: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Parse one supported MME count question with an explicit color condition."""
    question = str(sample.get("Text", ""))
    target_match = re.match(
        r"\s*how\s+many\s+(.+?)\s+"
        r"(?:are|is|were|was|can|do|does|did|have|has)\b",
        question,
        flags=re.IGNORECASE,
    )
    if target_match is None:
        return None
    target_phrase = target_match.group(1).strip()
    relation_clause = question[target_match.start(1):]
    if contains_complex_spatial_relation(relation_clause):
        return None
    object_type = next(
        (
            name
            for pattern, name in OBJECT_PATTERNS
            if re.search(pattern, target_phrase, re.IGNORECASE)
        ),
        None,
    )
    if object_type is None:
        return None
    if re.search(
        r"\b(?:non[-\s]?|not\s+)"
        r"(?:red|white|blue|black|yellow|green|gray|grey|silver)\b",
        target_phrase,
        flags=re.IGNORECASE,
    ):
        return None
    color = extract_color(target_phrase)
    if color is None:
        return None
    parsed = parse_mme_count_sample(sample)
    if parsed is None:
        return None
    parsed["object_type"] = object_type
    parsed["target_phrase"] = target_phrase
    parsed["attribute_filters"] = {"color": color}
    parsed["region_bbox"] = extract_coarse_region_bbox(question)
    return parsed


def evaluate_color_conditioned_samples(
    raw_samples: Sequence[Dict[str, Any]],
    *,
    dataset_root: Path,
    module: ModuleCallable,
    max_samples: int | None = None,
    sample_seed: int = 17,
) -> Dict[str, Any]:
    """Evaluate color-conditioned count questions through the module interface."""
    all_parsed = [
        item
        for item in (
            parse_mme_color_count_sample(sample) for sample in raw_samples
        )
        if item is not None
    ]
    selected = _stratified_selection(
        all_parsed,
        max_samples=max_samples,
        seed=sample_seed,
    )
    accumulator = CountingMetricAccumulator()
    multiple_choice_correct_total = 0
    evaluated = 0
    missing_images = 0
    sample_results: list[Dict[str, Any]] = []
    for sample in selected:
        image = dataset_root / str(sample["image"])
        if not image.is_file():
            missing_images += 1
            continue
        inputs: Dict[str, Any] = {
            "image": str(image),
            "object_type": sample["object_type"],
            "attribute_filters": dict(sample["attribute_filters"]),
        }
        if sample["region_bbox"] is not None:
            inputs.update({
                "region_bbox": list(sample["region_bbox"]),
                "counting_mode": "regional",
            })
        elif sample["region"]:
            inputs.update({"region": sample["region"], "counting_mode": "regional"})
        result = module(inputs)
        if result.get("status") != "success":
            raise RuntimeError(f"MME color-conditioned inference failed: {result}")
        predicted = int(result["count"])
        accumulator.update(
            class_name=sample["object_type"],
            predicted_count=predicted,
            target_count=int(sample["target_count"]),
        )
        choices = sample["numeric_choices"]
        is_multiple_choice_correct = False
        if choices:
            predicted_letter = min(
                choices,
                key=lambda letter: (abs(choices[letter] - predicted), letter),
            )
            is_multiple_choice_correct = (
                predicted_letter == sample["ground_truth_letter"]
            )
            multiple_choice_correct_total += int(is_multiple_choice_correct)
        color_summary = result.get("color_filter_summary") or {}
        sample_results.append({
            "question_id": sample["question_id"],
            "image": sample["image"],
            "object_type": sample["object_type"],
            "color": sample["attribute_filters"]["color"],
            "region_bbox": sample["region_bbox"],
            "target_count": int(sample["target_count"]),
            "predicted_count": predicted,
            "absolute_error": abs(predicted - int(sample["target_count"])),
            "multiple_choice_correct": is_multiple_choice_correct,
            "inference_strategy": result.get("inference_strategy"),
            "processed_tiles": result.get("processed_tiles"),
            "detector_candidates": color_summary.get("candidate_count"),
            "color_matches": color_summary.get("matched_count"),
            "color_score_threshold": color_summary.get("score_threshold"),
        })
        evaluated += 1
    return {
        "color_conditioned_questions_total": len(all_parsed),
        "selected_questions": len(selected),
        "evaluated": evaluated,
        "missing_images": missing_images,
        "multiple_choice_accuracy": (
            multiple_choice_correct_total / evaluated if evaluated else 0.0
        ),
        "count_metrics": accumulator.compute(),
        "samples": sample_results,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Color-conditioned MME-RealWorld count evaluation"
    )
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--annotation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--sample-seed", type=int, default=17)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--precision", choices=["fp32", "fp16", "bf16"], default="bf16"
    )
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = Path(args.dataset_root).expanduser().resolve()
        annotation = (
            Path(args.annotation).expanduser().resolve()
            if args.annotation
            else root / "MME_RealWorld.json"
        )
        plan = {
            "module": "object_counting",
            "action": "mme_color_conditioned_evaluation",
            "dataset_root": str(root),
            "annotation": str(annotation),
            "checkpoint": str(Path(args.checkpoint).expanduser()),
            "max_samples": args.max_samples,
            "sample_seed": args.sample_seed,
            "selection_use": "post_selection_color_stress_only",
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        raw_samples = json.loads(annotation.read_text(encoding="utf-8"))
        module = ObjectCountingModule({
            "mock_mode": False,
            "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
            "device": args.device,
            "precision": args.precision,
            "min_confidence": args.min_confidence,
        })
        metrics = evaluate_color_conditioned_samples(
            raw_samples,
            dataset_root=root,
            module=module,
            max_samples=args.max_samples,
            sample_seed=args.sample_seed,
        )
        result = {
            **plan,
            "dry_run": False,
            "raw_questions": len(raw_samples),
            **metrics,
            "limitations": [
                "Color filtering uses deterministic RGB evidence inside detected boxes",
                "Low resolution, shadows, and false-color imagery can reduce reliability",
                "Results are post-selection stress evidence only",
            ],
        }
        if args.output_json:
            output = Path(args.output_json).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"[object_counting evaluate_mme_color] {error}", file=sys.stderr)
        return 2


def _stratified_selection(
    samples: Sequence[Dict[str, Any]],
    *,
    max_samples: int | None,
    seed: int,
) -> list[Dict[str, Any]]:
    """Select a deterministic round-robin sample across object/color strata."""
    if max_samples is None or max_samples >= len(samples):
        return list(samples)
    if max_samples < 0:
        raise ValueError("max_samples must be non-negative")
    grouped: dict[tuple[str, str], list[Dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        grouped[(
            str(sample["object_type"]),
            str(sample["attribute_filters"]["color"]),
        )].append(sample)
    generator = random.Random(seed)
    groups = []
    for key in sorted(grouped):
        values = list(grouped[key])
        generator.shuffle(values)
        groups.append(values)
    generator.shuffle(groups)
    selected: list[Dict[str, Any]] = []
    while len(selected) < max_samples and groups:
        remaining = []
        for values in groups:
            if values and len(selected) < max_samples:
                selected.append(values.pop())
            if values:
                remaining.append(values)
        groups = remaining
    return selected


if __name__ == "__main__":
    raise SystemExit(main())
