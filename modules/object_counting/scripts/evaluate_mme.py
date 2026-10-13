"""Run a post-selection MME-RealWorld remote-sensing count stress test."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import json
import re
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting import ObjectCountingModule
from modules.object_counting.src.metrics import CountingMetricAccumulator


OBJECT_PATTERNS = (
    (r"\b(cars?|trucks?|buses?|vehicles?)\b", "vehicle"),
    (r"\b(ships?|boats?|yachts?)\b", "ship"),
    (r"\b(airplanes?|aircraft|planes?)\b", "airplane"),
    (r"\bhelicopters?\b", "helicopter"),
    (r"\bbuildings?\b", "building"),
    (r"\bbridges?\b", "bridge"),
    (r"\b(storage tanks?|tanks?)\b", "storage-tank"),
    (r"\btennis courts?\b", "tennis-court"),
    (r"\bbasketball courts?\b", "basketball-court"),
    (r"\bswimming pools?\b", "swimming-pool"),
)
NUMBER_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}


def parse_mme_count_sample(sample: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse one supported remote-sensing count question conservatively."""
    if "remote" not in str(sample.get("Subtask", "")).lower():
        return None
    if str(sample.get("Category", "")).lower() != "count":
        return None
    question = str(sample.get("Text", ""))
    object_type = next(
        (name for pattern, name in OBJECT_PATTERNS if re.search(pattern, question, re.I)),
        None,
    )
    if object_type is None:
        return None
    truth_letter = str(sample.get("Ground truth", "")).strip().upper()
    choices = sample.get("Answer choices", [])
    truth_count = None
    numeric_choices: Dict[str, int] = {}
    for choice in choices:
        match = re.match(r"\(([A-E])\)\s*(.*)", str(choice).strip(), re.I)
        if not match:
            continue
        letter, answer = match.group(1).upper(), match.group(2).strip().lower()
        digit = re.search(r"\b\d+\b", answer)
        value = int(digit.group()) if digit else NUMBER_WORDS.get(answer.rstrip("."))
        if value is not None:
            numeric_choices[letter] = value
            if letter == truth_letter:
                truth_count = value
    if truth_count is None:
        return None
    region_tokens = []
    lowered = question.lower()
    for token in ("top", "bottom", "left", "right", "center"):
        if re.search(rf"\b{token}\b", lowered):
            region_tokens.append(token)
    return {
        "question_id": sample.get("Question_id"),
        "image": sample.get("Image"),
        "object_type": object_type,
        "region": " ".join(region_tokens) or None,
        "target_count": truth_count,
        "ground_truth_letter": truth_letter,
        "numeric_choices": numeric_choices,
        "has_ignored_attributes": bool(
            re.search(
                r"\b(red|white|blue|black|yellow|green|gray|silver|below|above|near|inside)\b",
                lowered,
            )
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MME-RealWorld count stress test")
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--annotation")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-json")
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="bf16")
    parser.add_argument("--min-confidence", type=float, default=0.3)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        root = Path(args.dataset_root).expanduser().resolve()
        annotation = Path(args.annotation).expanduser().resolve() if args.annotation else root / "MME_RealWorld.json"
        plan = {
            "module": "object_counting",
            "action": "mme_stress_test",
            "dataset_root": str(root),
            "annotation": str(annotation),
            "checkpoint": str(Path(args.checkpoint).expanduser()),
            "max_samples": args.max_samples,
            "selection_use": "post_selection_stress_only",
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        raw_samples = json.loads(annotation.read_text(encoding="utf-8"))
        all_parsed = [
            item
            for item in (parse_mme_count_sample(sample) for sample in raw_samples)
            if item
        ]
        parsed = all_parsed
        if args.max_samples is not None:
            parsed = parsed[: int(args.max_samples)]
        module = ObjectCountingModule({
            "mock_mode": False,
            "checkpoint": str(Path(args.checkpoint).expanduser().resolve()),
            "device": args.device,
            "precision": args.precision,
            "min_confidence": args.min_confidence,
        })
        accumulator = CountingMetricAccumulator()
        mc_correct = 0
        evaluated = 0
        missing_images = 0
        ignored_attribute_samples = 0
        for sample in parsed:
            image = root / str(sample["image"])
            if not image.is_file():
                missing_images += 1
                continue
            inputs: Dict[str, Any] = {
                "image": str(image),
                "object_type": sample["object_type"],
            }
            if sample["region"]:
                inputs.update({"region": sample["region"], "counting_mode": "regional"})
            result = module(inputs)
            if result.get("status") != "success":
                raise RuntimeError(f"MME inference failed: {result}")
            predicted = int(result["count"])
            accumulator.update(
                class_name=sample["object_type"],
                predicted_count=predicted,
                target_count=int(sample["target_count"]),
            )
            choices = sample["numeric_choices"]
            if choices:
                predicted_letter = min(
                    choices,
                    key=lambda letter: (abs(choices[letter] - predicted), letter),
                )
                mc_correct += int(predicted_letter == sample["ground_truth_letter"])
            evaluated += 1
            ignored_attribute_samples += int(sample["has_ignored_attributes"])
        result = {
            **plan,
            "dry_run": False,
            "raw_questions": len(raw_samples),
            "parseable_count_questions_total": len(all_parsed),
            "selected_count_questions": len(parsed),
            "evaluated": evaluated,
            "missing_images": missing_images,
            "ignored_attribute_samples": ignored_attribute_samples,
            "multiple_choice_accuracy": mc_correct / evaluated if evaluated else 0.0,
            "count_metrics": accumulator.compute(),
            "limitations": [
                "No color-conditioned detection",
                "Complex landmark-relative regions are approximated by coarse spatial tokens",
                "Results are post-selection stress evidence only",
            ],
        }
        if args.output_json:
            output = Path(args.output_json).expanduser()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, json.JSONDecodeError) as error:
        print(f"[object_counting evaluate_mme] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
