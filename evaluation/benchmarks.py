"""Separate aggregators for MME-Real-RS and XLRS-Bench pressure tests."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

from evaluation.inference import generate_predictions
from evaluation.io import PROJECT_ROOT, load_jsonl, rows_by_id, sha256_file, write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("benchmark", choices=("mme-real-rs", "xlrs-bench"))
    parser.add_argument("--references", required=True)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--config")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--claim-metadata", help="JSON locking full dataset identity and official subtask list")
    parser.add_argument("--dataset-complete", action="store_true")
    args = parser.parse_args()
    if args.benchmark == "xlrs-bench":
        parser.error(
            "XLRS-Bench has heterogeneous VQA, grounding, and captioning protocols; "
            "use 'python -m evaluation.xlrs_vqa' for the public 13-subtask "
            "XLRS-Bench-lite VQA release. Do not aggregate all 16 subtasks as accuracy."
        )
    reference_rows = load_jsonl(args.references)
    if args.generate:
        override = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
        generate_predictions(
            "visual_qa",
            reference_rows,
            args.predictions,
            project_root=Path(__file__).resolve().parents[1],
            device=args.device,
            precision=args.precision,
            config_override=override,
            warmup=args.warmup,
        )
    references = rows_by_id(reference_rows)
    predictions = rows_by_id(load_jsonl(args.predictions))
    common = sorted(set(references) & set(predictions))
    missing = sorted(set(references) - set(predictions))
    unexpected = sorted(set(predictions) - set(references))
    failed = sorted(key for key in common if predictions[key].get("status") == "error")
    common = [key for key in common if key not in failed]
    metadata = json.loads(Path(args.claim_metadata).read_text(encoding="utf-8")) if args.claim_metadata else None
    if args.benchmark == "mme-real-rs":
        correct = sum(str(predictions[key].get("choice", predictions[key].get("answer", ""))).strip().casefold() == str(references[key]["choice"]).strip().casefold() for key in common)
        eligible = _benchmark_claim(metadata, "MME-Real-RS", reference_rows, args.references, missing, unexpected, failed)
        payload = {"benchmark": "MME-Real-RS", "accuracy": correct / len(common) if common else None, "evaluated": len(common), "reference_count": len(references), "official_claim_eligible": eligible["eligible"], "claim_validation": eligible}
    else:
        by_task: dict[str, list[int]] = defaultdict(list)
        by_group: dict[str, list[int]] = defaultdict(list)
        for key in common:
            reference = references[key]
            correct = int(str(predictions[key].get("answer", "")).strip().casefold() == str(reference["answer"]).strip().casefold())
            by_task[str(reference["subtask"])].append(correct)
            by_group[str(reference["group"])].append(correct)
        eligible = _benchmark_claim(metadata, "XLRS-Bench", reference_rows, args.references, missing, unexpected, failed)
        expected_subtasks = set(metadata.get("expected_subtasks", [])) if metadata else set()
        if set(by_task) != expected_subtasks or len(expected_subtasks) != 16:
            eligible["eligible"] = False
            eligible["reasons"].append("observed subtasks must exactly equal the 16 names locked in claim metadata")
        if set(by_group) != {"perception", "reasoning"}:
            eligible["eligible"] = False
            eligible["reasons"].append("groups must be exactly perception and reasoning")
        payload = {
            "benchmark": "XLRS-Bench",
            "dataset_complete": bool(args.dataset_complete),
            "official_claim_eligible": bool(args.dataset_complete) and eligible["eligible"],
            "claim_validation": eligible,
            "subtasks": {key: {"accuracy": sum(values) / len(values), "samples": len(values)} for key, values in sorted(by_task.items())},
            "groups": {key: {"accuracy": sum(values) / len(values), "samples": len(values)} for key, values in sorted(by_group.items())},
            "overall": sum(map(sum, by_task.values())) / sum(map(len, by_task.values())) if by_task else None,
            "evaluated": len(common),
            "reference_count": len(references),
            "warning": None if args.dataset_complete else "Local XLRS-Bench is marked incomplete; this output is diagnostic and must not be reported as a formal full-benchmark result.",
        }
    write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 0


def _benchmark_claim(metadata, dataset, rows, reference_path, missing, unexpected, failed):
    reasons = []
    if metadata is None:
        return {"eligible": False, "reasons": ["--claim-metadata is required for formal benchmark results"]}
    expected = {
        "dataset": dataset,
        "sample_count": len(rows),
        "manifest_sha256": sha256_file(reference_path),
        "full_test_set": True,
        "data_complete": True,
        "mock_mode": False,
    }
    for key, path in {
        "artifact_inventory_sha256": PROJECT_ROOT / "evaluation" / "artifact-inventory.json",
        "package_manifest_sha256": PROJECT_ROOT / "PACKAGE_MANIFEST.json",
    }.items():
        if path.is_file():
            expected[key] = sha256_file(path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            reasons.append(f"claim metadata {key!r} must equal {value!r}")
    if missing or unexpected or failed:
        reasons.append(f"coverage mismatch: missing={len(missing)}, unexpected={len(unexpected)}, failed={len(failed)}")
    return {"eligible": not reasons, "reasons": reasons, "validated_fields": expected}


if __name__ == "__main__":
    raise SystemExit(main())
