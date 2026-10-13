"""Unified CLI behind the eight task-specific evaluation entry points."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from evaluation import TASKS
from evaluation.evaluator import evaluate_task
from evaluation.inference import generate_predictions
from evaluation.io import load_jsonl, write_json


def parser(default_task: str | None = None) -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description="Generate predictions and compute locked StarVision metrics")
    if default_task is None:
        value.add_argument("task", choices=TASKS)
    value.add_argument("--manifest", required=True, help="JSONL containing id, inputs, and task references")
    value.add_argument("--predictions", required=True, help="Prediction JSONL; created when --generate is used")
    value.add_argument("--output", required=True, help="Result JSON")
    value.add_argument("--generate", action="store_true", help="Run the production module before scoring")
    value.add_argument("--device", default="cuda:0")
    value.add_argument("--precision", default="fp16", choices=("fp32", "fp16", "bf16", "int8", "int4"))
    value.add_argument("--warmup", type=int, default=1)
    value.add_argument("--config", help="Optional module config override JSON")
    value.add_argument("--claim-metadata", help="Verified full-protocol metadata JSON; omitted results remain diagnostic")
    value.add_argument("--allow-partial", action="store_true", help="Diagnostic only: allow missing/failed samples")
    return value


def main(argv: Sequence[str] | None = None, *, default_task: str | None = None) -> int:
    args = parser(default_task).parse_args(argv)
    task = default_task if default_task is not None else args.task
    manifest = load_jsonl(args.manifest)
    generation = None
    if args.generate:
        override = json.loads(Path(args.config).read_text(encoding="utf-8")) if args.config else None
        project_root = Path(__file__).resolve().parents[1]
        generation = generate_predictions(
            task,
            manifest,
            args.predictions,
            project_root=project_root,
            device=args.device,
            precision=args.precision,
            config_override=override,
            warmup=args.warmup,
        )
    predictions = load_jsonl(args.predictions)
    result = evaluate_task(
        task,
        predictions,
        manifest,
        prediction_path=args.predictions,
        manifest_path=args.manifest,
        require_complete=not args.allow_partial,
        claim_metadata=json.loads(Path(args.claim_metadata).read_text(encoding="utf-8")) if args.claim_metadata else None,
        generation=generation,
    )
    result["generation"] = generation
    result["inputs"] = {"manifest": str(Path(args.manifest).resolve()), "predictions": str(Path(args.predictions).resolve())}
    write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
