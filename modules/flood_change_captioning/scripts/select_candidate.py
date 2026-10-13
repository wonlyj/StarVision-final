"""Read-only deterministic selector for evidence candidates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
from typing import Sequence


def select_final_head(paths: Sequence[Path]) -> dict[str, object]:
    """Select from completed R3 candidates without triggering any training."""
    candidates = [_read_candidate(path) for path in paths]
    if not candidates:
        raise ValueError("at least one final-head candidate is required")
    selected = min(
        candidates,
        key=lambda item: (
            -item["score"], -item["spatial"], item["conflict"], item["parameters"], item["seed"], item["candidate_id"],
        ),
    )
    return {
        "stage": "final-head-selection",
        "candidate_id": selected["candidate_id"],
        "model_seed": selected["seed"],
        "checkpoint_path": str(selected["checkpoint"]),
        "checkpoint_sha256": hashlib.sha256(selected["checkpoint"].read_bytes()).hexdigest(),
    }


def _read_candidate(path: Path) -> dict[str, object]:
    checkpoint = path / "evidence_head.safetensors"
    if not checkpoint.is_file():
        raise ValueError(f"candidate checkpoint missing: {checkpoint}")
    try:
        metrics = json.loads((path / "dev_metrics.json").read_text(encoding="utf-8"))
        summary = json.loads((path / "training_summary.json").read_text(encoding="utf-8"))
        seed_match = re.fullmatch(r"seed-(\d+)", path.name)
        if seed_match is None:
            raise ValueError("candidate directory must be named seed-<integer>")
        return {
            "candidate_id": path.name,
            "seed": int(seed_match.group(1)),
            "score": float(metrics["source_balanced_evidence_macro_f1"]),
            "spatial": float(metrics["spatial_macro_f1"]),
            "conflict": float(metrics["forbidden_conflict_rate"]),
            "parameters": int(summary["trainable_parameters"]),
            "checkpoint": checkpoint,
        }
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid candidate '{path}': {error}") from error


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Select flood evidence candidate")
    parser.add_argument("--candidate", action="append", default=[])
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"stage": "R4", "writes": False, "reads_candidates_only": True}))
        return 0
    if not args.candidate or not args.output:
        print("[select_candidate] --candidate and --output are required")
        return 2
    try:
        selected = select_final_head([Path(item) for item in args.candidate])
        Path(args.output).write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
        return 0
    except (OSError, ValueError) as error:
        print(f"[select_candidate] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
