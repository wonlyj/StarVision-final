"""Expand the explicit staged search policy into a deterministic candidate plan."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--module", required=True)
    parser.add_argument(
        "--config",
        default=str(Path(__file__).resolve().parents[1] / "configs" / "training-search-spaces.yaml"),
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    source = Path(args.config).expanduser().resolve()
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    try:
        spec: dict[str, Any] = document["modules"][args.module]
    except KeyError as exc:
        raise ValueError(f"unknown module in search policy: {args.module}") from exc
    fixed = dict(spec.get("fixed", {}))
    candidates = []
    for stage_index, stage in enumerate(spec["stages"], 1):
        for candidate_index, override in enumerate(stage["candidates"], 1):
            candidate = dict(fixed)
            candidate.update(override)
            candidates.append({
                "candidate_id": f"{args.module}-s{stage_index:02d}-c{candidate_index:02d}",
                "stage": stage["name"],
                "parameters": candidate,
            })
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    payload = {
        "schema_version": "starvision-hyperparameter-plan/v1",
        "module": args.module,
        "source": "configs/training-search-spaces.yaml",
        "source_sha256": digest,
        "search_method": document["policy"]["search_method"],
        "selection_metric": spec["selection_metric"],
        "candidate_count": len(candidates),
        "candidates": candidates,
        "execution_ready": bool(spec.get("execution_ready", True)),
        "prerequisite": spec.get("prerequisite"),
        "warning": spec.get("status_warning"),
    }
    destination = Path(args.output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
