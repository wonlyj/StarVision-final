"""Aggregate independent result JSON files without conflating protocols."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics

from evaluation.io import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("results", nargs="+")
    parser.add_argument("--metric", default="overall_accuracy")
    parser.add_argument("--expected-runs", type=int, default=10)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    documents = [json.loads(Path(path).read_text(encoding="utf-8")) for path in args.results]
    tasks = {doc.get("task") for doc in documents}
    datasets = {doc.get("dataset") for doc in documents}
    if len(tasks) != 1 or len(datasets) != 1:
        raise ValueError("all runs must use one task and one dataset")
    values = [float(doc["metrics"][args.metric]) for doc in documents]
    payload = {
        "task": next(iter(tasks)),
        "dataset": next(iter(datasets)),
        "metric": args.metric,
        "run_count": len(values),
        "expected_runs": args.expected_runs,
        "protocol_complete": len(values) == args.expected_runs,
        "mean": statistics.fmean(values),
        "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
        "values": values,
        "source_results": [str(Path(path).resolve()) for path in args.results],
    }
    write_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

