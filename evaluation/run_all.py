"""Run eight task manifests sequentially on a single GPU from one JSON plan."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

from evaluation import TASKS
from evaluation.io import write_json


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", required=True, help="JSON mapping each task to manifest/predictions/output/claim_metadata")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", default="fp16")
    parser.add_argument("--summary", required=True)
    args = parser.parse_args()
    plan = json.loads(Path(args.plan).read_text(encoding="utf-8"))
    missing = [task for task in TASKS if task not in plan]
    if missing:
        raise ValueError(f"plan is missing tasks: {missing}")
    missing_claims = [task for task in TASKS if not plan[task].get("claim_metadata")]
    if missing_claims:
        raise ValueError(f"formal plan is missing claim_metadata: {missing_claims}")
    runs = []
    for task in TASKS:
        item = plan[task]
        command = [
            sys.executable, "-m", f"evaluation.tasks.{task}",
            "--manifest", item["manifest"],
            "--predictions", item["predictions"],
            "--output", item["output"],
            "--device", item.get("device", args.device),
            "--precision", item.get("precision", args.precision),
            "--warmup", str(item.get("warmup", 1)),
            "--claim-metadata", item["claim_metadata"],
            "--generate",
        ]
        if item.get("config"):
            command.extend(["--config", item["config"]])
        completed = subprocess.run(command, check=False)
        runs.append({"task": task, "returncode": completed.returncode, "output": item["output"], "command": command})
        # Continue so one task failure does not discard the remaining expensive
        # full-dataset runs; the summary and process exit code still fail.
    payload = {"all_succeeded": len(runs) == len(TASKS) and all(run["returncode"] == 0 for run in runs), "runs": runs}
    write_json(args.summary, payload)
    return 0 if payload["all_succeeded"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
