"""Build reviewable metadata that locks a formal evaluation claim to release identities."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

from evaluation import TASKS
from evaluation.evaluator import TASK_DATASETS
from evaluation.io import PROJECT_ROOT, load_jsonl, sha256_file, write_json


BENCHMARK_DATASETS = {
    "mme-real-rs": "MME-Real-RS",
    "xlrs-bench-lite": "XLRS-Bench-lite",
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Hash the manifest, protocol, weights and release package before a formal run"
    )
    parser.add_argument("kind", choices=tuple(TASKS) + tuple(BENCHMARK_DATASETS))
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--split", required=True, help="Exact dataset split name/version")
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--full-test-set",
        action="store_true",
        help="Assert only after verifying that the manifest is the complete official test split",
    )
    parser.add_argument(
        "--data-complete",
        action="store_true",
        help="Assert only after verifying all required files are present and readable",
    )
    parser.add_argument(
        "--expected-subtasks",
        help="XLRS-Bench-lite only: comma-separated official 13 VQA subtask names",
    )
    args = parser.parse_args()

    manifest = Path(args.manifest).expanduser().resolve()
    rows = load_jsonl(manifest)
    dataset = TASK_DATASETS.get(args.kind, BENCHMARK_DATASETS.get(args.kind))
    payload = {
        "schema_version": "starvision-evaluation-claim/v1",
        "kind": args.kind,
        "dataset": dataset,
        "split": args.split,
        "sample_count": len(rows),
        "manifest_sha256": sha256_file(manifest),
        "full_test_set": bool(args.full_test_set),
        "data_complete": bool(args.data_complete),
        "mock_mode": False,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if args.kind in TASKS:
        protocol = PROJECT_ROOT / "evaluation" / "protocols" / f"{args.kind}.yaml"
        payload.update({
            "protocol": f"evaluation/protocols/{args.kind}.yaml",
            "protocol_sha256": sha256_file(protocol),
        })
    for key, path in {
        "artifact_inventory_sha256": PROJECT_ROOT / "evaluation" / "artifact-inventory.json",
        "package_manifest_sha256": PROJECT_ROOT / "PACKAGE_MANIFEST.json",
    }.items():
        if not path.is_file():
            raise FileNotFoundError(f"release identity file is missing: {path}")
        payload[key] = sha256_file(path)
    if args.kind == "xlrs-bench-lite":
        names = [value.strip() for value in (args.expected_subtasks or "").split(",") if value.strip()]
        if len(names) != 13 or len(set(names)) != 13:
            raise ValueError("XLRS-Bench-lite claim metadata requires exactly 13 unique --expected-subtasks")
        payload["expected_subtasks"] = names
    write_json(args.output, payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
