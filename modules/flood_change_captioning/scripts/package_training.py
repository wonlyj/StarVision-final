"""Execution-package CLI; never creates a package without completed verified evidence."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Package verified flood training execution files")
    parser.add_argument("--r0-dir")
    parser.add_argument("--r5-dir")
    parser.add_argument("--r6-dir")
    parser.add_argument("--output")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        print(json.dumps({"package": "flood-change-captioning", "writes": False, "requires_runner_smoke": True}))
        return 0
    if not args.r0_dir or not args.r5_dir or not args.r6_dir or not args.output:
        print("[package_training] --r0-dir, --r5-dir, --r6-dir, and --output are required")
        return 2
    try:
        stages = {"R0": Path(args.r0_dir), "R5": Path(args.r5_dir), "R6": Path(args.r6_dir)}
        documents: dict[str, object] = {}
        for stage, directory in stages.items():
            complete = json.loads((directory / "COMPLETE.json").read_text(encoding="utf-8"))
            identity = json.loads((directory / "stage_identity.json").read_text(encoding="utf-8"))
            if complete != {"complete": True}:
                raise ValueError(f"{stage} is not complete")
            documents[stage] = identity
        output = Path(args.output)
        output.mkdir(parents=True, exist_ok=True)
        manifest = output / "immutable-manifest.json"
        manifest.write_text(json.dumps({"module": "flood-change-captioning", "stages": documents}, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
        (output / "SHA256SUMS").write_text(f"{digest}  immutable-manifest.json\n", encoding="utf-8")
        return 0
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"[package_training] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
