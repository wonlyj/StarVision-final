"""Build deterministic NWPU-RESISC45 manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.scene_classification.src.data import build_nwpu_manifests


def build_parser() -> argparse.ArgumentParser:
    """Build the strict NWPU preparation parser."""
    parser = argparse.ArgumentParser(description="Prepare NWPU-RESISC45 manifests")
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--relaxed-contract", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Audit NWPU and emit deterministic manifests or a dry-run plan."""
    args = build_parser().parse_args(argv)
    plan = {
        "module": "scene_classification",
        "action": "prepare_data",
        "data_root": str(Path(args.data_root).expanduser()),
        "output_dir": str(Path(args.output_dir).expanduser()),
        "train_ratio": args.train_ratio,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "strict_contract": not args.relaxed_contract,
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    try:
        outputs = build_nwpu_manifests(
            args.data_root,
            args.output_dir,
            train_ratio=args.train_ratio,
            val_ratio=args.val_ratio,
            seed=args.seed,
            strict_contract=not args.relaxed_contract,
        )
        print(json.dumps({key: str(value) for key, value in outputs.items()}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as error:
        print(f"[scene_classification prepare_data] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
