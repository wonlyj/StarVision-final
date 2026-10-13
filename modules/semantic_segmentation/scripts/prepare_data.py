"""Build the non-destructive Potsdam repaired overlay and manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.semantic_segmentation.src.data import (
    build_potsdam_manifests,
    build_pre_repaired_potsdam_manifests,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the non-destructive Potsdam preparation parser."""
    parser = argparse.ArgumentParser(description="Prepare LOGCAN-processed Potsdam data")
    parser.add_argument("--processed-root", required=True)
    parser.add_argument("--participant-labels-root")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--repair-tiles", default="4_12,6_7")
    parser.add_argument(
        "--repair-contract",
        help="JSON file binding each repaired tile to its official-label and patch-manifest hashes",
    )
    parser.add_argument(
        "--pre-repaired",
        action="store_true",
        help="Audit a self-contained P0 copy whose 4_12/6_7 masks are already repaired",
    )
    parser.add_argument("--val-tiles")
    parser.add_argument("--val-tile-count", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--patch-size", type=int, default=1024)
    parser.add_argument("--stride", type=int, default=512)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _csv(value: str | None) -> list[str] | None:
    if value is None:
        return None
    return [part.strip() for part in value.split(",") if part.strip()]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Repair selected masks and write source-tile manifests."""
    args = build_parser().parse_args(argv)
    plan = {
        "module": "semantic_segmentation",
        "action": "prepare_data",
        "processed_root": str(Path(args.processed_root).expanduser()),
        "participant_labels_root": (
            str(Path(args.participant_labels_root).expanduser())
            if args.participant_labels_root
            else None
        ),
        "output_root": str(Path(args.output_root).expanduser()),
        "repair_tiles": _csv(args.repair_tiles),
        "repair_contract": args.repair_contract,
        "pre_repaired": bool(args.pre_repaired),
        "val_tiles": _csv(args.val_tiles),
        "val_tile_count": args.val_tile_count,
        "seed": args.seed,
        "patch_size": args.patch_size,
        "stride": args.stride,
        "input_mutated_by_prepare": False,
        "dry_run": args.dry_run,
    }
    if args.dry_run:
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return 0
    try:
        if args.pre_repaired:
            repair_contract = None
            if args.repair_contract:
                payload = json.loads(
                    Path(args.repair_contract).read_text(encoding="utf-8")
                )
                repair_contract = payload.get("semantic_segmentation", {}).get(
                    "repair_contract"
                )
                if not isinstance(repair_contract, dict):
                    raise ValueError("repair contract JSON has no semantic_segmentation.repair_contract")
            outputs = build_pre_repaired_potsdam_manifests(
                args.processed_root,
                args.output_root,
                repaired_tiles=plan["repair_tiles"] or [],
                val_tiles=plan["val_tiles"],
                val_tile_count=args.val_tile_count,
                seed=args.seed,
                patch_size=args.patch_size,
                stride=args.stride,
                repair_contract=repair_contract,
            )
        else:
            if not args.participant_labels_root:
                raise ValueError(
                    "--participant-labels-root is required unless --pre-repaired is used"
                )
            outputs = build_potsdam_manifests(
                args.processed_root,
                args.participant_labels_root,
                args.output_root,
                repair_tiles=plan["repair_tiles"] or [],
                val_tiles=plan["val_tiles"],
                val_tile_count=args.val_tile_count,
                seed=args.seed,
                patch_size=args.patch_size,
                stride=args.stride,
            )
        print(json.dumps({key: str(value) for key, value in outputs.items()}, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as error:
        print(f"[semantic_segmentation prepare_data] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
