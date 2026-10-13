"""Evidence and single-LoRA training command contract."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from modules.flood_change_captioning.src.training import load_selected_head, train_evidence_candidate, train_final_lora


STAGES = ("capacity", "learning_rate", "final_head", "lora")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train one flood captioning stage")
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--selected-seed", type=int)
    parser.add_argument("--manifest", help="frozen R0 manifest.jsonl")
    parser.add_argument("--r0-identity", help="matching R0 dataset-identity.json")
    parser.add_argument("--output", help="candidate output directory")
    parser.add_argument("--feature-cache", help="Qwen visual-token cache for evidence stages")
    parser.add_argument("--selected-head", help="R4 selected_head.json required by LoRA")
    parser.add_argument("--base-model", help="local Qwen2-VL model directory for LoRA")
    parser.add_argument("--data-root", help="RSCC data root for final LoRA")
    parser.add_argument("--derived-xbd-root", help="validated xBD parts root for final LoRA")
    parser.add_argument("--device", default="cpu", help="device for evidence training stages (cpu or cuda)")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, choices=(128, 192, 256), default=128)
    parser.add_argument("--learning-rate", type=float, default=0.0001)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "lora" and args.seed is not None and args.selected_seed != args.seed:
        print("[train] lora stage requires the automatically selected seed")
        return 2
    if args.dry_run:
        print(json.dumps({"stage": args.stage, "writes": False, "single_lora": args.stage == "lora"}))
        return 0
    if not args.manifest or not args.r0_identity or not args.output:
        print("[train] --manifest, --r0-identity, and --output are required for a real training stage")
        return 2
    if args.stage != "lora" and not args.feature_cache:
        print("[train] --feature-cache is required for evidence training stages")
        return 2
    if args.stage == "lora" and (not args.selected_head or not args.base_model or not args.data_root or not args.derived_xbd_root):
        print("[train] --selected-head, --base-model, --data-root, and --derived-xbd-root are required for the unique LoRA stage")
        return 2
    if args.stage == "lora":
        try:
            load_selected_head(Path(args.selected_head), seed=args.selected_seed)
            result = train_final_lora(
                manifest_path=Path(args.manifest), r0_identity_path=Path(args.r0_identity),
                selected_head_path=Path(args.selected_head), data_root=Path(args.data_root),
                derived_xbd_root=Path(args.derived_xbd_root), base_model=Path(args.base_model), output_dir=Path(args.output),
                seed=args.selected_seed, epochs=args.epochs, batch_size=args.batch_size, learning_rate=args.learning_rate,
            )
        except (ImportError, OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
            print(f"[train] {error}")
            return 2
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    try:
        result = train_evidence_candidate(
            manifest_path=Path(args.manifest), r0_identity_path=Path(args.r0_identity),
            feature_cache_path=Path(args.feature_cache), output_dir=Path(args.output),
            hidden_dim=args.hidden_dim, learning_rate=args.learning_rate,
            seed=args.seed if args.seed is not None else 42, epochs=args.epochs,
            device=args.device,
        )
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"[train] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
