"""Prepare VRSBench grounding manifests and frozen visual feature caches."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import logging
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import load_config, load_module_config
from modules.visual_grounding.src.data import (
    cache_visual_features,
    convert_vrsbench_split,
    load_manifest,
)
from shared.vision_encoder import SharedVisionEncoder


DEFAULT_MODULE_CONFIG = (
    PROJECT_ROOT / "modules" / "visual_grounding" / "configs" / "default.yaml"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare VRSBench visual-grounding training data"
    )
    parser.add_argument(
        "--global-config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
    )
    parser.add_argument("--config", default=str(DEFAULT_MODULE_CONFIG))
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--split",
        choices=["train", "val", "all"],
        default="all",
    )
    parser.add_argument("--max-images", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--manifest-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        global_config = load_config(args.global_config)
        module_config = load_module_config(
            "visual_grounding",
            global_config,
            args.config,
        )
        data_root = _resolve_path(
            args.data_root
            or module_config.get("data", {}).get(
                "dataset_path",
                global_config["datasets"]["vrsbench_path"],
            )
        )
        output_dir = _resolve_path(
            args.output_dir
            or module_config.get("training", {}).get(
                "output_dir",
                "modules/visual_grounding/outputs/vrsbench_baseline",
            )
        )
        splits = ["train", "val"] if args.split == "all" else [args.split]
        plan = {
            "action": "prepare_visual_grounding_data",
            "data_root": str(data_root),
            "output_dir": str(output_dir),
            "splits": splits,
            "manifest_only": args.manifest_only,
            "max_images": args.max_images,
            "max_samples": args.max_samples,
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(name)s: %(message)s",
        )
        manifest_dir = output_dir / "manifests"
        cache_dir = output_dir / "feature_cache"
        manifests = {}
        conversion = {}
        for split in splits:
            manifest = manifest_dir / f"{split}.jsonl"
            conversion[split] = convert_vrsbench_split(
                data_root,
                split,
                manifest,
                max_images=args.max_images,
            )
            manifests[split] = manifest

        cache_stats = {}
        if not args.manifest_only:
            encoder = SharedVisionEncoder(
                module_config["vision_encoder"]
            )
            for split, manifest in manifests.items():
                records = load_manifest(
                    manifest,
                    max_samples=args.max_samples,
                )
                cache_stats[split] = cache_visual_features(
                    records,
                    dataset_root=data_root,
                    cache_root=cache_dir,
                    encoder=encoder,
                    overwrite=args.overwrite_cache,
                )
        print(json.dumps({
            **plan,
            "conversion": conversion,
            "cache": cache_stats,
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        print(
            f"[visual_grounding prepare] "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


if __name__ == "__main__":
    raise SystemExit(main())
