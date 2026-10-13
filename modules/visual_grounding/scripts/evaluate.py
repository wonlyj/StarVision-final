"""Evaluate a trained Grounding Head on VRSBench validation references."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import logging
import sys

from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import load_config, load_module_config
from modules.visual_grounding.src.data import (
    GroundingFeatureDataset,
    cache_visual_features,
    convert_vrsbench_split,
    grounding_collate_fn,
    load_manifest,
    summarize_manifest,
)
from modules.visual_grounding.src.model import (
    grounding_model_config,
    load_grounding_checkpoint,
)
from modules.visual_grounding.src.training import evaluate_grounding_head
from shared.mllm_runtime import clear_shared_mllm_runtimes
from shared.vision_encoder import SharedVisionEncoder


DEFAULT_MODULE_CONFIG = (
    PROJECT_ROOT / "modules" / "visual_grounding" / "configs" / "eval.yaml"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate StarVision visual grounding"
    )
    parser.add_argument(
        "--global-config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
    )
    parser.add_argument("--config", default=str(DEFAULT_MODULE_CONFIG))
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--split", default="val", choices=["val"])
    parser.add_argument("--checkpoint")
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--max-samples", type=int)
    parser.add_argument("--skip-cache-build", action="store_true")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--output-json")
    parser.add_argument("--failure-limit", type=int, default=200)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.dataset.lower() != "vrsbench":
            raise ValueError(
                "visual_grounding baseline evaluation supports VRSBench only"
            )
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
        training_output = module_config.get("training", {}).get(
            "output_dir",
            "modules/visual_grounding/outputs/vrsbench_baseline",
        )
        output_dir = _resolve_path(args.output_dir or training_output)
        checkpoint = _resolve_path(
            args.checkpoint
            or module_config.get(
                "checkpoint",
                output_dir / "grounding_head.pth",
            )
        )
        plan = {
            "module": "visual_grounding",
            "action": "evaluate",
            "dataset": "VRSBench",
            "split": "val",
            "checkpoint": str(checkpoint),
            "data_root": str(data_root),
            "output_dir": str(output_dir),
            "batch_size": args.batch_size
            or module_config.get("batch_size", 16),
            "num_workers": (
                args.num_workers
                if args.num_workers is not None
                else module_config.get("num_workers", 4)
            ),
            "max_samples": args.max_samples,
            "failure_limit": args.failure_limit,
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Grounding checkpoint not found: {checkpoint}"
            )

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        manifest = output_dir / "manifests" / "val.jsonl"
        cache_dir = output_dir / "feature_cache"
        if not manifest.is_file():
            convert_vrsbench_split(data_root, "val", manifest)
        records = load_manifest(
            manifest,
            max_samples=args.max_samples,
        )
        if not args.skip_cache_build:
            encoder = SharedVisionEncoder(
                module_config["vision_encoder"]
            )
            cache_visual_features(
                records,
                dataset_root=data_root,
                cache_root=cache_dir,
                encoder=encoder,
                overwrite=args.overwrite_cache,
            )
            del encoder
            clear_shared_mllm_runtimes()

        default_model_config = grounding_model_config(module_config)
        model, checkpoint_metadata = load_grounding_checkpoint(
            str(checkpoint),
            default_config=default_model_config,
        )
        dataset = GroundingFeatureDataset(
            manifest,
            cache_root=cache_dir,
            text_vocabulary_size=model.text_vocabulary_size,
            max_text_tokens=model.max_text_tokens,
            max_samples=args.max_samples,
            text_vocabulary=(
                checkpoint_metadata.get("text_vocabulary")
                if isinstance(
                    checkpoint_metadata.get("text_vocabulary"), dict
                )
                else None
            ),
        )
        data_loader = DataLoader(
            dataset,
            batch_size=int(plan["batch_size"]),
            shuffle=False,
            num_workers=int(plan["num_workers"]),
            collate_fn=grounding_collate_fn,
        )
        metrics = evaluate_grounding_head(
            model,
            data_loader,
            device=str(module_config.get("device", "cuda:0")),
            precision=str(module_config.get("precision", "fp32")),
            failure_limit=args.failure_limit,
        )
        expected_samples = len(dataset)
        evaluated_samples = int(metrics.get("samples", -1))
        if evaluated_samples != expected_samples:
            raise RuntimeError(
                "evaluation coverage mismatch: "
                f"expected {expected_samples}, evaluated {evaluated_samples}"
            )
        manifest_audit = summarize_manifest(records)
        payload = {
            **plan,
            "data_audit": {
                **manifest_audit,
                "evaluated_samples": evaluated_samples,
                "evaluation_coverage": (
                    evaluated_samples / manifest_audit["manifest_rows"]
                ),
            },
            "metrics": metrics,
        }
        rendered = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.output_json:
            output_json = _resolve_path(args.output_json)
            output_json.parent.mkdir(parents=True, exist_ok=True)
            output_json.write_text(rendered + "\n", encoding="utf-8")
        print(rendered)
        return 0
    except Exception as error:
        logging.exception("Visual grounding evaluation failed")
        print(
            f"[visual_grounding evaluate] "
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
