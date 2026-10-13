"""Train the visual-grounding head on human-annotated VRSBench data."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import logging
import sys

import torch
from torch.utils.data import DataLoader


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import load_config, load_module_config
from modules.visual_grounding.src.data import (
    build_text_vocabulary,
    GroundingFeatureDataset,
    cache_visual_features,
    convert_vrsbench_split,
    grounding_collate_fn,
    load_manifest,
    summarize_manifest,
    split_records_by_image,
    write_manifest,
)
from modules.visual_grounding.src.augmentation import (
    create_offline_augmentations,
)
from modules.visual_grounding.src.model import (
    GroundingHead,
    grounding_model_config,
)
from modules.visual_grounding.src.training import train_grounding_head
from shared.mllm_runtime import clear_shared_mllm_runtimes
from shared.vision_encoder import SharedVisionEncoder


DEFAULT_MODULE_CONFIG = (
    PROJECT_ROOT / "modules" / "visual_grounding" / "configs" / "default.yaml"
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train StarVision visual grounding on VRSBench"
    )
    parser.add_argument(
        "--global-config",
        default=str(PROJECT_ROOT / "configs" / "default.yaml"),
    )
    parser.add_argument("--config", default=str(DEFAULT_MODULE_CONFIG))
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
    )
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--training-output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--augmentation-seed", type=int)
    parser.add_argument("--warmup-ratio", type=float)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--checkpoint-top-k", type=int)
    parser.add_argument("--dev-ratio", type=float)
    parser.add_argument(
        "--augmentation-mode",
        choices=["none", "offline"],
    )
    parser.add_argument("--resume")
    parser.add_argument("--run-identity-file")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--rebuild-manifests", action="store_true")
    parser.add_argument("--overwrite-cache", action="store_true")
    parser.add_argument("--skip-cache-build", action="store_true")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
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
        training = module_config.get("training", {})
        data_config = module_config.get("data", {})
        data_root = _resolve_path(
            args.data_root
            or data_config.get(
                "dataset_path",
                global_config["datasets"]["vrsbench_path"],
            )
        )
        output_dir = _resolve_path(
            args.output_dir
            or training.get(
                "output_dir",
                "modules/visual_grounding/outputs/vrsbench_baseline",
            )
        )
        training_output_dir = _resolve_path(
            args.training_output_dir or output_dir
        )
        plan = {
            "module": "visual_grounding",
            "action": "train",
            "dataset": "VRSBench human annotations",
            "data_root": str(data_root),
            "output_dir": str(output_dir),
            "training_output_dir": str(training_output_dir),
            "precision": args.precision
            or module_config.get("precision", "fp32"),
            "epochs": args.epochs or training.get("epochs", 50),
            "batch_size": args.batch_size
            or training.get("batch_size", 16),
            "num_workers": (
                args.num_workers
                if args.num_workers is not None
                else training.get("num_workers", 4)
            ),
            "learning_rate": args.learning_rate
            or training.get("learning_rate", 1e-4),
            "seed": (
                args.seed if args.seed is not None
                else training.get("seed", 42)
            ),
            "split_seed": (
                args.split_seed if args.split_seed is not None
                else data_config.get("split_seed", 42)
            ),
            "augmentation_seed": (
                args.augmentation_seed
                if args.augmentation_seed is not None
                else data_config.get("augmentation_seed", 42)
            ),
            "warmup_ratio": (
                args.warmup_ratio if args.warmup_ratio is not None
                else training.get("warmup_ratio", 0.05)
            ),
            "early_stopping_patience": (
                args.early_stopping_patience
                if args.early_stopping_patience is not None
                else training.get("early_stopping_patience", 15)
            ),
            "checkpoint_top_k": (
                args.checkpoint_top_k
                if args.checkpoint_top_k is not None
                else training.get("checkpoint_top_k", 3)
            ),
            "augmentation_mode": (
                args.augmentation_mode
                or module_config.get("augmentation", {}).get(
                    "mode", "none"
                )
            ),
            "dev_ratio": (
                args.dev_ratio if args.dev_ratio is not None
                else data_config.get("dev_ratio", 0.1)
            ),
            "prepare_only": args.prepare_only,
            "skip_cache_build": args.skip_cache_build,
            "max_train_samples": args.max_train_samples,
            "max_val_samples": args.max_val_samples,
            "run_identity_file": args.run_identity_file,
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        training_output_dir.mkdir(parents=True, exist_ok=True)
        run_identity = {}
        if args.run_identity_file:
            identity_path = _resolve_path(args.run_identity_file)
            run_identity = json.loads(identity_path.read_text(encoding="utf-8"))
            if not isinstance(run_identity, dict) or not run_identity:
                raise ValueError("run identity file must contain a non-empty object")
        manifest_dir = output_dir / "manifests"
        cache_dir = output_dir / "feature_cache"
        manifests = {
            split: manifest_dir / f"{split}.jsonl"
            for split in ("train", "val")
        }
        for split, manifest_path in manifests.items():
            if args.rebuild_manifests or not manifest_path.is_file():
                stats = convert_vrsbench_split(
                    data_root,
                    split,
                    manifest_path,
                )
                logging.info("Converted %s manifest: %s", split, stats)

        records = {
            "train": load_manifest(
                manifests["train"],
                max_samples=None,
            ),
            "val": load_manifest(
                manifests["val"],
                max_samples=args.max_val_samples,
            ),
        }
        fit_records, dev_records = split_records_by_image(
            records["train"],
            dev_ratio=float(plan["dev_ratio"]),
            seed=int(plan["split_seed"]),
        )
        if args.max_train_samples is not None:
            fit_records = fit_records[:args.max_train_samples]
        if args.max_val_samples is not None:
            dev_records = dev_records[:args.max_val_samples]
        fit_manifest = manifest_dir / "train_fit.jsonl"
        dev_manifest = manifest_dir / "dev.jsonl"
        write_manifest(fit_records, fit_manifest)
        write_manifest(dev_records, dev_manifest)
        records["train"] = fit_records
        text_vocabulary = build_text_vocabulary(
            fit_records,
            max_size=int(module_config.get("text_vocabulary_size", 4096)),
            min_frequency=int(
                module_config.get("text_vocabulary_min_frequency", 1)
            ),
        )
        (output_dir / "text_vocabulary.json").write_text(
            json.dumps(text_vocabulary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        train_manifest = fit_manifest
        augmentation = module_config.get("augmentation", {})
        if plan["augmentation_mode"] == "offline":
            transforms = augmentation.get(
                "transforms",
                ["photometric", "scale_125"],
            )
            augmented_records = create_offline_augmentations(
                fit_records,
                dataset_root=data_root,
                output_root=output_dir / "augmented_images",
                transforms=transforms,
                seed=int(plan["augmentation_seed"]),
                sample_ratio=float(augmentation.get("sample_ratio", 0.5)),
            )
            combined_records = [*fit_records, *augmented_records]
            train_manifest = manifest_dir / "train_augmented.jsonl"
            write_manifest(combined_records, train_manifest)
            records["train"] = combined_records
            logging.info(
                "Prepared offline augmentation: base=%d augmented=%d total=%d",
                len(fit_records),
                len(augmented_records),
                len(combined_records),
            )
        data_audit = {
            "train": summarize_manifest(records["train"]),
            "dev": summarize_manifest(dev_records),
            "official_val": summarize_manifest(records["val"]),
            "split_seed": int(plan["split_seed"]),
            "augmentation_seed": int(plan["augmentation_seed"]),
        }
        (output_dir / "data_audit.json").write_text(
            json.dumps(data_audit, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if not args.skip_cache_build:
            encoder = SharedVisionEncoder(
                module_config["vision_encoder"]
            )
            cache_records = {
                "train": records["train"],
                "dev": dev_records,
            }
            for split, split_records in cache_records.items():
                stats = cache_visual_features(
                    split_records,
                    dataset_root=data_root,
                    cache_root=cache_dir,
                    encoder=encoder,
                    overwrite=args.overwrite_cache,
                )
                logging.info("Prepared %s feature cache: %s", split, stats)
            del encoder
            clear_shared_mllm_runtimes()
        if args.prepare_only:
            print(json.dumps({
                **plan,
                "train_samples": len(records["train"]),
                "dev_samples": len(dev_records),
                "official_val_samples": len(records["val"]),
                "cache_dir": str(cache_dir),
            }, ensure_ascii=False, indent=2))
            return 0

        model_config = _model_config(module_config)
        train_dataset = GroundingFeatureDataset(
            train_manifest,
            cache_root=cache_dir,
            text_vocabulary_size=model_config["text_vocabulary_size"],
            max_text_tokens=model_config["max_text_tokens"],
            max_samples=None,
            text_vocabulary=text_vocabulary,
        )
        val_dataset = GroundingFeatureDataset(
            dev_manifest,
            cache_root=cache_dir,
            text_vocabulary_size=model_config["text_vocabulary_size"],
            max_text_tokens=model_config["max_text_tokens"],
            max_samples=None,
            text_vocabulary=text_vocabulary,
        )
        loader_kwargs = {
            "batch_size": int(plan["batch_size"]),
            "num_workers": int(plan["num_workers"]),
            "collate_fn": grounding_collate_fn,
            "pin_memory": str(module_config.get("device", "")).startswith(
                "cuda"
            ),
        }
        train_loader = DataLoader(
            train_dataset,
            shuffle=True,
            drop_last=False,
            **loader_kwargs,
        )
        val_loader = DataLoader(
            val_dataset,
            shuffle=False,
            drop_last=False,
            **loader_kwargs,
        )
        torch.manual_seed(int(plan["seed"]))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(plan["seed"]))
        model = GroundingHead(**model_config)
        model.text_vocabulary = text_vocabulary
        result = train_grounding_head(
            model,
            train_loader,
            val_loader,
            device=str(module_config.get("device", "cuda:0")),
            precision=str(plan["precision"]),
            epochs=int(plan["epochs"]),
            learning_rate=float(plan["learning_rate"]),
            weight_decay=float(training.get("weight_decay", 0.01)),
            output_dir=training_output_dir,
            loss_config=training.get("loss", {}),
            resume_path=args.resume,
            seed=int(plan["seed"]),
            gradient_clip_norm=float(
                training.get("gradient_clip_norm", 1.0)
            ),
            warmup_ratio=float(plan["warmup_ratio"]),
            early_stopping_patience=int(
                plan["early_stopping_patience"]
            ),
            checkpoint_top_k=int(plan["checkpoint_top_k"]),
            run_identity=run_identity,
        )
        print(json.dumps({
            **plan,
            **result,
            "train_samples": len(train_dataset),
            "dev_samples": len(val_dataset),
            "official_val_samples": len(records["val"]),
        }, ensure_ascii=False, indent=2))
        return 0
    except Exception as error:
        logging.exception("Visual grounding training failed")
        print(
            f"[visual_grounding train] "
            f"{type(error).__name__}: {error}",
            file=sys.stderr,
        )
        return 2


def _model_config(config: dict) -> dict:
    return grounding_model_config(config)


def _resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


if __name__ == "__main__":
    raise SystemExit(main())
