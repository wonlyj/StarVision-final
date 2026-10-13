"""Train the NWPU scene classifier and shared EO encoder candidate."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import sys

import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.scene_classification.src.data import build_nwpu_manifests, load_manifest
from modules.scene_classification.src.model import save_scene_checkpoint
from modules.scene_classification.src.training import (
    build_loader,
    build_scene_model,
    run_scene_epoch,
    seed_everything,
)
from shared.eo_encoder import (
    configure_encoder_trainability,
    parameter_count,
    save_encoder_checkpoint,
)
from shared.manifest_utils import file_sha256
from shared.qwen_eo_heads import QwenSceneTokenHead, save_qwen_head_checkpoint
from shared.qwen_eo_training import (
    build_qwen_vision_encoder,
    infer_cached_qwen_feature_dim,
    infer_qwen_feature_dim,
    run_qwen_scene_epoch,
)
from shared.training_checkpoint import (
    canonical_run_identity,
    load_training_checkpoint,
    save_training_checkpoint,
)


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the NWPU training parser."""
    parser = argparse.ArgumentParser(description="Train StarVision scene classification")
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--data-root")
    parser.add_argument("--manifest-dir")
    parser.add_argument("--train-manifest")
    parser.add_argument("--val-manifest")
    parser.add_argument("--label-map")
    parser.add_argument("--output-dir")
    parser.add_argument("--backend", choices=["shared_eo", "qwen_tokens"])
    parser.add_argument("--qwen-model-path")
    parser.add_argument("--qwen-feature-dim", type=int)
    parser.add_argument("--qwen-feature-cache")
    parser.add_argument("--init-encoder-checkpoint")
    parser.add_argument("--pretrained-encoder-path")
    parser.add_argument(
        "--encoder-architecture",
        choices=["segformer_b0", "lightweight_eo_v1"],
    )
    parser.add_argument("--freeze-encoder", action="store_true")
    parser.add_argument(
        "--encoder-train-mode",
        choices=["full", "frozen", "last_stage"],
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--device")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_config(path: str | Path) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("scene training config root must be an object")
    return data


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Train a shared encoder candidate and scene head."""
    args = build_parser().parse_args(argv)
    try:
        config = _load_config(args.config)
        training = config.get("training", {})
        data_root = args.data_root or config.get("data", {}).get("nwpu_path", "datasets/NWPU-RESISC45")
        manifest_dir = args.manifest_dir or training.get("manifest_dir", "datasets/manifests/scene_classification")
        output_dir = Path(args.output_dir or training.get("output_dir", "modules/scene_classification/outputs"))
        plan = {
            "module": "scene_classification",
            "action": "train",
            "data_root": data_root,
            "manifest_dir": manifest_dir,
            "train_manifest": args.train_manifest,
            "val_manifest": args.val_manifest,
            "label_map": args.label_map,
            "output_dir": str(output_dir),
            "epochs": args.epochs or training.get("epochs", 30),
            "batch_size": args.batch_size or training.get("batch_size", 64),
            "num_workers": args.num_workers if args.num_workers is not None else training.get("num_workers", 4),
            "device": args.device or config.get("device", "cuda:0"),
            "precision": args.precision or config.get("precision", "bf16"),
            "seed": args.seed if args.seed is not None else training.get("seed", 42),
            "split_seed": (
                args.split_seed
                if args.split_seed is not None
                else training.get("split_seed", 3407)
            ),
            "backend": args.backend or config.get("backend", "shared_eo"),
            "qwen_model_path": args.qwen_model_path or config.get("qwen_model_path"),
            "qwen_feature_dim": (
                args.qwen_feature_dim
                if args.qwen_feature_dim is not None
                else config.get("qwen_feature_dim", 1024)
            ),
            "init_encoder_checkpoint": args.init_encoder_checkpoint,
            "pretrained_encoder_path": (
                args.pretrained_encoder_path
                or config.get("pretrained_encoder_path")
            ),
            "encoder_architecture": (
                args.encoder_architecture
                or config.get("encoder_architecture", "segformer_b0")
            ),
            "freeze_encoder": bool(args.freeze_encoder),
            "encoder_train_mode": (
                "frozen"
                if args.freeze_encoder
                else (args.encoder_train_mode or config.get("encoder_train_mode", "full"))
            ),
            "qwen_feature_cache": (
                args.qwen_feature_cache or config.get("qwen_feature_cache")
            ),
            "resume_from_checkpoint": args.resume_from_checkpoint,
            "dry_run": args.dry_run,
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0
        seed_everything(int(plan["seed"]))
        supplied_manifests = (
            plan["train_manifest"], plan["val_manifest"], plan["label_map"]
        )
        if any(supplied_manifests) and not all(supplied_manifests):
            raise ValueError(
                "--train-manifest, --val-manifest, and --label-map must be supplied together"
            )
        manifests = (
            {
                "train": Path(str(plan["train_manifest"])),
                "val": Path(str(plan["val_manifest"])),
                "label_map": Path(str(plan["label_map"])),
            }
            if all(supplied_manifests)
            else build_nwpu_manifests(
                data_root, manifest_dir, seed=int(plan["split_seed"])
            )
        )
        train_rows, val_rows = load_manifest(manifests["train"]), load_manifest(manifests["val"])
        label_map = json.loads(Path(manifests["label_map"]).read_text(encoding="utf-8"))
        class_names = label_map["classes"]
        run_identity = canonical_run_identity({
            "task": "scene_classification",
            "backend": plan["backend"],
            "seed": plan["seed"],
            "split_seed": plan["split_seed"],
            "train_manifest_sha256": file_sha256(manifests["train"]),
            "val_manifest_sha256": file_sha256(manifests["val"]),
            "label_map_sha256": file_sha256(manifests["label_map"]),
            "encoder_architecture": plan["encoder_architecture"],
            "encoder_train_mode": plan["encoder_train_mode"],
            "pretrained_encoder_path": plan["pretrained_encoder_path"],
            "init_encoder_checkpoint": plan["init_encoder_checkpoint"],
            "qwen_model_path": plan["qwen_model_path"],
            "qwen_feature_dim": plan["qwen_feature_dim"],
            "qwen_feature_cache_identity": (
                file_sha256(Path(str(plan["qwen_feature_cache"])) / "cache_identity.json")
                if plan["qwen_feature_cache"]
                else None
            ),
            "epochs": plan["epochs"],
            "batch_size": plan["batch_size"],
            "precision": plan["precision"],
        })
        if plan["backend"] == "qwen_tokens":
            if plan["encoder_train_mode"] != "full" or plan["init_encoder_checkpoint"]:
                raise ValueError("Qwen Route A is always frozen and does not accept EO encoder options")
            if not plan["qwen_model_path"] and not plan["qwen_feature_cache"]:
                raise ValueError(
                    "--qwen-model-path or --qwen-feature-cache is required for backend=qwen_tokens"
                )
            device = torch.device(str(plan["device"]))
            if device.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(f"CUDA device requested but unavailable: {device}")
            encoder = None
            if plan["qwen_feature_cache"]:
                feature_dim = infer_cached_qwen_feature_dim(
                    plan["qwen_feature_cache"], train_rows[0]
                )
            else:
                encoder = build_qwen_vision_encoder(
                    str(plan["qwen_model_path"]),
                    device=str(device),
                    precision=str(plan["precision"]),
                    output_dim=int(plan["qwen_feature_dim"]),
                )
                sample_path = Path(data_root).expanduser().resolve() / train_rows[0]["image"]
                feature_dim = infer_qwen_feature_dim(encoder, sample_path)
            head = QwenSceneTokenHead(feature_dim, len(class_names)).to(device)
            optimizer = torch.optim.AdamW(
                head.parameters(),
                lr=float(training.get("learning_rate", 3e-4)),
                weight_decay=float(training.get("weight_decay", 0.01)),
            )
            output_dir.mkdir(parents=True, exist_ok=True)
            head_path = output_dir / "qwen_scene_head.pth"
            best_accuracy = -1.0
            history = []
            start_epoch = 1
            latest_path = output_dir / "last_checkpoint.pth"
            if plan["resume_from_checkpoint"]:
                restored = load_training_checkpoint(
                    plan["resume_from_checkpoint"], model=head, optimizer=optimizer,
                    scaler=None, expected_run_identity=run_identity,
                )
                start_epoch = int(restored["epoch"]) + 1
                best_accuracy = float(restored["best_metric"])
                history = list(restored["history"])
            for epoch in range(start_epoch, int(plan["epochs"]) + 1):
                train_metrics = run_qwen_scene_epoch(
                    head, encoder, train_rows, data_root,
                    device=device, optimizer=optimizer, seed=int(plan["seed"]) + epoch,
                    feature_cache_root=plan["qwen_feature_cache"],
                )
                val_metrics = run_qwen_scene_epoch(
                    head, encoder, val_rows, data_root, device=device,
                    feature_cache_root=plan["qwen_feature_cache"],
                )
                history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
                if val_metrics["accuracy"] > best_accuracy:
                    best_accuracy = val_metrics["accuracy"]
                    save_qwen_head_checkpoint(
                        head_path, head, class_names=class_names,
                        label_map_id="nwpu-resisc45-v1",
                    )
                save_training_checkpoint(
                    latest_path, epoch=epoch, model=head, optimizer=optimizer,
                    scaler=None, best_metric=best_accuracy, history=history,
                    run_identity=run_identity,
                )
            result = {
                "backend": "qwen_tokens",
                "best_val_accuracy": best_accuracy,
                "head_checkpoint": str(head_path),
                "head_parameters": parameter_count(head),
                "base_parameters_added": 0,
                "run_identity": run_identity,
                "latest_checkpoint": str(latest_path),
                "history": history,
            }
            (output_dir / "training_summary.json").write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8",
            )
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        input_size = tuple(int(value) for value in config.get("input_size", [256, 256]))
        train_loader = build_loader(train_rows, data_root, input_size=input_size, batch_size=int(plan["batch_size"]), num_workers=int(plan["num_workers"]), augment=True, shuffle=True)
        val_loader = build_loader(val_rows, data_root, input_size=input_size, batch_size=int(plan["batch_size"]), num_workers=int(plan["num_workers"]), augment=False, shuffle=False)
        model = build_scene_model(
            num_classes=len(class_names),
            width=int(config.get("encoder_width", 32)),
            init_encoder_checkpoint=plan["init_encoder_checkpoint"],
            architecture=str(plan["encoder_architecture"]),
            pretrained_model_path=plan["pretrained_encoder_path"],
        )
        configure_encoder_trainability(model.encoder, str(plan["encoder_train_mode"]))
        device = torch.device(str(plan["device"]))
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device requested but unavailable: {device}")
        model.to(device)
        optimizer = torch.optim.AdamW((parameter for parameter in model.parameters() if parameter.requires_grad), lr=float(training.get("learning_rate", 3e-4)), weight_decay=float(training.get("weight_decay", 0.01)))
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=device.type == "cuda" and str(plan["precision"]) == "fp16",
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        encoder_path = (
            Path(str(plan["init_encoder_checkpoint"])).expanduser().resolve()
            if plan["encoder_train_mode"] == "frozen" and plan["init_encoder_checkpoint"]
            else output_dir / "eo_encoder.pth"
        )
        if plan["encoder_train_mode"] == "frozen" and not plan["init_encoder_checkpoint"]:
            save_encoder_checkpoint(
                encoder_path, model.encoder,
                preprocessing_id="imagenet-normalized-rgb-v1",
                training_metadata={"source": "local_pretrained", "frozen": True},
            )
        head_path = output_dir / "scene_classifier.pth"
        best_accuracy = -1.0
        history = []
        start_epoch = 1
        latest_path = output_dir / "last_checkpoint.pth"
        if plan["resume_from_checkpoint"]:
            restored = load_training_checkpoint(
                plan["resume_from_checkpoint"], model=model, optimizer=optimizer,
                scaler=scaler, expected_run_identity=run_identity,
            )
            start_epoch = int(restored["epoch"]) + 1
            best_accuracy = float(restored["best_metric"])
            history = list(restored["history"])
        for epoch in range(start_epoch, int(plan["epochs"]) + 1):
            train_metrics = run_scene_epoch(model, train_loader, device=device, optimizer=optimizer, precision=str(plan["precision"]), scaler=scaler)
            val_metrics = run_scene_epoch(model, val_loader, device=device, precision=str(plan["precision"]))
            history.append({"epoch": epoch, "train": train_metrics, "val": val_metrics})
            if val_metrics["accuracy"] > best_accuracy:
                best_accuracy = val_metrics["accuracy"]
                if plan["encoder_train_mode"] != "frozen":
                    save_encoder_checkpoint(encoder_path, model.encoder, preprocessing_id="imagenet-normalized-rgb-v1", training_metadata={"task": "scene_classification", "dataset": "NWPU-RESISC45", "seed": plan["seed"], "epoch": epoch})
                save_scene_checkpoint(head_path, model, class_names, encoder_path, metrics=val_metrics)
            save_training_checkpoint(
                latest_path, epoch=epoch, model=model, optimizer=optimizer,
                scaler=scaler, best_metric=best_accuracy, history=history,
                run_identity=run_identity,
            )
        result = {"backend": "shared_eo", "best_val_accuracy": best_accuracy, "encoder_checkpoint": str(encoder_path), "head_checkpoint": str(head_path), "encoder_parameters": parameter_count(model.encoder), "head_parameters": parameter_count(model.head), "run_identity": run_identity, "latest_checkpoint": str(latest_path), "history": history}
        (output_dir / "training_summary.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        print(f"[scene_classification train] {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
