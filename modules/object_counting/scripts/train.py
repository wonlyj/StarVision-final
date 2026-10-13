"""Training entry point for the object-counting detector."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import hashlib
import json
import logging
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.object_counting.src.training import train_detector


MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = MODULE_ROOT / "configs" / "default.yaml"


def build_parser() -> argparse.ArgumentParser:
    """Build the module training parser."""
    parser = argparse.ArgumentParser(
        description="Train the StarVision object-counting detector"
    )
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--mode", choices=["supervised", "distillation"])
    parser.add_argument("--data-root")
    parser.add_argument("--output-dir")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--model-architecture")
    parser.add_argument("--model-width", type=int)
    parser.add_argument("--dev-fraction", type=float)
    parser.add_argument("--warmup-epochs", type=int)
    parser.add_argument("--early-stopping-patience", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split-seed", type=int)
    parser.add_argument("--augmentation-seed", type=int)
    parser.add_argument("--resume")
    parser.add_argument("--run-identity-file")
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-val-samples", type=int)
    parser.add_argument("--train-manifest")
    parser.add_argument("--val-manifest")
    parser.add_argument("--rebuild-manifests", action="store_true")
    parser.add_argument("--teacher-pseudo-manifest")
    parser.add_argument("--teacher-audit-json")
    parser.add_argument("--distill-weight", type=float)
    parser.add_argument("--count-loss-weight", type=float)
    parser.add_argument("--hard-label-weight", type=float)
    parser.add_argument("--box-loss-weight", type=float)
    parser.add_argument("--objectness-loss-weight", type=float)
    parser.add_argument("--class-loss-weight", type=float)
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
    )
    parser.add_argument("--device")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def _load_yaml(path_value: str) -> Dict[str, Any]:
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"Training config not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("Training config root must be an object")
    if path.resolve() == DEFAULT_CONFIG.resolve():
        return data
    base = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8")) or {}
    return _deep_update(base, data)


def _deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """Recursively overlay a round-specific config on module defaults."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_update(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_loss_overrides(config: Dict[str, Any], args: argparse.Namespace) -> None:
    training = config.setdefault("training", {})
    loss = training.setdefault("loss", {})
    if args.distill_weight is not None:
        loss["distill_weight"] = float(args.distill_weight)
    if args.count_loss_weight is not None:
        loss["count_loss_weight"] = float(args.count_loss_weight)
    if args.hard_label_weight is not None:
        loss["hard_label_weight"] = float(args.hard_label_weight)
    for argument, key in (
        (args.box_loss_weight, "box_weight"),
        (args.objectness_loss_weight, "objectness_weight"),
        (args.class_loss_weight, "class_weight"),
    ):
        if argument is not None:
            loss[key] = float(argument)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run dry-run validation or launch real detector training."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        config = _load_yaml(args.config)
        _apply_loss_overrides(config, args)
        training_config = config.get("training", {})
        if args.weight_decay is not None:
            training_config["weight_decay"] = float(args.weight_decay)
        if args.dev_fraction is not None:
            training_config["dev_fraction"] = float(args.dev_fraction)
        if args.warmup_epochs is not None:
            training_config["warmup_epochs"] = int(args.warmup_epochs)
        if args.early_stopping_patience is not None:
            training_config["early_stopping_patience"] = int(
                args.early_stopping_patience
            )
        if args.model_architecture is not None:
            config["model_architecture"] = str(args.model_architecture)
        if args.model_width is not None:
            config["model_width"] = int(args.model_width)
        for argument, key in (
            (args.seed, "seed"),
            (args.split_seed, "split_seed"),
            (args.augmentation_seed, "augmentation_seed"),
        ):
            if argument is not None:
                training_config[key] = int(argument)
        data_config = config.get("data", {})
        teacher_config = config.get("teacher", {})
        if bool(args.train_manifest) != bool(args.val_manifest):
            raise ValueError(
                "--train-manifest and --val-manifest must be provided together"
            )
        if args.train_manifest and args.rebuild_manifests:
            raise ValueError(
                "explicit train/val manifests cannot be combined with "
                "--rebuild-manifests"
            )
        mode = args.mode or (
            "distillation" if bool(teacher_config.get("enabled", False))
            else "supervised"
        )
        teacher_manifest = (
            args.teacher_pseudo_manifest or teacher_config.get("pseudo_manifest")
        )
        teacher_audit_json = args.teacher_audit_json or teacher_config.get("audit_json")
        if mode == "distillation" and not teacher_manifest:
            raise ValueError(
                "distillation mode requires --teacher-pseudo-manifest or "
                "teacher.pseudo_manifest"
            )
        if mode == "distillation" and bool(
            teacher_config.get("require_passed_audit", False)
        ):
            if not teacher_audit_json:
                raise ValueError(
                    "formal distillation requires --teacher-audit-json or "
                    "teacher.audit_json"
                )
            audit_payload = json.loads(
                Path(teacher_audit_json).expanduser().read_text(encoding="utf-8")
            )
            required_sections = (
                "provenance",
                "resources",
                "metrics",
                "student_metrics",
                "gate",
            )
            if any(not isinstance(audit_payload.get(key), dict) for key in required_sections):
                raise ValueError("teacher audit is missing required evidence sections")
            gate = audit_payload["gate"]
            if not all(
                bool(gate.get(key, False))
                for key in (
                    "passed",
                    "teacher_better_than_student",
                    "resource_evidence_complete",
                )
            ):
                raise ValueError("teacher audit gate did not pass")
            teacher_path = Path(str(teacher_manifest)).expanduser()
            if not teacher_path.is_absolute():
                teacher_path = (PROJECT_ROOT / teacher_path).resolve()
            if audit_payload.get("teacher_manifest_sha256") != _sha256(teacher_path):
                raise ValueError(
                    "teacher audit does not match the selected teacher manifest"
                )
            teacher_config["audit_provenance"] = audit_payload["provenance"]
        if mode == "supervised":
            teacher_manifest = None
        teacher_config["enabled"] = mode == "distillation"
        teacher_config["pseudo_manifest"] = teacher_manifest
        teacher_config["audit_json"] = teacher_audit_json
        config["teacher"] = teacher_config
        plan = {
            "module": "object_counting",
            "action": "train",
            "mode": mode,
            "config": str(Path(args.config).resolve()),
            "precision": args.precision or config.get("precision", "fp16"),
            "device": args.device or config.get("device", "cuda:0"),
            "data_root": args.data_root
            or data_config.get("vrsbench_path", "datasets/VRSBench"),
            "output_dir": args.output_dir
            or training_config.get(
                "output_dir",
                "modules/object_counting/outputs",
            ),
            "epochs": args.epochs or training_config.get("epochs", 300),
            "batch_size": args.batch_size
            or training_config.get("batch_size", 32),
            "num_workers": (
                args.num_workers
                if args.num_workers is not None
                else training_config.get("num_workers", 4)
            ),
            "learning_rate": args.learning_rate
            or training_config.get("learning_rate", 1e-3),
            "seed": training_config.get("seed", 42),
            "split_seed": training_config.get("split_seed", 42),
            "augmentation_seed": training_config.get("augmentation_seed", 42),
            "dev_fraction": training_config.get("dev_fraction", 0.0),
            "resume": args.resume,
            "run_identity_file": args.run_identity_file,
            "max_train_samples": args.max_train_samples,
            "max_val_samples": args.max_val_samples,
            "train_manifest": args.train_manifest,
            "val_manifest": args.val_manifest,
            "teacher_pseudo_manifest": teacher_manifest,
            "teacher_audit_json": teacher_audit_json,
            "rebuild_manifests": bool(args.rebuild_manifests),
            "dry_run": bool(args.dry_run),
        }
        if args.dry_run:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            return 0

        run_identity = {}
        if args.run_identity_file:
            identity_path = Path(args.run_identity_file).expanduser().resolve()
            run_identity = json.loads(identity_path.read_text(encoding="utf-8"))
            if not isinstance(run_identity, dict) or not run_identity:
                raise ValueError("run identity file must contain a non-empty object")

        result = train_detector(
            config=config,
            data_root=plan["data_root"],
            output_dir=plan["output_dir"],
            epochs=int(plan["epochs"]),
            batch_size=int(plan["batch_size"]),
            num_workers=int(plan["num_workers"]),
            learning_rate=float(plan["learning_rate"]),
            precision=str(plan["precision"]),
            device=str(plan["device"]),
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            train_manifest=args.train_manifest,
            val_manifest=args.val_manifest,
            teacher_pseudo_manifest=teacher_manifest,
            resume=args.resume,
            rebuild_manifests=bool(args.rebuild_manifests),
            run_identity=run_identity,
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (
        OSError,
        ValueError,
        RuntimeError,
        yaml.YAMLError,
        ImportError,
    ) as error:
        print(f"[object_counting train] {error}", file=sys.stderr)
        return 2


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
