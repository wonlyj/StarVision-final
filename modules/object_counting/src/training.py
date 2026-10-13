"""Training and evaluation loops for the object-counting detector."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence
import json
import hashlib
import logging
import math
import random

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from modules.object_counting.src.data import (
    DetectionManifestDataset,
    attach_teacher_targets,
    build_class_balanced_sample_weights,
    convert_vrsbench_split,
    default_manifest_path,
    detection_collate_fn,
    load_manifest,
    summarize_manifest,
    split_records_by_image,
    validate_teacher_provenance,
    write_manifest,
)
from modules.object_counting.src.metrics import (
    CountingMetricAccumulator,
    detection_precision_recall,
    detection_recall_by_size,
    targets_by_class,
)
from modules.object_counting.src.model import (
    DEFAULT_CLASS_NAMES,
    MultiScaleObjectDetector,
    TinyObjectDetector,
    build_detector,
    load_detector_checkpoint,
)
from modules.object_counting.src.utils import (
    decode_detector_outputs,
    normalize_object_type,
    parse_input_size,
    resolve_class_index,
)


logger = logging.getLogger(__name__)


MODULE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = Path(__file__).resolve().parents[3]


def seed_everything(seed: int) -> None:
    """Seed Python and PyTorch for repeatable small-sample smoke runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class DetectionLoss(nn.Module):
    """YOLO-style single-scale detection loss with optional soft-label weights."""

    def __init__(
        self,
        *,
        num_classes: int,
        box_weight: float = 5.0,
        objectness_weight: float = 1.0,
        class_weight: float = 1.0,
        no_object_weight: float = 0.2,
        hard_label_weight: float = 1.0,
        distill_weight: float = 0.5,
        count_loss_weight: float = 0.0,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.box_weight = float(box_weight)
        self.objectness_weight = float(objectness_weight)
        self.class_weight = float(class_weight)
        self.no_object_weight = float(no_object_weight)
        self.hard_label_weight = float(hard_label_weight)
        self.distill_weight = float(distill_weight)
        self.count_loss_weight = float(count_loss_weight)

    def forward(
        self,
        raw_output: torch.Tensor | Mapping[str, torch.Tensor],
        targets: Sequence[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """Compute a single-scale loss or area-routed multi-scale losses."""
        if isinstance(raw_output, torch.Tensor):
            result = self._forward_single(raw_output, targets)
            result = self._add_global_count_loss(result, (raw_output,), targets)
            return self._add_teacher_loss(result, raw_output, targets)
        if not isinstance(raw_output, Mapping):
            raise TypeError("raw_output must be a tensor or a scale mapping")

        expected_scales = ("p3", "p4", "p5")
        if tuple(raw_output.keys()) != expected_scales:
            raise ValueError("multi-scale output must contain p3, p4, and p5 in order")

        routed = {
            scale: self._targets_for_scale(targets, scale)
            for scale in expected_scales
        }
        per_scale = [
            self._forward_single(raw_output[scale], routed[scale])
            for scale in expected_scales
        ]
        combined = {
            key: torch.stack([result[key] for result in per_scale]).sum()
            for key in per_scale[0]
        }
        combined = self._add_global_count_loss(
            combined,
            tuple(raw_output[scale] for scale in expected_scales),
            targets,
        )
        return self._add_teacher_loss(combined, raw_output, targets)

    def _add_teacher_loss(
        self,
        result: Dict[str, torch.Tensor],
        raw_output: torch.Tensor | Mapping[str, torch.Tensor],
        targets: Sequence[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """Add aligned teacher-output supervision while preserving hard labels."""
        teacher_targets: list[Dict[str, Any]] = []
        has_teacher = False
        for target in targets:
            teacher_boxes = target.get("teacher_boxes")
            if not isinstance(teacher_boxes, torch.Tensor):
                teacher_boxes = target["boxes"].new_zeros((0, 4))
            teacher_labels = target.get("teacher_labels")
            if not isinstance(teacher_labels, torch.Tensor):
                teacher_labels = target["labels"].new_zeros((0,))
            teacher_scores = target.get("teacher_scores")
            if not isinstance(teacher_scores, torch.Tensor):
                teacher_scores = target["scores"].new_zeros((0,))
            has_teacher = has_teacher or teacher_boxes.numel() > 0
            teacher_targets.append({
                "boxes": teacher_boxes,
                "labels": teacher_labels,
                "scores": teacher_scores,
                "is_soft": False,
            })

        reference = (
            raw_output
            if isinstance(raw_output, torch.Tensor)
            else next(iter(raw_output.values()))
        )
        if not has_teacher or self.distill_weight <= 0.0:
            updated = dict(result)
            updated["distill_loss"] = reference.sum().detach() * 0.0
            return updated

        if isinstance(raw_output, torch.Tensor):
            teacher_result = self._forward_single(
                raw_output,
                teacher_targets,
                include_background=False,
            )
        else:
            teacher_per_scale = [
                self._forward_single(
                    raw_output[scale],
                    self._targets_for_scale(teacher_targets, scale),
                    include_background=False,
                )
                for scale in ("p3", "p4", "p5")
            ]
            teacher_result = {
                key: torch.stack([item[key] for item in teacher_per_scale]).sum()
                for key in teacher_per_scale[0]
            }
        distill_loss = teacher_result["loss"]
        updated = dict(result)
        updated["loss"] = result["loss"] + self.distill_weight * distill_loss
        updated["distill_loss"] = distill_loss.detach()
        return updated

    def _add_global_count_loss(
        self,
        result: Dict[str, torch.Tensor],
        outputs: Sequence[torch.Tensor],
        targets: Sequence[Dict[str, Any]],
    ) -> Dict[str, torch.Tensor]:
        """Add a differentiable per-class total-count calibration loss."""
        reference = outputs[0]
        predicted_counts = torch.zeros(
            (reference.shape[0], self.num_classes),
            device=reference.device,
            dtype=reference.dtype,
        )
        for output in outputs:
            objectness = output[:, 4:5].sigmoid()
            class_probability = output[:, 5:].sigmoid()
            predicted_counts += (objectness * class_probability).sum(dim=(2, 3))

        target_counts = torch.zeros_like(predicted_counts)
        for batch_index, target in enumerate(targets):
            labels = target["labels"].to(device=reference.device, dtype=torch.long)
            scores = target["scores"].to(device=reference.device, dtype=reference.dtype)
            for label, score in zip(labels, scores):
                label_index = int(label.item())
                if 0 <= label_index < self.num_classes:
                    target_counts[batch_index, label_index] += score.clamp(0.0, 1.0)

        count_loss = F.smooth_l1_loss(
            torch.log1p(predicted_counts),
            torch.log1p(target_counts),
            reduction="mean",
        )
        updated = dict(result)
        updated["loss"] = result["loss"] + self.count_loss_weight * count_loss
        updated["count_loss"] = count_loss.detach()
        return updated

    @staticmethod
    def _targets_for_scale(
        targets: Sequence[Dict[str, Any]],
        scale: str,
    ) -> list[Dict[str, Any]]:
        """Route each normalized target box to exactly one feature scale."""
        routed: list[Dict[str, Any]] = []
        for target in targets:
            boxes = target["boxes"]
            if boxes.numel() == 0:
                mask = torch.zeros((0,), dtype=torch.bool, device=boxes.device)
            else:
                areas = (
                    (boxes[:, 2] - boxes[:, 0]).clamp_min(0)
                    * (boxes[:, 3] - boxes[:, 1]).clamp_min(0)
                )
                if scale == "p3":
                    mask = areas <= 0.02
                elif scale == "p4":
                    mask = (areas > 0.02) & (areas <= 0.15)
                elif scale == "p5":
                    mask = areas > 0.15
                else:
                    raise ValueError(f"Unsupported feature scale: {scale}")
            selected = dict(target)
            for key in ("boxes", "labels", "scores"):
                selected[key] = target[key][mask]
            routed.append(selected)
        return routed

    def _forward_single(
        self,
        raw_output: torch.Tensor,
        targets: Sequence[Dict[str, Any]],
        *,
        include_background: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Compute detection losses for a raw detector output batch."""
        if raw_output.ndim != 4:
            raise ValueError("raw_output must have shape [B, C, H, W]")
        batch_size, channels, grid_height, grid_width = raw_output.shape
        if channels != 5 + self.num_classes:
            raise ValueError(
                f"raw_output has {channels} channels, expected {5 + self.num_classes}"
            )
        device = raw_output.device
        dtype = raw_output.dtype

        target_box = torch.zeros(
            (batch_size, 4, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        target_objectness = torch.zeros(
            (batch_size, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        target_class = torch.zeros(
            (batch_size, self.num_classes, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        positive_weight = torch.zeros(
            (batch_size, grid_height, grid_width),
            device=device,
            dtype=dtype,
        )
        positive_mask = torch.zeros(
            (batch_size, grid_height, grid_width),
            device=device,
            dtype=torch.bool,
        )

        for batch_index, target in enumerate(targets):
            boxes = target["boxes"].to(device=device, dtype=dtype)
            labels = target["labels"].to(device=device, dtype=torch.long)
            scores = target["scores"].to(device=device, dtype=dtype)
            is_soft = bool(target.get("is_soft", False))
            label_weight = self.distill_weight if is_soft else self.hard_label_weight

            for box, label, score in zip(boxes, labels, scores):
                label_index = int(label.item())
                if label_index < 0 or label_index >= self.num_classes:
                    continue
                score_value = torch.clamp(score, min=0.0, max=1.0)
                if float(score_value.item()) <= 0.0:
                    continue
                x1, y1, x2, y2 = box.tolist()
                center_x = (float(x1) + float(x2)) / 2.0
                center_y = (float(y1) + float(y2)) / 2.0
                width = max(1e-5, float(x2) - float(x1))
                height = max(1e-5, float(y2) - float(y1))
                column = min(grid_width - 1, max(0, int(center_x * grid_width)))
                row = min(grid_height - 1, max(0, int(center_y * grid_height)))

                existing_score = float(target_objectness[batch_index, row, column])
                if positive_mask[batch_index, row, column] and existing_score > float(score_value):
                    continue

                encoded_x = min(1.0 - 1e-4, max(1e-4, center_x * grid_width - column))
                encoded_y = min(1.0 - 1e-4, max(1e-4, center_y * grid_height - row))
                encoded_w = min(1.0 - 1e-4, max(1e-4, width))
                encoded_h = min(1.0 - 1e-4, max(1e-4, height))

                positive_mask[batch_index, row, column] = True
                target_box[batch_index, :, row, column] = torch.tensor(
                    [encoded_x, encoded_y, encoded_w, encoded_h],
                    device=device,
                    dtype=dtype,
                )
                target_objectness[batch_index, row, column] = score_value
                target_class[batch_index, :, row, column] = 0
                target_class[batch_index, label_index, row, column] = 1.0
                positive_weight[batch_index, row, column] = (
                    float(label_weight) * torch.clamp(score_value, min=0.05)
                )

        pred_box = raw_output[:, :4].sigmoid()
        pred_objectness_logits = raw_output[:, 4]
        pred_class_logits = raw_output[:, 5:]

        if positive_mask.any():
            box_error = F.smooth_l1_loss(
                pred_box.permute(0, 2, 3, 1)[positive_mask],
                target_box.permute(0, 2, 3, 1)[positive_mask],
                reduction="none",
            ).mean(dim=1)
            weights = positive_weight[positive_mask]
            box_loss = (box_error * weights).sum() / weights.sum().clamp_min(1e-6)

            cls_error = F.binary_cross_entropy_with_logits(
                pred_class_logits.permute(0, 2, 3, 1)[positive_mask],
                target_class.permute(0, 2, 3, 1)[positive_mask],
                reduction="none",
            ).mean(dim=1)
            class_loss = (cls_error * weights).sum() / weights.sum().clamp_min(1e-6)

        else:
            box_loss = raw_output.sum() * 0.0
            class_loss = raw_output.sum() * 0.0

        objectness_error = F.binary_cross_entropy_with_logits(
            pred_objectness_logits,
            target_objectness,
            reduction="none",
        )
        objectness_weight = torch.full_like(
            objectness_error,
            fill_value=(max(0.0, self.no_object_weight) if include_background else 0.0),
        )
        objectness_weight[positive_mask] = (
            positive_weight[positive_mask]
            .clamp_min(1e-3)
            .to(dtype=objectness_weight.dtype)
        )
        objectness_loss = (
            objectness_error * objectness_weight
        ).sum() / objectness_weight.sum().clamp_min(1e-6)

        total = (
            self.box_weight * box_loss
            + self.objectness_weight * objectness_loss
            + self.class_weight * class_loss
        )
        return {
            "loss": total,
            "box_loss": box_loss.detach(),
            "objectness_loss": objectness_loss.detach(),
            "class_loss": class_loss.detach(),
            "count_loss": raw_output.sum().detach() * 0.0,
            "positive_cells": positive_mask.sum().detach(),
        }


def ensure_vrsbench_manifests(
    *,
    dataset_root: str | Path,
    output_dir: str | Path,
    class_names: Sequence[str] = DEFAULT_CLASS_NAMES,
    rebuild: bool = False,
    max_train_images: Optional[int] = None,
    max_val_images: Optional[int] = None,
) -> Dict[str, Path]:
    """Create train/val VRSBench manifests if missing."""
    output_root = resolve_path(output_dir)
    manifests = {
        "train": default_manifest_path(output_root, "train"),
        "val": default_manifest_path(output_root, "val"),
    }
    for split, path in manifests.items():
        if path.is_file() and not rebuild:
            continue
        convert_vrsbench_split(
            dataset_root,
            split,
            path,
            class_names=class_names,
            max_images=max_train_images if split == "train" else max_val_images,
        )
    return manifests


def build_dataloader(
    records: Sequence[Dict[str, Any]],
    *,
    dataset_root: str | Path,
    input_size: int | Sequence[int],
    class_names: Sequence[str],
    batch_size: int,
    num_workers: int,
    shuffle: bool,
    max_samples: Optional[int] = None,
    augmentation: Optional[Dict[str, Any]] = None,
    augmentation_seed: int = 42,
    class_balanced_sampling: bool = False,
) -> DataLoader:
    """Build a detection DataLoader."""
    dataset = DetectionManifestDataset(
        records,
        dataset_root=dataset_root,
        input_size=input_size,
        class_names=class_names,
        max_samples=max_samples,
        augmentation=augmentation,
        augmentation_seed=augmentation_seed,
    )
    sampler = None
    if class_balanced_sampling and len(dataset.records) > 0:
        weights = build_class_balanced_sample_weights(
            dataset.records,
            num_classes=len(class_names),
        )
        generator = torch.Generator().manual_seed(int(augmentation_seed))
        sampler = WeightedRandomSampler(
            weights,
            num_samples=len(weights),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=int(batch_size),
        shuffle=bool(shuffle) and sampler is None,
        sampler=sampler,
        num_workers=int(num_workers),
        collate_fn=detection_collate_fn,
        pin_memory=torch.cuda.is_available(),
    )


def train_detector(
    *,
    config: Dict[str, Any],
    data_root: str | Path,
    output_dir: str | Path,
    epochs: int,
    batch_size: int,
    num_workers: int,
    learning_rate: float,
    precision: str,
    device: str,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    train_manifest: Optional[str | Path] = None,
    val_manifest: Optional[str | Path] = None,
    teacher_pseudo_manifest: Optional[str | Path] = None,
    resume: Optional[str | Path] = None,
    rebuild_manifests: bool = False,
    run_identity: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Train the object-counting detector and save best/last checkpoints."""
    seed_everything(int(config.get("training", {}).get("seed", 42)))
    class_names = tuple(config.get("class_names", DEFAULT_CLASS_NAMES))
    input_size = parse_input_size(config.get("input_size", [640, 640]))
    output_root = resolve_path(output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    config_snapshot = output_root / "config_snapshot.json"
    config_snapshot.write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if (train_manifest is None) != (val_manifest is None):
        raise ValueError("train_manifest and val_manifest must be provided together")
    if train_manifest is not None and rebuild_manifests:
        raise ValueError(
            "explicit train/val manifests cannot be combined with rebuild_manifests"
        )
    if train_manifest is not None and val_manifest is not None:
        manifests = {
            "train": resolve_path(train_manifest),
            "val": resolve_path(val_manifest),
        }
        # Validate both prepared artifacts before any model initialization.
        load_manifest(manifests["train"])
        load_manifest(manifests["val"])
    else:
        manifests = ensure_vrsbench_manifests(
            dataset_root=data_root,
            output_dir=output_root,
            class_names=class_names,
            rebuild=rebuild_manifests,
            max_train_images=max_train_samples,
            max_val_images=max_val_samples,
        )

    teacher_manifest = (
        resolve_path(teacher_pseudo_manifest)
        if teacher_pseudo_manifest
        else None
    )
    training_config = config.get("training", {})
    hard_train_records = load_manifest(manifests["train"])
    dev_fraction = float(training_config.get("dev_fraction", 0.0))
    split_seed = int(training_config.get("split_seed", 42))
    if dev_fraction > 0.0:
        train_records, val_records = split_records_by_image(
            hard_train_records,
            dev_fraction=dev_fraction,
            seed=split_seed,
        )
        validation_source = "train_dev"
        fixed_train_manifest = write_manifest(
            train_records,
            output_root / "manifests" / f"round2_train_seed{split_seed}.jsonl",
        )
        fixed_dev_manifest = write_manifest(
            val_records,
            output_root / "manifests" / f"round2_dev_seed{split_seed}.jsonl",
        )
    else:
        train_records = list(hard_train_records)
        val_records = load_manifest(manifests["val"])
        validation_source = "official_val"
        fixed_train_manifest = manifests["train"]
        fixed_dev_manifest = manifests["val"]

    teacher_audit: Dict[str, int] = {
        "hard_images": len(train_records),
        "teacher_images_matched": 0,
        "teacher_boxes_kept": 0,
        "teacher_boxes_filtered": 0,
        "teacher_boxes_unmatched": 0,
    }
    if teacher_manifest:
        teacher_records = load_manifest(teacher_manifest)
        if bool(config.get("teacher", {}).get("require_provenance", False)):
            provenance = validate_teacher_provenance(teacher_records)
            audit_provenance = config.get("teacher", {}).get("audit_provenance")
            if not isinstance(audit_provenance, dict) or any(
                str(audit_provenance.get(key, "")) != str(provenance.get(key, ""))
                for key in ("teacher_name", "teacher_version", "checkpoint_sha256")
            ):
                raise ValueError(
                    "teacher audit provenance does not match teacher manifest"
                )
        train_records, teacher_audit = attach_teacher_targets(
            train_records,
            teacher_records,
            confidence_threshold=float(
                config.get("teacher", {}).get("confidence_threshold", 0.25)
            ),
            min_match_iou=float(
                config.get("teacher", {}).get("min_match_iou", 0.3)
            ),
        )
    data_identity = {
        "source_train_manifest_sha256": _sha256_file(manifests["train"]),
        "source_val_manifest_sha256": _sha256_file(manifests["val"]),
        "fixed_train_manifest_sha256": _sha256_file(fixed_train_manifest),
        "fixed_dev_manifest_sha256": _sha256_file(fixed_dev_manifest),
    }
    if teacher_manifest:
        data_identity["teacher_manifest_sha256"] = _sha256_file(teacher_manifest)
    resolved_run_identity = dict(run_identity or {})
    supplied_data_identity = resolved_run_identity.pop(
        "data_artifact_sha256",
        None,
    )
    if supplied_data_identity is not None and supplied_data_identity != data_identity:
        raise ValueError("controlled run identity data artifacts do not match")
    resolved_run_identity["data_artifact_sha256"] = data_identity
    if run_identity:
        (output_root / "run_identity.json").write_text(
            json.dumps(resolved_run_identity, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    data_audit = {
        "train": summarize_manifest(train_records),
        "dev": summarize_manifest(val_records),
        "official_val": summarize_manifest(load_manifest(manifests["val"])),
        "teacher": teacher_audit,
        "split_seed": split_seed,
        "augmentation_seed": int(training_config.get("augmentation_seed", 42)),
    }
    (output_root / "data_audit.json").write_text(
        json.dumps(data_audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    train_loader = build_dataloader(
        train_records,
        dataset_root=data_root,
        input_size=input_size,
        class_names=class_names,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=True,
        max_samples=max_train_samples,
        augmentation=training_config.get("augmentation", {}),
        augmentation_seed=int(training_config.get("augmentation_seed", 42)),
        class_balanced_sampling=bool(
            training_config.get("class_balanced_sampling", True)
        ),
    )
    val_loader = build_dataloader(
        val_records,
        dataset_root=data_root,
        input_size=input_size,
        class_names=class_names,
        batch_size=batch_size,
        num_workers=num_workers,
        shuffle=False,
        max_samples=max_val_samples,
    )
    if len(train_loader.dataset) == 0:
        raise ValueError("Training manifest contains no records")
    if len(val_loader.dataset) == 0:
        raise ValueError("Validation manifest contains no records")

    if not _device_available(device):
        raise RuntimeError(f"Requested training device is unavailable: {device}")
    runtime_device = torch.device(device)

    width = int(config.get("model_width", 24))
    architecture = str(config.get("model_architecture", "tiny_single_scale"))
    model = build_detector(
        architecture=architecture,
        class_names=class_names,
        width=width,
    ).to(runtime_device)
    # Keep trainable parameters in FP32. ``precision=fp16`` controls CUDA
    # autocast compute, while FP32 master weights keep GradScaler compatible
    # and avoid FP16 gradient unscale failures.

    loss_config = config.get("training", {}).get("loss", {})
    criterion = DetectionLoss(
        num_classes=len(class_names),
        box_weight=float(loss_config.get("box_weight", 5.0)),
        objectness_weight=float(loss_config.get("objectness_weight", 1.0)),
        class_weight=float(loss_config.get("class_weight", 1.0)),
        no_object_weight=float(loss_config.get("no_object_weight", 0.2)),
        hard_label_weight=float(loss_config.get("hard_label_weight", 1.0)),
        distill_weight=float(loss_config.get("distill_weight", 0.5)),
        count_loss_weight=float(loss_config.get("count_loss_weight", 0.2)),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(learning_rate),
        weight_decay=float(config.get("training", {}).get("weight_decay", 1e-4)),
    )
    warmup_epochs = max(0, int(training_config.get("warmup_epochs", 5)))

    def learning_rate_factor(step: int) -> float:
        if warmup_epochs and step < warmup_epochs:
            return float(step + 1) / float(warmup_epochs)
        cosine_steps = max(1, int(epochs) - warmup_epochs)
        progress = min(1.0, max(0.0, (step - warmup_epochs) / cosine_steps))
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=learning_rate_factor,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=runtime_device.type == "cuda" and precision.lower() == "fp16",
        init_scale=float(config.get("training", {}).get("amp_init_scale", 128.0)),
    )
    start_epoch = 0
    best_metrics: Optional[Dict[str, Any]] = None
    epochs_without_improvement = 0
    if resume:
        (
            start_epoch,
            best_metrics,
            epochs_without_improvement,
        ) = _load_resume_checkpoint(
            resume,
            model,
            optimizer,
            scheduler,
            scaler,
            runtime_device,
            expected_run_identity=resolved_run_identity,
        )
    history_path = output_root / "training_history.jsonl"
    if start_epoch == 0 and history_path.exists():
        history_path.unlink()

    last_checkpoint = output_root / "object_detector_last.pth"
    best_checkpoint = output_root / "object_detector_best.pth"
    patience = max(0, int(training_config.get("early_stopping_patience", 15)))
    min_epochs = max(1, int(training_config.get("min_epochs", 30)))
    stopped_early = False
    completed_epochs = start_epoch
    if runtime_device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(runtime_device)

    for epoch in range(start_epoch, int(epochs)):
        _set_dataloader_epoch(
            train_loader,
            epoch=epoch,
            seed=int(training_config.get("augmentation_seed", 42)),
        )
        train_metrics = _train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            scaler,
            runtime_device,
            precision,
            max_grad_norm=float(
                config.get("training", {}).get("gradient_clip_norm", 5.0)
            ),
        )
        if train_metrics.get("optimizer_steps", 0.0) > 0:
            scheduler.step()
        val_metrics = evaluate_detector(
            model=model,
            data_loader=val_loader,
            class_names=class_names,
            min_confidence=float(config.get("min_confidence", 0.3)),
            nms_iou_threshold=float(config.get("nms_iou_threshold", 0.5)),
            max_detections=int(config.get("max_detections", 300)),
            device=runtime_device,
            precision=precision,
            negative_classes_per_image=int(
                training_config.get("validation_negative_classes_per_image", 0)
            ),
        )
        epoch_record = {
            "epoch": epoch + 1,
            "train": train_metrics,
            "val": val_metrics,
            "learning_rate": scheduler.get_last_lr()[0],
        }
        completed_epochs = epoch + 1
        with history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(epoch_record, ensure_ascii=False) + "\n")

        if best_metrics is None or _is_better(val_metrics, best_metrics):
            best_metrics = val_metrics
            epochs_without_improvement = 0
            _save_checkpoint(
                best_checkpoint,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch=epoch + 1,
                class_names=class_names,
                width=width,
                architecture=architecture,
                config=config,
                metrics=val_metrics,
                best_metrics=best_metrics,
                epochs_without_improvement=epochs_without_improvement,
                run_identity=resolved_run_identity,
            )
        else:
            epochs_without_improvement += 1
        _save_checkpoint(
            last_checkpoint,
            model,
            optimizer,
            scheduler,
            scaler,
            epoch=epoch + 1,
            class_names=class_names,
            width=width,
            architecture=architecture,
            config=config,
            metrics=val_metrics,
            best_metrics=best_metrics,
            epochs_without_improvement=epochs_without_improvement,
            run_identity=resolved_run_identity,
        )
        logger.info("Epoch %s/%s: %s", epoch + 1, epochs, epoch_record)
        if (
            patience > 0
            and completed_epochs >= min_epochs
            and epochs_without_improvement >= patience
        ):
            stopped_early = True
            logger.info(
                "Early stopping after %s epochs without improvement",
                epochs_without_improvement,
            )
            break

    peak_memory_mb = (
        torch.cuda.max_memory_allocated(runtime_device) / (1024 ** 2)
        if runtime_device.type == "cuda"
        else 0.0
    )

    return {
        "module": "object_counting",
        "action": "train",
        "output_dir": str(output_root),
        "last_checkpoint": str(last_checkpoint),
        "best_checkpoint": str(best_checkpoint),
        "history": str(history_path),
        "config_snapshot": str(config_snapshot),
        "best_metrics": best_metrics or {},
        "completed_epochs": completed_epochs,
        "stopped_early": stopped_early,
        "model_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "best_checkpoint_bytes": (
            best_checkpoint.stat().st_size if best_checkpoint.is_file() else 0
        ),
        "peak_cuda_memory_mb": round(float(peak_memory_mb), 3),
        "validation_source": validation_source,
        "source_train_manifest": str(manifests["train"]),
        "source_val_manifest": str(manifests["val"]),
        "train_manifest": str(fixed_train_manifest),
        "dev_manifest": str(fixed_dev_manifest),
        "data_summary": {
            "train_records": len(train_records),
            "dev_records": len(val_records),
            "train_images": len({str(record["image"]) for record in train_records}),
            "dev_images": len({str(record["image"]) for record in val_records}),
            "teacher_audit": teacher_audit,
            "split_seed": split_seed,
            "dev_fraction": dev_fraction,
        },
        "run_identity": resolved_run_identity,
    }


def _set_dataloader_epoch(
    data_loader: DataLoader,
    *,
    epoch: int,
    seed: int,
) -> None:
    """Rebuild dataset and sampler randomness deterministically per epoch."""
    if hasattr(data_loader.dataset, "set_epoch"):
        data_loader.dataset.set_epoch(epoch)
    generator = getattr(data_loader.sampler, "generator", None)
    if isinstance(generator, torch.Generator):
        generator.manual_seed(int(seed) + int(epoch))


def _train_one_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: DetectionLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    precision: str,
    *,
    max_grad_norm: float,
) -> Dict[str, float]:
    """Run one training epoch."""
    model.train()
    totals = {
        "loss": 0.0,
        "box_loss": 0.0,
        "objectness_loss": 0.0,
        "class_loss": 0.0,
        "count_loss": 0.0,
        "distill_loss": 0.0,
        "positive_cells": 0.0,
    }
    batches = 0
    optimizer_steps = 0
    for batch in data_loader:
        images = batch["images"].to(device)
        input_dtype = _input_dtype_for_model(model)
        if input_dtype != torch.float32:
            images = images.to(dtype=input_dtype)
        targets = [
            _move_target_to_device(target, device)
            for target in batch["targets"]
        ]
        optimizer.zero_grad(set_to_none=True)
        with _autocast_context(device, precision):
            raw_output = model(images)
            losses = criterion(raw_output, targets)
        scaler.scale(losses["loss"]).backward()
        if max_grad_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scale_before = scaler.get_scale() if scaler.is_enabled() else None
        scaler.step(optimizer)
        scaler.update()
        if not scaler.is_enabled():
            optimizer_steps += 1
        elif scaler.get_scale() >= float(scale_before):
            optimizer_steps += 1

        for key in totals:
            value = losses[key]
            totals[key] += float(value.item() if isinstance(value, torch.Tensor) else value)
        batches += 1
    metrics = {
        key: value / max(1, batches)
        for key, value in totals.items()
    }
    metrics["optimizer_steps"] = float(optimizer_steps)
    return metrics


@torch.inference_mode()
def evaluate_detector(
    *,
    model: nn.Module,
    data_loader: DataLoader,
    class_names: Sequence[str],
    min_confidence: float,
    nms_iou_threshold: float,
    max_detections: int,
    device: torch.device,
    precision: str,
    object_type: Optional[str] = None,
    calibration_samples: Optional[list[Dict[str, Any]]] = None,
    calibration_floor: Optional[float] = None,
    negative_classes_per_image: int = 0,
) -> Dict[str, Any]:
    """Evaluate count metrics from detector predictions."""
    model.eval()
    accumulator = CountingMetricAccumulator()
    negative_accumulator = CountingMetricAccumulator()
    size_totals = {
        name: {"matched": 0, "targets": 0}
        for name in ("small", "medium", "large")
    }
    requested_class_index: Optional[int] = None
    evaluated_images = 0
    if object_type:
        requested_class_index = resolve_class_index(object_type, class_names)

    for batch in data_loader:
        images = batch["images"].to(device)
        input_dtype = _input_dtype_for_model(model)
        if input_dtype != torch.float32:
            images = images.to(dtype=input_dtype)
        with _autocast_context(device, precision):
            raw_output = model(images)
        cpu_output = (
            {key: value.float().cpu() for key, value in raw_output.items()}
            if isinstance(raw_output, dict)
            else raw_output.float().cpu()
        )
        for batch_index, target in enumerate(batch["targets"]):
            evaluated_images += 1
            grouped = targets_by_class(target)
            if requested_class_index is not None:
                class_indices = [requested_class_index]
            else:
                class_indices = sorted(grouped.keys())
                absent = [
                    index for index in range(len(class_names)) if index not in grouped
                ]
                if negative_classes_per_image > 0 and absent:
                    sample_id = str(target.get("sample_id", batch_index))
                    digest = hashlib.sha256(sample_id.encode("utf-8")).digest()
                    offset = int.from_bytes(digest[:4], "big") % len(absent)
                    rotated = absent[offset:] + absent[:offset]
                    class_indices.extend(rotated[: int(negative_classes_per_image)])
            for class_index in class_indices:
                sample_output = (
                    {
                        key: value[batch_index : batch_index + 1]
                        for key, value in cpu_output.items()
                    }
                    if isinstance(cpu_output, dict)
                    else cpu_output[batch_index : batch_index + 1]
                )
                predictions = decode_detector_outputs(
                    sample_output,
                    class_index=class_index,
                    min_confidence=(
                        min(min_confidence, float(calibration_floor))
                        if calibration_floor is not None
                        else min_confidence
                    ),
                    nms_iou_threshold=nms_iou_threshold,
                    max_detections=max_detections,
                )
                target_boxes = grouped.get(class_index, [])
                if calibration_samples is not None:
                    calibration_samples.append({
                        "class_name": str(class_names[class_index]),
                        "confidences": [
                            float(item["confidence"]) for item in predictions
                        ],
                        "target_count": len(target_boxes),
                    })
                predictions = [
                    item
                    for item in predictions
                    if float(item["confidence"]) >= min_confidence
                ]
                true_positive, false_positive, false_negative = (
                    detection_precision_recall(predictions, target_boxes)
                )
                size_result = detection_recall_by_size(predictions, target_boxes)
                for bucket, values in size_result.items():
                    size_totals[bucket]["matched"] += values["matched"]
                    size_totals[bucket]["targets"] += values["targets"]
                selected_accumulator = (
                    negative_accumulator
                    if requested_class_index is None and class_index not in grouped
                    else accumulator
                )
                selected_accumulator.update(
                    class_name=str(class_names[class_index]),
                    predicted_count=len(predictions),
                    target_count=len(target_boxes),
                    true_positive=true_positive,
                    false_positive=false_positive,
                    false_negative=false_negative,
                )
    result = accumulator.compute()
    result["evaluated_images"] = evaluated_images
    result["negative_queries"] = negative_accumulator.compute()
    result["per_size"] = {
        bucket: {
            **values,
            "recall": (
                values["matched"] / values["targets"]
                if values["targets"]
                else 0.0
            ),
        }
        for bucket, values in size_totals.items()
    }
    return result


def load_model_for_evaluation(
    *,
    checkpoint: str | Path,
    class_names: Sequence[str],
    width: int,
    device: str,
    precision: str,
) -> nn.Module:
    """Load a detector checkpoint for evaluation."""
    if not _device_available(device):
        raise RuntimeError(f"Requested evaluation device is unavailable: {device}")
    runtime_device = torch.device(device)
    model, _ = load_detector_checkpoint(
        str(checkpoint),
        class_names=class_names,
        width=width,
    )
    model.to(runtime_device)
    dtype = _runtime_dtype(precision, runtime_device)
    if dtype != torch.float32:
        model.to(dtype=dtype)
    model.eval()
    return model


def resolve_path(path_value: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (PROJECT_ROOT / path).resolve()


def _runtime_dtype(precision: str, device: torch.device) -> torch.dtype:
    precision_value = str(precision).lower()
    if precision_value == "fp32":
        return torch.float32
    if precision_value == "fp16":
        return torch.float16 if device.type == "cuda" else torch.float32
    if precision_value == "bf16":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    raise ValueError("precision must be fp32, fp16, or bf16")


def _autocast_context(device: torch.device, precision: str):
    """Return an autocast context for CUDA half-precision training."""
    if device.type != "cuda":
        return nullcontext()
    dtype = _runtime_dtype(precision, device)
    if dtype == torch.float32:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=dtype)


def _input_dtype_for_model(model: nn.Module) -> torch.dtype:
    """Return the explicit input dtype required by the model parameters."""
    try:
        parameter = next(model.parameters())
    except StopIteration:
        return torch.float32
    return parameter.dtype


def _device_available(device: str) -> bool:
    """Return whether the requested device is available."""
    return not str(device).startswith("cuda") or torch.cuda.is_available()


def _move_target_to_device(target: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    """Move tensor target fields to the runtime device."""
    moved = dict(target)
    moved["boxes"] = target["boxes"].to(device)
    moved["labels"] = target["labels"].to(device)
    moved["scores"] = target["scores"].to(device)
    for key in ("teacher_boxes", "teacher_labels", "teacher_scores"):
        if key in target:
            moved[key] = target[key].to(device)
    return moved


def _save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    *,
    epoch: int,
    class_names: Sequence[str],
    width: int,
    architecture: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
    best_metrics: Optional[Dict[str, Any]],
    epochs_without_improvement: int,
    run_identity: Mapping[str, Any],
) -> None:
    """Save a training checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {
            key: value.detach().cpu()
            for key, value in model.state_dict().items()
        },
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": int(epoch),
        "class_names": list(class_names),
        "model_config": {
            "width": int(width),
            "architecture": str(architecture),
        },
        "training_config": config,
        "metrics": metrics,
        "best_metrics": best_metrics,
        "epochs_without_improvement": int(epochs_without_improvement),
        "run_identity": dict(run_identity),
        "python_random_state": random.getstate(),
        "torch_random_state": torch.get_rng_state(),
        "cuda_random_state_all": (
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []
        ),
    }, path)


def _load_resume_checkpoint(
    checkpoint: str | Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    *,
    expected_run_identity: Mapping[str, Any],
) -> tuple[int, Optional[Dict[str, Any]], int]:
    """Load a resume checkpoint and return starting epoch and best metrics."""
    payload = _torch_load(checkpoint, map_location="cpu")
    if not isinstance(payload, dict):
        raise ValueError("Resume checkpoint must be a dictionary")
    state_dict = payload.get("state_dict", payload.get("model_state_dict"))
    if not isinstance(state_dict, dict):
        raise ValueError("Resume checkpoint missing state_dict")
    if payload.get("run_identity") != dict(expected_run_identity):
        raise ValueError("resume checkpoint run identity does not match")
    model.load_state_dict({
        str(key).removeprefix("module."): value
        for key, value in state_dict.items()
    }, strict=True)
    if isinstance(payload.get("optimizer_state_dict"), dict):
        optimizer.load_state_dict(payload["optimizer_state_dict"])
    if isinstance(payload.get("scheduler_state_dict"), dict):
        scheduler.load_state_dict(payload["scheduler_state_dict"])
    if isinstance(payload.get("scaler_state_dict"), dict):
        scaler.load_state_dict(payload["scaler_state_dict"])
    if "python_random_state" in payload:
        random.setstate(payload["python_random_state"])
    if "torch_random_state" in payload:
        torch.set_rng_state(payload["torch_random_state"])
    if device.type == "cuda" and payload.get("cuda_random_state_all"):
        torch.cuda.set_rng_state_all(payload["cuda_random_state_all"])
    return (
        int(payload.get("epoch", 0)),
        payload.get("best_metrics"),
        int(payload.get("epochs_without_improvement", 0)),
    )


def _sha256_file(path: str | Path) -> str:
    """Return a stable digest for one controlled data artifact."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _torch_load(path: str | Path, *, map_location: Any) -> Any:
    """Load a torch file with compatibility across PyTorch versions."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _is_better(candidate: Dict[str, Any], current: Dict[str, Any]) -> bool:
    """Compare validation metrics for best-checkpoint selection."""
    candidate_key = (
        float(candidate.get("accuracy", 0.0)),
        -float(candidate.get("mae", 0.0)),
        -float(candidate.get("rmse", 0.0)),
    )
    current_key = (
        float(current.get("accuracy", 0.0)),
        -float(current.get("mae", 0.0)),
        -float(current.get("rmse", 0.0)),
    )
    return candidate_key > current_key
