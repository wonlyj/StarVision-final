"""Training and evaluation helpers for scene classification."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from shared.eo_encoder import set_encoder_training_mode

from modules.scene_classification.src.data import NWPUSceneDataset
from modules.scene_classification.src.model import SceneClassificationModel
from shared.eo_encoder import build_eo_encoder, load_encoder_checkpoint


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_scene_model(
    *,
    num_classes: int,
    width: int,
    init_encoder_checkpoint: str | Path | None = None,
    architecture: str = "lightweight_eo_v1",
    pretrained_model_path: str | Path | None = None,
) -> SceneClassificationModel:
    """Build a classifier from a fresh or restored shared encoder."""
    if init_encoder_checkpoint:
        encoder, _ = load_encoder_checkpoint(init_encoder_checkpoint)
    else:
        encoder = build_eo_encoder(
            architecture,
            width=width,
            pretrained_model_path=pretrained_model_path,
        )
    return SceneClassificationModel(encoder, num_classes=num_classes)


def build_loader(
    records: Sequence[dict[str, Any]],
    data_root: str | Path,
    *,
    input_size: tuple[int, int],
    batch_size: int,
    num_workers: int,
    augment: bool,
    shuffle: bool,
) -> DataLoader:
    """Build a manifest-backed NWPU data loader."""
    return DataLoader(
        NWPUSceneDataset(records, data_root, input_size=input_size, augment=augment),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def run_scene_epoch(
    model: SceneClassificationModel,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    precision: str = "fp32",
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, float]:
    """Train or evaluate one classification epoch."""
    training = optimizer is not None
    model.train(training)
    set_encoder_training_mode(model.encoder, training)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1 if training else 0.0)
    total_loss = 0.0
    total = 0
    top1 = 0
    top5 = 0
    confusion: torch.Tensor | None = None
    active_scaler = scaler or torch.amp.GradScaler(
        "cuda", enabled=training and device.type == "cuda" and precision == "fp16",
    )
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(device_type="cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
            if device.type == "cuda" and precision in {"fp16", "bf16"}
            else nullcontext()
        )
        with context:
            logits = model(images)
            loss = criterion(logits, labels)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite scene-classification loss")
        if training:
            if active_scaler.is_enabled():
                active_scaler.scale(loss).backward()
                active_scaler.step(optimizer)
                active_scaler.update()
            else:
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * labels.numel()
        total += labels.numel()
        predictions = logits.topk(min(5, logits.shape[1]), dim=1).indices
        if confusion is None:
            confusion = torch.zeros(
                (logits.shape[1], logits.shape[1]), dtype=torch.int64
            )
        encoded = labels.detach().cpu() * logits.shape[1] + predictions[:, 0].detach().cpu()
        confusion += torch.bincount(
            encoded, minlength=logits.shape[1] ** 2
        ).reshape(logits.shape[1], logits.shape[1])
        top1 += int((predictions[:, 0] == labels).sum())
        top5 += int((predictions == labels[:, None]).any(dim=1).sum())
    if total == 0:
        raise ValueError("scene-classification loader is empty")
    assert confusion is not None
    true_positive = confusion.diag().float()
    precision_denominator = confusion.sum(dim=0).float()
    recall_denominator = confusion.sum(dim=1).float()
    precision_values = true_positive / precision_denominator.clamp_min(1)
    recall_values = true_positive / recall_denominator.clamp_min(1)
    f1 = 2 * precision_values * recall_values / (precision_values + recall_values).clamp_min(1e-12)
    valid = recall_denominator > 0
    return {
        "loss": total_loss / total,
        "accuracy": top1 / total,
        "top5_accuracy": top5 / total,
        "macro_f1": float(f1[valid].mean()) if bool(valid.any()) else 0.0,
        "confusion_matrix": confusion.tolist(),
        "samples": total,
    }
