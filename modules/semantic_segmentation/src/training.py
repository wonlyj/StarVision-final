"""Training helpers for Potsdam semantic segmentation."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence
import random

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from shared.eo_encoder import set_encoder_training_mode

from modules.semantic_segmentation.src.data import (
    PotsdamSegmentationDataset,
    image_to_tensor,
    rgb_mask_to_index,
)
from modules.semantic_segmentation.src.metrics import SegmentationConfusionMatrix
from modules.semantic_segmentation.src.model import SemanticSegmentationModel
from shared.eo_encoder import build_eo_encoder, load_encoder_checkpoint


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and torch RNGs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_segmentation_model(
    *,
    width: int,
    decoder_channels: int,
    init_encoder_checkpoint: str | Path | None = None,
    architecture: str = "lightweight_eo_v1",
    pretrained_model_path: str | Path | None = None,
) -> SemanticSegmentationModel:
    """Build a segmentation model from a fresh or restored encoder."""
    if init_encoder_checkpoint:
        encoder, _ = load_encoder_checkpoint(init_encoder_checkpoint)
    else:
        encoder = build_eo_encoder(
            architecture,
            width=width,
            pretrained_model_path=pretrained_model_path,
        )
    return SemanticSegmentationModel(encoder, num_classes=6, decoder_channels=decoder_channels)


def build_loader(
    records: Sequence[dict[str, Any]],
    processed_root: str | Path,
    prepared_root: str | Path,
    *,
    crop_size: int,
    batch_size: int,
    num_workers: int,
    augment: bool,
    shuffle: bool,
) -> DataLoader:
    """Build a manifest-backed Potsdam data loader."""
    dataset = PotsdamSegmentationDataset(
        records,
        processed_root,
        prepared_root,
        crop_size=crop_size,
        augment=augment,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


def dice_loss(logits: torch.Tensor, target: torch.Tensor, num_classes: int = 6) -> torch.Tensor:
    """Compute macro soft Dice loss over the six Potsdam classes."""
    probabilities = logits.softmax(dim=1)
    one_hot = F.one_hot(target.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
    intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
    denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    return 1.0 - ((2 * intersection + 1.0) / (denominator + 1.0)).mean()


def run_segmentation_epoch(
    model: SemanticSegmentationModel,
    loader: DataLoader,
    *,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
    precision: str = "fp32",
    dice_weight: float = 0.5,
    scaler: torch.amp.GradScaler | None = None,
) -> dict[str, Any]:
    """Train or evaluate one patch-level epoch."""
    training = optimizer is not None
    model.train(training)
    set_encoder_training_mode(model.encoder, training)
    confusion = SegmentationConfusionMatrix(num_classes=6)
    total_loss = 0.0
    total_images = 0
    active_scaler = scaler or torch.amp.GradScaler(
        "cuda", enabled=training and device.type == "cuda" and precision == "fp16",
    )
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        context = (
            torch.autocast(device_type="cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16)
            if device.type == "cuda" and precision in {"fp16", "bf16"}
            else nullcontext()
        )
        with context:
            logits = model(images)
            ce = F.cross_entropy(logits, masks, ignore_index=255)
            loss = ce + float(dice_weight) * dice_loss(logits, masks)
        if not bool(torch.isfinite(loss)):
            raise RuntimeError("Non-finite semantic-segmentation loss")
        if training:
            if active_scaler.is_enabled():
                active_scaler.scale(loss).backward()
                active_scaler.step(optimizer)
                active_scaler.update()
            else:
                loss.backward()
                optimizer.step()
        prediction = logits.detach().argmax(dim=1)
        confusion.update(prediction, masks)
        total_loss += float(loss.detach()) * images.shape[0]
        total_images += images.shape[0]
    if total_images == 0:
        raise ValueError("semantic-segmentation loader is empty")
    return {"loss": total_loss / total_images, "images": total_images, **confusion.compute()}


def source_tile_ownership(
    starts: Sequence[int],
    *,
    patch_size: int,
    source_length: int,
) -> dict[int, tuple[int, int, int, int]]:
    """Assign each unique overlapping window a non-overlapping source interval.

    Returns ``start -> (global_begin, global_end, local_begin, local_end)``.
    Duplicate legacy starts intentionally collapse to one ownership interval.
    """
    unique = sorted(set(int(value) for value in starts))
    ownership: dict[int, tuple[int, int, int, int]] = {}
    for index, start in enumerate(unique):
        global_begin = (
            0
            if index == 0
            else (unique[index - 1] + start + patch_size) // 2
        )
        global_end = (
            source_length
            if index == len(unique) - 1
            else (start + unique[index + 1] + patch_size) // 2
        )
        ownership[start] = (
            global_begin,
            global_end,
            global_begin - start,
            global_end - start,
        )
    return ownership


def evaluate_source_tiles(
    model: SemanticSegmentationModel,
    records: Sequence[dict[str, Any]],
    *,
    processed_root: str | Path,
    prepared_root: str | Path,
    device: torch.device,
    precision: str,
) -> dict[str, Any]:
    """Reconstruct unique full source tiles and compute unbiased mIoU.

    Overlapping predictions are partitioned at the midpoint between patch
    centres. Repeated LOGCAN border windows are evaluated once.
    """
    by_tile: dict[str, list[dict[str, Any]]] = {}
    for row in records:
        by_tile.setdefault(str(row["source_tile"]), []).append(dict(row))
    if not by_tile:
        raise ValueError("source-tile evaluation requires non-empty records")
    processed = Path(processed_root).expanduser().resolve()
    prepared = Path(prepared_root).expanduser().resolve()
    overall = SegmentationConfusionMatrix(num_classes=6)
    per_tile: dict[str, dict[str, Any]] = {}
    model.eval()
    for tile_id, tile_rows in sorted(by_tile.items()):
        source_width = int(tile_rows[0]["source_width"])
        source_height = int(tile_rows[0]["source_height"])
        patch_size = int(tile_rows[0]["patch_size"])
        windows: dict[tuple[int, int, int, int], dict[str, Any]] = {}
        for row in sorted(tile_rows, key=lambda item: int(item["patch_index"])):
            window = row["window"]
            key = (
                int(window["x0"]), int(window["y0"]),
                int(window["x1"]), int(window["y1"]),
            )
            windows.setdefault(key, row)
        x_ownership = source_tile_ownership(
            [window[0] for window in windows],
            patch_size=patch_size,
            source_length=source_width,
        )
        y_ownership = source_tile_ownership(
            [window[1] for window in windows],
            patch_size=patch_size,
            source_length=source_height,
        )
        prediction_tile = torch.full((source_height, source_width), 255, dtype=torch.uint8)
        target_tile = torch.full_like(prediction_tile, 255)
        coverage = torch.zeros_like(prediction_tile, dtype=torch.bool)
        for window, row in windows.items():
            image_path = processed / row["image"]
            mask_root = prepared if row["mask_source"] == "repaired_overlay" else processed
            mask_path = mask_root / row["mask"]
            with Image.open(image_path) as source:
                image = source.convert("RGB")
            with Image.open(mask_path) as source:
                target = torch.from_numpy(
                    rgb_mask_to_index(np.asarray(source.convert("RGB"))).astype(np.uint8)
                )
            tensor = image_to_tensor(image).unsqueeze(0).to(device)
            context = (
                torch.autocast(
                    device_type="cuda",
                    dtype=torch.float16 if precision == "fp16" else torch.bfloat16,
                )
                if device.type == "cuda" and precision in {"fp16", "bf16"}
                else nullcontext()
            )
            with torch.inference_mode(), context:
                prediction = model(tensor).argmax(dim=1)[0].to(torch.uint8).cpu()
            x0, y0, _, _ = window
            gx0, gx1, lx0, lx1 = x_ownership[x0]
            gy0, gy1, ly0, ly1 = y_ownership[y0]
            prediction_tile[gy0:gy1, gx0:gx1] = prediction[ly0:ly1, lx0:lx1]
            target_tile[gy0:gy1, gx0:gx1] = target[ly0:ly1, lx0:lx1]
            coverage[gy0:gy1, gx0:gx1] = True
        if not bool(coverage.all()):
            raise RuntimeError(f"Source tile reconstruction has uncovered pixels: {tile_id}")
        tile_confusion = SegmentationConfusionMatrix(num_classes=6)
        tile_confusion.update(prediction_tile, target_tile)
        overall.update(prediction_tile, target_tile)
        per_tile[tile_id] = {
            **tile_confusion.compute(),
            "unique_windows": len(windows),
            "manifest_rows": len(tile_rows),
            "source_width": source_width,
            "source_height": source_height,
        }
    return {
        **overall.compute(),
        "evaluated_source_tiles": len(by_tile),
        "per_source_tile": per_tile,
        "evaluation_unit": "reconstructed_source_tile",
    }
