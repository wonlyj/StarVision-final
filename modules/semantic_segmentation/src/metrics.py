"""Streaming semantic-segmentation metrics."""

from __future__ import annotations

import torch


class SegmentationConfusionMatrix:
    """Streaming six-class confusion matrix with IoU summaries."""

    def __init__(self, num_classes: int = 6, ignore_index: int = 255) -> None:
        """Initialize an empty confusion matrix."""
        self.num_classes = int(num_classes)
        self.ignore_index = int(ignore_index)
        self.matrix = torch.zeros((num_classes, num_classes), dtype=torch.int64)

    def update(self, prediction: torch.Tensor, target: torch.Tensor) -> None:
        """Accumulate one prediction/target tensor pair."""
        prediction = prediction.detach().view(-1).cpu().long()
        target = target.detach().view(-1).cpu().long()
        valid = (target != self.ignore_index) & (target >= 0) & (target < self.num_classes)
        bins = target[valid] * self.num_classes + prediction[valid]
        self.matrix += torch.bincount(bins, minlength=self.num_classes ** 2).reshape(
            self.num_classes, self.num_classes
        )

    def compute(self) -> dict[str, object]:
        """Return mIoU, pixel accuracy, and per-class IoU."""
        matrix = self.matrix.double()
        intersection = matrix.diag()
        union = matrix.sum(0) + matrix.sum(1) - intersection
        iou = torch.where(union > 0, intersection / union, torch.nan)
        accuracy = intersection.sum() / matrix.sum().clamp_min(1)
        return {
            "miou": float(torch.nanmean(iou)),
            "pixel_accuracy": float(accuracy),
            "per_class_iou": [None if torch.isnan(value) else float(value) for value in iou],
        }
