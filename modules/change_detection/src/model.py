"""Model wrappers for change detection inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np


class ChangeDetector(Protocol):
    """Inference contract shared by mock and checkpoint-backed detectors."""

    def predict(
        self,
        image_t1: np.ndarray,
        image_t2: np.ndarray,
        confidence_threshold: float,
    ) -> dict[str, Any]:
        """Return a class mask and confidence metadata."""


@dataclass(frozen=True)
class MissingWeightsDetector:
    """Detector placeholder that fails clearly when production weights are absent."""

    checkpoint_path: Path

    def predict(
        self,
        image_t1: np.ndarray,
        image_t2: np.ndarray,
        confidence_threshold: float,
    ) -> dict[str, Any]:
        """Raise a production-mode checkpoint error."""
        raise FileNotFoundError(
            "change detection checkpoint not found: "
            f"{self.checkpoint_path}. Enable mock_mode for smoke tests or "
            "train/download modules/change_detection/weights/change_detector.pth."
        )


@dataclass
class MockTinyCDDetector:
    """Deterministic CPU detector used only for mock integration tests."""

    min_change_ratio: float = 0.0

    def predict(
        self,
        image_t1: np.ndarray,
        image_t2: np.ndarray,
        confidence_threshold: float,
    ) -> dict[str, Any]:
        """Segment changed pixels by deterministic RGB differencing."""
        diff = np.abs(image_t2 - image_t1).mean(axis=2)
        changed = diff >= confidence_threshold
        if self.min_change_ratio > 0:
            changed_ratio = float(np.count_nonzero(changed) / changed.size)
            if changed_ratio < self.min_change_ratio:
                changed = np.zeros_like(changed, dtype=bool)

        mask = np.zeros(diff.shape, dtype=np.uint8)
        mask[changed] = 1
        changed_ratio = float(np.count_nonzero(mask) / mask.size)
        confidence = 0.82 if changed_ratio else 0.74
        confidence = min(0.99, confidence + changed_ratio * 0.1)
        return {
            "mask": mask,
            "estimated_miou": round(confidence, 4),
        }


class TorchTinyCDDetector:
    """Checkpoint-backed TinyCD-Lite detector."""

    def __init__(self, checkpoint_path: Path, device: str):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = self._load_model()

    def predict(
        self,
        image_t1: np.ndarray,
        image_t2: np.ndarray,
        confidence_threshold: float,
    ) -> dict[str, Any]:
        """Run TinyCD-Lite and return class predictions."""
        import torch
        import torch.nn.functional as functional

        tensor_t1 = self._to_tensor(image_t1)
        tensor_t2 = self._to_tensor(image_t2)
        with torch.inference_mode():
            logits = self.model(tensor_t1, tensor_t2)
            probabilities = functional.softmax(logits, dim=1)
            probability_change = probabilities[:, 1]
            mask = (probability_change >= confidence_threshold).to(torch.uint8)
            confidence = torch.where(mask.bool(), probability_change, probabilities[:, 0])
        return {
            "mask": mask.squeeze(0).cpu().numpy().astype(np.uint8),
            "estimated_miou": round(float(confidence.mean().cpu().item()), 4),
        }

    def _load_model(self):
        import torch

        model = TinyCDLite(num_classes=2)
        state = torch.load(
            self.checkpoint_path,
            map_location="cpu",
            weights_only=False,
        )
        if isinstance(state, dict) and "state_dict" in state:
            state = state["state_dict"]
        if not isinstance(state, dict):
            raise ValueError(
                f"Unsupported checkpoint format: {self.checkpoint_path}"
            )
        model.load_state_dict(state)
        model.eval()
        target_device = self.device
        if target_device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested but CUDA is unavailable")
        model.to(target_device)
        return model

    def _to_tensor(self, image: np.ndarray):
        import torch

        tensor = torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0)
        return tensor.to(self.device, dtype=torch.float32)


def load_tinycd_lite(checkpoint_path: Path, device: str) -> ChangeDetector:
    """Create a checkpoint-backed TinyCD-Lite detector."""
    return TorchTinyCDDetector(checkpoint_path, device)


class TinyCDLite:  # pragma: no cover - covered when real checkpoints exist.
    """Small Siamese CNN used by the change-detection training script."""

    def __new__(cls, num_classes: int = 2):
        import torch
        from torch import nn

        class _TinyCDLite(nn.Module):
            def __init__(self, classes: int):
                super().__init__()
                self.encoder = nn.Sequential(
                    nn.Conv2d(3, 16, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(16, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                )
                self.head = nn.Sequential(
                    nn.Conv2d(32, 32, kernel_size=3, padding=1),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(32, classes, kernel_size=1),
                )

            def forward(self, image_t1, image_t2):
                feat_t1 = self.encoder(image_t1)
                feat_t2 = self.encoder(image_t2)
                return self.head(torch.abs(feat_t2 - feat_t1))

        return _TinyCDLite(num_classes)
