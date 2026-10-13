"""Scene-classification head on the shared EO encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from shared.eo_encoder import EOEncoder, file_sha256


class SceneClassificationModel(nn.Module):
    """Global-pooling classification head attached to one shared encoder."""

    def __init__(self, encoder: EOEncoder, *, num_classes: int, dropout: float = 0.1) -> None:
        super().__init__()
        if num_classes <= 1:
            raise ValueError("num_classes must be greater than one")
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(float(dropout)),
            nn.Linear(encoder.output_channels[-1], num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return class logits for a batch of normalized images."""
        return self.head(self.encoder(images)[-1])


def save_scene_checkpoint(
    path: str | Path,
    model: SceneClassificationModel,
    class_names: Sequence[str],
    encoder_checkpoint: str | Path,
    *,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Save only the scene head plus its shared-encoder identity."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "architecture": "shared_eo_scene_head_v1",
        "class_names": list(class_names),
        "label_map_id": "nwpu-resisc45-v1",
        "encoder_sha256": file_sha256(encoder_checkpoint),
        "head_state_dict": model.head.state_dict(),
        "metrics": dict(metrics or {}),
    }, target)
    return target


def load_scene_head(
    path: str | Path,
    encoder: EOEncoder,
    encoder_checkpoint: str | Path,
) -> tuple[SceneClassificationModel, dict[str, Any]]:
    """Load a scene head after verifying the exact encoder SHA256."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Scene-classification checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("architecture") != "shared_eo_scene_head_v1":
        raise ValueError("Unsupported scene-classification checkpoint architecture")
    expected = payload.get("encoder_sha256")
    actual = file_sha256(encoder_checkpoint)
    if expected != actual:
        raise ValueError("Scene head was trained for a different shared EO encoder")
    class_names = payload.get("class_names")
    if not isinstance(class_names, list) or len(class_names) < 2:
        raise ValueError("Scene checkpoint has no valid class map")
    model = SceneClassificationModel(encoder, num_classes=len(class_names))
    model.head.load_state_dict(payload["head_state_dict"], strict=True)
    return model, dict(payload)
