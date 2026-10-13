"""Multi-scale segmentation decoder for the shared EO encoder."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from shared.eo_encoder import EOEncoder, file_sha256


class SemanticDecoder(nn.Module):
    """Fuse four encoder scales into dense class logits."""

    def __init__(self, channels: tuple[int, ...], *, num_classes: int, decoder_channels: int = 64) -> None:
        super().__init__()
        self.projections = nn.ModuleList(
            nn.Conv2d(channel, decoder_channels, kernel_size=1) for channel in channels
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(decoder_channels * len(channels), decoder_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(decoder_channels),
            nn.GELU(),
            nn.Conv2d(decoder_channels, num_classes, kernel_size=1),
        )

    def forward(self, features: tuple[torch.Tensor, ...], output_size: tuple[int, int]) -> torch.Tensor:
        """Project, align, and fuse a four-level feature pyramid."""
        target = features[0].shape[-2:]
        projected = [
            F.interpolate(layer(feature), size=target, mode="bilinear", align_corners=False)
            for layer, feature in zip(self.projections, features)
        ]
        logits = self.fuse(torch.cat(projected, dim=1))
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class SemanticSegmentationModel(nn.Module):
    """Shared EO encoder plus a lightweight multi-scale decoder."""

    def __init__(
        self,
        encoder: EOEncoder,
        *,
        num_classes: int = 6,
        decoder_channels: int = 64,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.num_classes = int(num_classes)
        self.decoder_channels = int(decoder_channels)
        self.decoder = SemanticDecoder(
            encoder.output_channels,
            num_classes=self.num_classes,
            decoder_channels=self.decoder_channels,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """Return original-resolution class logits."""
        return self.decoder(self.encoder(images), images.shape[-2:])


def save_segmentation_checkpoint(
    path: str | Path,
    model: SemanticSegmentationModel,
    encoder_checkpoint: str | Path,
    *,
    metrics: Mapping[str, Any] | None = None,
) -> Path:
    """Save only the decoder plus its shared-encoder identity."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 1,
        "architecture": "shared_eo_segmentation_head_v1",
        "num_classes": model.num_classes,
        "decoder_channels": model.decoder_channels,
        "label_map_id": "isprs-potsdam-6class-v1",
        "encoder_sha256": file_sha256(encoder_checkpoint),
        "decoder_state_dict": model.decoder.state_dict(),
        "metrics": dict(metrics or {}),
    }, target)
    return target


def load_segmentation_head(
    path: str | Path,
    encoder: EOEncoder,
    encoder_checkpoint: str | Path,
) -> tuple[SemanticSegmentationModel, dict[str, Any]]:
    """Load a decoder after verifying the exact encoder SHA256."""
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Semantic-segmentation checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("architecture") != "shared_eo_segmentation_head_v1":
        raise ValueError("Unsupported semantic-segmentation checkpoint architecture")
    if payload.get("encoder_sha256") != file_sha256(encoder_checkpoint):
        raise ValueError("Segmentation head was trained for a different shared EO encoder")
    model = SemanticSegmentationModel(
        encoder,
        num_classes=int(payload.get("num_classes", 6)),
        decoder_channels=int(payload.get("decoder_channels", 64)),
    )
    model.decoder.load_state_dict(payload["decoder_state_dict"], strict=True)
    return model, dict(payload)
