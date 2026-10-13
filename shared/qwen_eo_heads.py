"""Tiny Route-A heads consuming frozen Qwen visual tokens."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F


class QwenSceneTokenHead(nn.Module):
    """Pool Qwen visual tokens and classify the global scene."""

    def __init__(self, feature_dim: int, num_classes: int, hidden_dim: int = 256) -> None:
        """Build a two-layer classification head."""
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.network = nn.Sequential(
            nn.LayerNorm(self.feature_dim),
            nn.Linear(self.feature_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.num_classes),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Return logits from ``[tokens, dim]`` or ``[batch, tokens, dim]``."""
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(0)
        if tokens.ndim != 3 or tokens.shape[-1] != self.feature_dim:
            raise ValueError("Qwen scene head received an incompatible token tensor")
        parameter = next(self.parameters())
        pooled = tokens.to(device=parameter.device, dtype=parameter.dtype).mean(dim=1)
        return self.network(pooled)


class QwenSegmentationTokenHead(nn.Module):
    """Decode the Qwen token grid into a coarse Route-A segmentation mask."""

    def __init__(self, feature_dim: int, num_classes: int = 6, hidden_dim: int = 128) -> None:
        """Build a small convolutional token-grid decoder."""
        super().__init__()
        self.feature_dim = int(feature_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.decoder = nn.Sequential(
            nn.Conv2d(self.feature_dim, self.hidden_dim, 1, bias=False),
            nn.GroupNorm(8, self.hidden_dim),
            nn.GELU(),
            nn.Conv2d(self.hidden_dim, self.num_classes, 1),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        grid_size: tuple[int, int],
        output_size: tuple[int, int],
    ) -> torch.Tensor:
        """Reshape tokens to their grid and upsample logits to the requested size."""
        if tokens.ndim != 2 or tokens.shape[-1] != self.feature_dim:
            raise ValueError("Qwen segmentation head received incompatible tokens")
        grid_height, grid_width = grid_size
        if tokens.shape[0] != grid_height * grid_width:
            raise ValueError("Qwen token count does not match grid_size")
        parameter = next(self.parameters())
        features = tokens.to(
            device=parameter.device,
            dtype=parameter.dtype,
        ).transpose(0, 1).reshape(
            1,
            self.feature_dim,
            grid_height,
            grid_width,
        )
        logits = self.decoder(features)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


def save_qwen_head_checkpoint(
    path: str | Path,
    head: QwenSceneTokenHead | QwenSegmentationTokenHead,
    *,
    class_names: Sequence[str],
    label_map_id: str,
) -> Path:
    """Save a versioned Qwen-token head without duplicating the Qwen base."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    task = "scene" if isinstance(head, QwenSceneTokenHead) else "segmentation"
    torch.save({
        "format_version": 1,
        "architecture": f"qwen_tokens_{task}_head_v1",
        "feature_dim": head.feature_dim,
        "hidden_dim": head.hidden_dim,
        "class_names": list(class_names),
        "label_map_id": label_map_id,
        "state_dict": head.state_dict(),
    }, target)
    return target


def load_qwen_head_checkpoint(
    path: str | Path,
    *,
    task: str,
) -> tuple[QwenSceneTokenHead | QwenSegmentationTokenHead, dict[str, Any]]:
    """Restore a Route-A head and validate its task identity."""
    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Qwen token head checkpoint not found: {checkpoint}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    expected = f"qwen_tokens_{task}_head_v1"
    if not isinstance(payload, Mapping) or payload.get("architecture") != expected:
        raise ValueError(f"Expected {expected} checkpoint")
    class_names = payload.get("class_names")
    if not isinstance(class_names, list) or len(class_names) < 2:
        raise ValueError("Qwen token head has no valid class map")
    if task == "scene":
        head: QwenSceneTokenHead | QwenSegmentationTokenHead = QwenSceneTokenHead(
            int(payload["feature_dim"]),
            len(class_names),
            int(payload["hidden_dim"]),
        )
    elif task == "segmentation":
        head = QwenSegmentationTokenHead(
            int(payload["feature_dim"]),
            len(class_names),
            int(payload["hidden_dim"]),
        )
    else:
        raise ValueError(f"Unsupported Qwen token task: {task}")
    head.load_state_dict(payload["state_dict"], strict=True)
    return head, dict(payload)
