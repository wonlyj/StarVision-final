"""Lightweight temporal evidence components on top of shared Qwen visual tokens."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from modules.flood_change_captioning.src.contracts import (
    OBJECT_TYPES,
    VISIBLE_DAMAGE_OBJECT_TYPES,
    WATER_CHANGES,
)


class FloodTemporalAdapter(nn.Module):
    """Learn temporal interactions without creating another vision backbone."""

    def __init__(self, *, feature_dim: int, hidden_dim: int, num_heads: int = 4) -> None:
        super().__init__()
        if hidden_dim not in {128, 192, 256} and hidden_dim != feature_dim:
            # Small fixture dimensions are allowed for unit tests; production search is validated by training CLI.
            if hidden_dim <= 0:
                raise ValueError("hidden_dim must be positive")
        if hidden_dim % num_heads:
            raise ValueError("hidden_dim must be divisible by num_heads")
        self.project = nn.Linear(feature_dim, hidden_dim)
        self.forward_cross_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.backward_cross_attention = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.global_query = nn.Parameter(torch.zeros(1, 1, hidden_dim))

    def forward(self, features_t1: torch.Tensor, features_t2: torch.Tensor, *, grid_size: tuple[int, int]) -> dict[str, Any]:
        if features_t1.shape != features_t2.shape or features_t1.ndim != 3:
            raise ValueError("paired visual features must share [batch, tokens, dim] shape")
        if features_t1.shape[1] != grid_size[0] * grid_size[1]:
            raise ValueError("grid_size does not match visual token count")
        h1, h2 = self.project(features_t1), self.project(features_t2)
        forward, _ = self.forward_cross_attention(h2, h1, h1, need_weights=False)
        backward, _ = self.backward_cross_attention(h1, h2, h2, need_weights=False)
        spatial = self.norm(h2 - h1 + (h2 - h1).abs() + forward - backward)
        global_tokens = spatial.mean(dim=1, keepdim=True) + self.global_query
        return {"spatial_tokens": spatial, "global_tokens": global_tokens, "grid_size": grid_size}


class FloodEvidenceHead(nn.Module):
    """Multi-task public evidence and private nuisance/non-flood logits."""

    def __init__(self, *, hidden_dim: int) -> None:
        super().__init__()
        self.water_changes = nn.Linear(hidden_dim, len(WATER_CHANGES))
        self.affected_objects = nn.Linear(hidden_dim, len(OBJECT_TYPES))
        self.obscured_or_missing_objects = nn.Linear(hidden_dim, len(OBJECT_TYPES))
        self.visible_structural_damage_objects = nn.Linear(hidden_dim, len(VISIBLE_DAMAGE_OBJECT_TYPES))
        self.spatial_directions = nn.Linear(hidden_dim, 11)
        self.spatial_extent = nn.Linear(hidden_dim, 5)
        self.nuisance = nn.Linear(hidden_dim, 3)
        self.non_flood_change = nn.Linear(hidden_dim, 2)

    def forward(self, temporal: dict[str, Any]) -> dict[str, Any]:
        spatial = temporal["spatial_tokens"]
        global_features = temporal["global_tokens"].squeeze(1)
        return {
            "spatial_tokens": spatial,
            "grid_size": temporal["grid_size"],
            "public_logits": {
                "water_changes": self.water_changes(global_features),
                "affected_objects": self.affected_objects(global_features),
                "spatial_directions": self.spatial_directions(global_features),
                "spatial_extent": self.spatial_extent(global_features),
                "obscured_or_missing_objects": self.obscured_or_missing_objects(global_features),
                "visible_structural_damage_objects": self.visible_structural_damage_objects(global_features),
            },
            "internal_logits": {
                "nuisance": self.nuisance(global_features),
                "non_flood_change": self.non_flood_change(global_features),
            },
        }
