"""Tests for the frozen-Qwen Route-A heads and training loops."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from shared.qwen_eo_heads import (
    QwenSceneTokenHead,
    QwenSegmentationTokenHead,
    load_qwen_head_checkpoint,
    save_qwen_head_checkpoint,
)
from shared.qwen_eo_training import (
    run_qwen_scene_epoch,
    run_qwen_segmentation_epoch,
)


class _FakeVisionEncoder:
    """Return a stable 2x2 token grid without loading a base model."""

    def encode(self, image_path: str) -> dict[str, object]:
        """Encode any existing image into four deterministic tokens."""
        assert Path(image_path).is_file()
        return {
            "features": torch.arange(32, dtype=torch.float16).reshape(4, 8),
            "grid_size": (2, 2),
            "original_size": (4, 4),
        }


def test_qwen_heads_accept_half_precision_tokens_on_cpu() -> None:
    """Heads should align frozen encoder tokens with their own runtime dtype."""
    scene = QwenSceneTokenHead(8, 3, hidden_dim=16)
    segmentation = QwenSegmentationTokenHead(8, 6, hidden_dim=16)
    tokens = torch.randn(4, 8, dtype=torch.float16)
    assert scene(tokens).shape == (1, 3)
    assert segmentation(tokens, (2, 2), (7, 5)).shape == (1, 6, 7, 5)


def test_qwen_scene_head_checkpoint_round_trip(tmp_path: Path) -> None:
    """Route-A checkpoints preserve task and class-map identity."""
    path = tmp_path / "scene.pth"
    head = QwenSceneTokenHead(8, 3, hidden_dim=16)
    save_qwen_head_checkpoint(
        path,
        head,
        class_names=("a", "b", "c"),
        label_map_id="test-map",
    )
    restored, metadata = load_qwen_head_checkpoint(path, task="scene")
    assert isinstance(restored, QwenSceneTokenHead)
    assert metadata["label_map_id"] == "test-map"


def test_qwen_head_only_training_loops(tmp_path: Path) -> None:
    """Both Route-A tasks can optimize heads against manifest records."""
    image_path = tmp_path / "image.png"
    mask_path = tmp_path / "mask.png"
    Image.new("RGB", (4, 4), color=(10, 20, 30)).save(image_path)
    mask = np.zeros((4, 4, 3), dtype=np.uint8)
    mask[:, :] = (255, 255, 255)
    Image.fromarray(mask).save(mask_path)
    encoder = _FakeVisionEncoder()

    scene = QwenSceneTokenHead(8, 2, hidden_dim=16)
    scene_optimizer = torch.optim.SGD(scene.parameters(), lr=0.01)
    scene_metrics = run_qwen_scene_epoch(
        scene,
        encoder,  # type: ignore[arg-type]
        [{"image": image_path.name, "class_index": 0}],
        tmp_path,
        device=torch.device("cpu"),
        optimizer=scene_optimizer,
    )
    assert set(scene_metrics) == {
        "loss", "accuracy", "top5_accuracy", "macro_f1",
        "confusion_matrix", "samples",
    }

    segmentation = QwenSegmentationTokenHead(8, 6, hidden_dim=16)
    segmentation_optimizer = torch.optim.SGD(segmentation.parameters(), lr=0.01)
    segmentation_metrics = run_qwen_segmentation_epoch(
        segmentation,
        encoder,  # type: ignore[arg-type]
        [{
            "image": image_path.name,
            "mask": mask_path.name,
            "mask_source": "processed_original",
        }],
        tmp_path,
        tmp_path,
        device=torch.device("cpu"),
        optimizer=segmentation_optimizer,
    )
    assert 0.0 <= segmentation_metrics["miou"] <= 1.0
    assert len(segmentation_metrics["per_class_iou"]) == 6
