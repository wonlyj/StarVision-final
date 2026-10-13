from pathlib import Path

import base64
import io

import torch
from PIL import Image

from modules.base_module import BaseModule
from modules.semantic_segmentation.src.model import (
    SemanticSegmentationModel,
    save_segmentation_checkpoint,
)
from modules.semantic_segmentation.src.module import SemanticSegmentationModule
from shared.eo_encoder import LightweightEOEncoder, save_encoder_checkpoint
from shared.qwen_eo_heads import QwenSegmentationTokenHead, save_qwen_head_checkpoint


def test_segmentation_default_deployment_paths_are_module_local() -> None:
    assert SemanticSegmentationModule.weight_files == {
        "encoder": "modules/semantic_segmentation/weights/eo_encoder.pth",
        "head": "modules/semantic_segmentation/weights/segmenter_head.pth",
        "qwen_head": "modules/semantic_segmentation/weights/qwen_segmenter_head.pth",
    }


def test_segmentation_mock_returns_lossless_original_size_mask(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (37, 29), color=(20, 40, 80)).save(image)
    module = SemanticSegmentationModule({"mock_mode": True, "device": "cpu"})

    result = module({"image": str(image)})

    assert isinstance(module, BaseModule)
    assert "__call__" not in SemanticSegmentationModule.__dict__
    assert result["status"] == "success"
    assert result["mask_width"] == 37
    assert result["mask_height"] == 29
    mask = Image.open(io.BytesIO(base64.b64decode(result["mask_png_base64"])))
    assert mask.size == (37, 29)
    assert mask.mode == "L"
    assert sum(item["pixel_count"] for item in result["classes"]) == 37 * 29

    preview = Image.open(io.BytesIO(base64.b64decode(
        result["preview_png_base64"]
    )))
    overlay = Image.open(io.BytesIO(base64.b64decode(
        result["overlay_png_base64"]
    )))
    assert preview.mode == "RGB"
    assert overlay.mode == "RGB"
    assert preview.size == (37, 29)
    assert overlay.size == (37, 29)
    assert max(high - low for low, high in preview.getextrema()) >= 128


def test_segmentation_production_checkpoint_runs_tiled_inference(tmp_path: Path) -> None:
    encoder = LightweightEOEncoder(width=4)
    encoder_path = tmp_path / "eo_encoder.pth"
    save_encoder_checkpoint(encoder_path, encoder, preprocessing_id="test-v1")
    model = SemanticSegmentationModel(encoder, num_classes=6, decoder_channels=8)
    head_path = tmp_path / "segmenter_head.pth"
    save_segmentation_checkpoint(head_path, model, encoder_path)
    image = tmp_path / "scene.png"
    Image.new("RGB", (45, 35), color=(80, 40, 20)).save(image)

    module = SemanticSegmentationModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "encoder_checkpoint": str(encoder_path),
        "checkpoint": str(head_path),
        "tile_size": 24,
        "tile_stride": 16,
    })
    result = module({"image": str(image)})

    assert result["status"] == "success"
    assert (result["mask_width"], result["mask_height"]) == (45, 35)
    assert len(result["classes"]) == 6


def test_segmentation_qwen_route_restores_original_size(tmp_path: Path, monkeypatch) -> None:
    """Route A upsamples its coarse token logits to the exact input size."""
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (35, 27), color=(20, 40, 60)).save(image_path)
    head_path = tmp_path / "qwen_segmentation.pth"
    save_qwen_head_checkpoint(
        head_path,
        QwenSegmentationTokenHead(8, 6, hidden_dim=16),
        class_names=(
            "impervious_surface", "building", "low_vegetation",
            "tree", "car", "clutter_background",
        ),
        label_map_id="isprs-potsdam-6class-v1",
    )

    class FakeEncoder:
        """Return a deterministic 2x2 visual grid."""

        def __init__(self, config):
            assert config["shared_mllm"]["model_path"] == "fake-qwen"

        def encode(self, path):
            assert Path(path) == image_path
            return {"features": torch.ones(4, 8), "grid_size": (2, 2)}

    monkeypatch.setattr(
        "modules.semantic_segmentation.src.module.SharedVisionEncoder",
        FakeEncoder,
    )
    module = SemanticSegmentationModule({
        "mock_mode": False,
        "backend": "qwen_tokens",
        "qwen_checkpoint": str(head_path),
        "device": "cpu",
        "precision": "fp32",
        "vision_encoder": {"type": "shared_mllm"},
        "shared_mllm": {"model_path": "fake-qwen"},
    })
    result = module({"image": str(image_path)})
    assert result["status"] == "success"
    assert (result["mask_width"], result["mask_height"]) == (35, 27)
