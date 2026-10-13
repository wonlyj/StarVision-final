from pathlib import Path

import pytest
from PIL import Image

from modules.semantic_segmentation.src.module import SemanticSegmentationModule


def test_segmentation_missing_required_image_raises_before_pipeline() -> None:
    module = SemanticSegmentationModule({"mock_mode": True, "device": "cpu"})
    with pytest.raises(ValueError, match="Missing required input"):
        module({})


def test_segmentation_rejects_undeclared_input(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (16, 16)).save(image)
    module = SemanticSegmentationModule({"mock_mode": True, "device": "cpu"})
    result = module({"image": str(image), "unknown": True})
    assert result["status"] == "error"
    assert result["error_type"] == "ValidationError"


def test_segmentation_missing_weights_are_deferred_until_first_call(tmp_path: Path) -> None:
    image = tmp_path / "scene.png"
    Image.new("RGB", (16, 16)).save(image)
    module = SemanticSegmentationModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "encoder_checkpoint": str(tmp_path / "missing_encoder.pth"),
        "checkpoint": str(tmp_path / "missing_head.pth"),
    })
    result = module({"image": str(image)})
    assert result["status"] == "error"
    assert result["error_type"] == "FileNotFoundError"
