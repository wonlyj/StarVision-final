"""Visual-grounding module behavior tests."""

from pathlib import Path
import base64
import io

import pytest
import torch
from PIL import Image

from modules.base_module import BaseModule
from modules.visual_grounding.src.model import GroundingHead
from modules.visual_grounding.src.module import VisualGroundingModule


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    path = tmp_path / "scene.png"
    Image.new("RGB", (96, 64), color=(48, 72, 96)).save(path)
    return path


@pytest.fixture
def module() -> VisualGroundingModule:
    return VisualGroundingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
    })


def test_module_contract(module: VisualGroundingModule) -> None:
    assert isinstance(module, BaseModule)
    assert module.module_name == "visual_grounding"
    assert module.version == "0.3.0"
    assert "__call__" not in VisualGroundingModule.__dict__


def test_mock_pipeline_is_deterministic(
    module: VisualGroundingModule,
    sample_image: Path,
) -> None:
    inputs = {
        "image": str(sample_image),
        "referring_expression": "The bridge on the left",
    }
    first = module(inputs)
    second = module(inputs)

    assert first["status"] == "success"
    assert first["bbox"] == second["bbox"]
    assert first["iou_confidence"] == second["iou_confidence"]
    assert first["bbox_type"] == "horizontal"
    assert 0 <= first["bbox"][0] < first["bbox"][2] <= 1
    assert 0 <= first["bbox"][1] < first["bbox"][3] <= 1
    assert first["referring_expression"] == inputs["referring_expression"]
    annotated = Image.open(io.BytesIO(base64.b64decode(
        first["annotated_image_base64"]
    )))
    assert annotated.mode == "RGB"
    assert annotated.size == (96, 64)


@pytest.mark.parametrize(
    "chinese",
    (
        "图像右侧的篮球场",
        "定位出图像右侧的篮球场",
    ),
)
def test_chinese_coarse_expression_matches_vrsbench_english_expression(
    module: VisualGroundingModule,
    sample_image: Path,
    chinese: str,
) -> None:
    """Chinese spatial wording must enter the English-trained model equally."""
    english = (
        "The basketball court located on the right-hand side of the image."
    )

    chinese_result = module({
        "image": str(sample_image),
        "referring_expression": chinese,
    })
    english_result = module({
        "image": str(sample_image),
        "referring_expression": english,
    })

    assert chinese_result["status"] == "success"
    assert english_result["status"] == "success"
    assert chinese_result["bbox"] == english_result["bbox"]
    assert chinese_result["referring_expression"] == chinese


def test_oriented_mode_includes_angle(
    sample_image: Path,
) -> None:
    module = VisualGroundingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
        "bbox_type": "oriented",
    })
    result = module({
        "image": str(sample_image),
        "referring_expression": "中央的飞机",
    })

    assert result["status"] == "success"
    assert result["bbox_type"] == "oriented"
    assert result["angle"] == 0.0


def test_production_mode_requires_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        VisualGroundingModule({
            "device": "cpu",
            "precision": "fp32",
            "mock_mode": False,
            "checkpoint": str(tmp_path / "missing.pth"),
        })


def test_explicit_checkpoint_runs_with_mocked_shared_encoder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    sample_image: Path,
) -> None:
    class FakeSharedEncoder:
        def __init__(self, config):
            self.config = config

        def encode(self, image_path):
            assert image_path == str(sample_image)
            return {
                "features": torch.ones(4, 8),
                "grid_size": (2, 2),
                "original_size": (96, 64),
                "feature_dim": 8,
            }

    monkeypatch.setattr(
        "modules.visual_grounding.src.module.SharedVisionEncoder",
        FakeSharedEncoder,
    )
    checkpoint = tmp_path / "grounding.pth"
    model = GroundingHead(
        visual_feature_dim=8,
        hidden_dim=16,
        text_vocabulary_size=128,
        max_text_tokens=8,
    )
    torch.save({
        "state_dict": model.state_dict(),
        "model_config": {
            "visual_feature_dim": 8,
            "hidden_dim": 16,
            "text_vocabulary_size": 128,
            "max_text_tokens": 8,
        },
    }, checkpoint)

    module = VisualGroundingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "vision_encoder": {"type": "mock-shared"},
    })
    result = module({
        "image": str(sample_image),
        "referring_expression": "the object in the center",
    })

    assert result["status"] == "success"
    assert len(result["bbox"]) == 4
    assert 0.0 <= result["iou_confidence"] <= 1.0


def test_grounding_head_stays_below_parameter_target() -> None:
    model = GroundingHead()
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    assert parameter_count < 20_000_000
