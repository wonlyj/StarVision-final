"""Input validation tests for visual grounding."""

from pathlib import Path

import pytest
from PIL import Image

from modules.visual_grounding.src.module import VisualGroundingModule


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "scene.png"
    Image.new("RGB", (32, 32), color="white").save(path)
    return path


@pytest.fixture
def module() -> VisualGroundingModule:
    return VisualGroundingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
    })


def test_missing_required_field_uses_base_contract(
    module: VisualGroundingModule,
    image_path: Path,
) -> None:
    with pytest.raises(ValueError, match="Missing required input"):
        module({"image": str(image_path)})


@pytest.mark.parametrize(
    "inputs,error_type",
    [
        (
            {
                "image": "missing.png",
                "referring_expression": "ship",
            },
            "FileNotFoundError",
        ),
        (
            {
                "image": "placeholder.png",
                "referring_expression": "ship",
                "extra": True,
            },
            "ValidationError",
        ),
        (
            {
                "image": "placeholder.png",
                "referring_expression": "",
            },
            "ValueError",
        ),
    ],
)
def test_invalid_inputs_return_standard_error(
    module: VisualGroundingModule,
    image_path: Path,
    inputs: dict,
    error_type: str,
) -> None:
    values = dict(inputs)
    if values["image"] == "placeholder.png":
        values["image"] = str(image_path)
    result = module(values)

    assert result["status"] == "error"
    assert result["module"] == "visual_grounding"
    assert result["module_version"] == "0.3.0"
    assert result["error_type"] == error_type
    assert isinstance(result["inference_time_ms"], float)


def test_invalid_bbox_type_fails_during_postprocess(
    image_path: Path,
) -> None:
    module = VisualGroundingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
        "bbox_type": "polygon",
    })
    result = module({
        "image": str(image_path),
        "referring_expression": "ship",
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
