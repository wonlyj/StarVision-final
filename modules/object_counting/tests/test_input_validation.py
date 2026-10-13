"""Input validation tests for object counting."""

from pathlib import Path

import pytest
from PIL import Image

from modules.object_counting.src.module import ObjectCountingModule


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / "scene.png"
    Image.new("RGB", (32, 32), color="white").save(path)
    return path


@pytest.fixture
def module() -> ObjectCountingModule:
    return ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
        "input_size": 32,
    })


def test_missing_required_field_uses_base_contract(
    module: ObjectCountingModule,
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
                "object_type": "ship",
            },
            "FileNotFoundError",
        ),
        (
            {
                "image": "placeholder.png",
                "object_type": "ship",
                "counting_mode": "invalid",
            },
            "ValidationError",
        ),
        (
            {
                "image": "placeholder.png",
                "object_type": "ship",
                "extra": True,
            },
            "ValidationError",
        ),
    ],
)
def test_invalid_inputs_return_standard_error(
    module: ObjectCountingModule,
    image_path: Path,
    inputs: dict,
    error_type: str,
) -> None:
    values = dict(inputs)
    if values["image"] == "placeholder.png":
        values["image"] = str(image_path)
    result = module(values)

    assert result["status"] == "error"
    assert result["module"] == "object_counting"
    assert result["module_version"] == "0.3.0"
    assert result["error_type"] == error_type
    assert isinstance(result["inference_time_ms"], float)


def test_regional_mode_requires_region(
    module: ObjectCountingModule,
    image_path: Path,
) -> None:
    result = module({
        "image": str(image_path),
        "object_type": "ship",
        "counting_mode": "regional",
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "region or region_bbox is required" in result["error"]


def test_unknown_region_fails_explicitly(
    module: ObjectCountingModule,
    image_path: Path,
) -> None:
    result = module({
        "image": str(image_path),
        "object_type": "ship",
        "counting_mode": "regional",
        "region": "靠近大型白色建筑的区域",
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "Unsupported region expression" in result["error"]
