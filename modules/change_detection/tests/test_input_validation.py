from pathlib import Path

import pytest

from modules.change_detection.src.module import ChangeDetectionModule


FIXTURES = Path(__file__).parent / "fixtures"
EXISTING_IMAGE = str(FIXTURES / "before.ppm")


def build_module() -> ChangeDetectionModule:
    return ChangeDetectionModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "input_size": [16, 16],
    })


def test_missing_required_field_raises_before_pipeline():
    module = build_module()

    with pytest.raises(ValueError, match="Missing required input"):
        module({})


def test_invalid_threshold_returns_standard_error():
    module = build_module()

    result = module({
        "image_t1": EXISTING_IMAGE,
        "image_t2": EXISTING_IMAGE,
        "confidence_threshold": 1.5,
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "confidence_threshold" in result["error"]


def test_missing_image_path_returns_standard_error():
    image_t1 = str(FIXTURES / "missing-before.ppm")
    module = build_module()

    result = module({"image_t1": image_t1, "image_t2": EXISTING_IMAGE})

    assert result["status"] == "error"
    assert result["error_type"] == "FileNotFoundError"
    assert "image_t1" in result["error"]
