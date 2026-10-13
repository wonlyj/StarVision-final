from pathlib import Path

import pytest

from modules.image_captioning.src.module import ImageCaptioningModule


FIXTURES = Path(__file__).parent / "fixtures"
SCENE = str(FIXTURES / "scene.ppm")


def build_mock_module() -> ImageCaptioningModule:
    return ImageCaptioningModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
    })


def test_missing_required_image_returns_standard_error():
    with pytest.raises(ValueError, match="Missing required input"):
        build_mock_module()({})


def test_invalid_language_is_rejected():
    result = build_mock_module()({"image": SCENE, "language": "fr"})

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "language" in result["error"]


def test_invalid_style_is_rejected():
    result = build_mock_module()({"image": SCENE, "style": "narrative"})

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "style" in result["error"]


def test_missing_image_file_is_reported():
    result = build_mock_module()({"image": str(FIXTURES / "missing.ppm")})

    assert result["status"] == "error"
    assert result["error_type"] == "FileNotFoundError"
    assert "image not found" in result["error"]


def test_defaults_are_applied_when_optional_fields_are_absent():
    result = build_mock_module()({"image": SCENE})

    assert result["status"] == "success"
    assert result["language"] == "zh"
    assert result["style"] == "detailed"
