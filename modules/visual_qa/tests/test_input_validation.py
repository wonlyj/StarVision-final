from pathlib import Path

import pytest

from modules.visual_qa.src.module import VisualQAModule


FIXTURES = Path(__file__).parent / "fixtures"
SCENE = str(FIXTURES / "scene.png")


def build_module() -> VisualQAModule:
    return VisualQAModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
    })


def test_missing_required_field_raises_before_pipeline():
    module = build_module()

    with pytest.raises(ValueError, match="Missing required input"):
        module({})


def test_invalid_language_returns_standard_error():
    module = build_module()

    result = module({
        "image": SCENE,
        "question": "What scene is this?",
        "language": "fr",
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "language" in result["error"]


def test_invalid_question_type_returns_standard_error():
    module = build_module()

    result = module({
        "image": SCENE,
        "question": "What scene is this?",
        "question_type": "invalid",
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "question_type" in result["error"]


def test_empty_question_returns_standard_error():
    module = build_module()

    result = module({"image": SCENE, "question": "   "})

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "question" in result["error"]


def test_missing_image_path_returns_standard_error():
    module = build_module()

    result = module({
        "image": str(FIXTURES / "missing.png"),
        "question": "What scene is this?",
    })

    assert result["status"] == "error"
    assert result["error_type"] == "FileNotFoundError"
    assert "image" in result["error"]
