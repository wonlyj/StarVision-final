import base64
from io import BytesIO
from pathlib import Path

from PIL import Image

from modules.change_detection.src.module import ChangeDetectionModule


FIXTURES = Path(__file__).parent / "fixtures"


def changed_pair() -> tuple[str, str]:
    return str(FIXTURES / "before.ppm"), str(FIXTURES / "after.ppm")


def build_module() -> ChangeDetectionModule:
    return ChangeDetectionModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "input_size": [32, 32],
        "confidence_threshold": 0.2,
    })


def test_mock_detection_outputs_schema_fields_deterministically():
    image_t1, image_t2 = changed_pair()
    module = build_module()

    first = module({"image_t1": image_t1, "image_t2": image_t2})
    second = module({"image_t1": image_t1, "image_t2": image_t2})

    assert first["status"] == "success"
    assert first["module"] == "change_detection"
    assert first["change_mask_data"]["mask_array_shape"] == [32, 32]
    assert first["change_mask_data"]["mask_base64"]
    assert [item["name"] for item in first["change_mask_data"]["classes"]] == [
        "background",
        "change",
    ]
    assert first["changed_objects"] == []
    assert first["change_mask_data"] == second["change_mask_data"]
    assert first["changed_objects"] == second["changed_objects"]
    assert 0.0 <= first["estimated_miou"] <= 1.0


def test_change_mask_png_uses_visible_binary_intensity():
    """Changed pixels must be visible instead of encoded as near-black 1."""
    image_t1, image_t2 = changed_pair()

    result = build_module()({
        "image_t1": image_t1,
        "image_t2": image_t2,
    })

    encoded = result["change_mask_data"]["mask_base64"]
    with Image.open(BytesIO(base64.b64decode(encoded))) as image:
        assert image.mode == "L"
        assert image.getextrema() == (0, 255)


def test_return_mask_image_false_omits_base64_mask():
    image_t1, image_t2 = changed_pair()
    module = build_module()

    result = module({
        "image_t1": image_t1,
        "image_t2": image_t2,
        "return_mask_image": False,
    })

    assert result["status"] == "success"
    assert "mask_base64" not in result["change_mask_data"]


def test_schema_extra_fields_are_rejected():
    image_t1, image_t2 = changed_pair()
    module = build_module()

    result = module({
        "image_t1": image_t1,
        "image_t2": image_t2,
        "_change_detection_result": {},
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "Unexpected input field" in result["error"]


def test_production_missing_checkpoint_fails_on_inference():
    image_t1, image_t2 = changed_pair()
    module = ChangeDetectionModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "checkpoint": str(FIXTURES / "missing.pth"),
        "input_size": [32, 32],
    })

    result = module({"image_t1": image_t1, "image_t2": image_t2})

    assert result["status"] == "error"
    assert result["error_type"] == "FileNotFoundError"
    assert "change detection checkpoint not found" in result["error"]
