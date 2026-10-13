"""Object-counting module behavior tests."""

from pathlib import Path
import base64
import io

import pytest
import torch
from jsonschema import ValidationError
from PIL import Image

from modules.base_module import BaseModule
from modules.object_counting.src.model import TinyObjectDetector
from modules.object_counting.src.module import ObjectCountingModule


@pytest.fixture
def sample_image(tmp_path: Path) -> Path:
    path = tmp_path / "scene.png"
    Image.new("RGB", (80, 60), color=(32, 64, 96)).save(path)
    return path


@pytest.fixture
def module() -> ObjectCountingModule:
    return ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
        "input_size": [64, 64],
        "min_confidence": 0.3,
    })


def test_module_contract(module: ObjectCountingModule) -> None:
    assert isinstance(module, BaseModule)
    assert module.module_name == "object_counting"
    assert module.version == "0.3.0"
    assert "__call__" not in ObjectCountingModule.__dict__


def test_mock_pipeline_is_deterministic(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    inputs = {
        "image": str(sample_image),
        "object_type": "ship",
    }
    first = module(inputs)
    second = module(inputs)

    assert first["status"] == "success"
    assert first["count"] == 3
    assert first["object_type"] == "ship"
    assert first["counting_mode"] == "overall"
    assert first["detection_details"] == second["detection_details"]
    assert first["confidence"] == second["confidence"]
    annotated = Image.open(io.BytesIO(base64.b64decode(
        first["annotated_image_base64"]
    )))
    assert annotated.mode == "RGB"
    assert annotated.size == (80, 60)
    assert annotated.getpixel((6, 7)) != (32, 64, 96)


def test_chinese_object_type_uses_canonical_detector_label(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    result = module({
        "image": str(sample_image),
        "object_type": "车辆",
    })

    assert result["status"] == "success"
    assert result["object_type"] == "vehicle"


def test_regional_counting_filters_by_box_center(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    result = module({
        "image": str(sample_image),
        "object_type": "vehicle",
        "region": "图像左侧",
        "counting_mode": "regional",
    })

    assert result["status"] == "success"
    assert result["count"] == 2
    assert result["counting_mode"] == "regional"


def test_regional_counting_accepts_normalized_region_bbox(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    result = module({
        "image": str(sample_image),
        "object_type": "vehicle",
        "region_bbox": [0.0, 0.0, 0.60, 0.50],
        "counting_mode": "regional",
    })

    assert result["status"] == "success"
    assert result["count"] == 2
    assert result["applied_region_bbox"] == [0.0, 0.0, 0.60, 0.50]


def test_region_bbox_without_mode_normalizes_to_regional(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    result = module({
        "image": str(sample_image),
        "object_type": "vehicle",
        "region_bbox": [0.0, 0.0, 0.60, 0.50],
    })

    assert result["status"] == "success"
    assert result["counting_mode"] == "regional"
    assert result["count"] == 2


def test_region_bbox_rejects_non_finite_coordinate(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    result = module({
        "image": str(sample_image),
        "object_type": "vehicle",
        "region_bbox": [0.0, 0.0, float("nan"), 1.0],
    })

    assert result["status"] == "error"
    assert "finite" in result["error"]


def test_region_bbox_rejects_explicit_non_regional_mode(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    result = module({
        "image": str(sample_image),
        "object_type": "vehicle",
        "region_bbox": [0.0, 0.0, 0.60, 0.50],
        "counting_mode": "overall",
    })

    assert result["status"] == "error"
    assert "requires counting_mode='regional'" in result["error"]


@pytest.mark.parametrize(
    "invalid_bbox",
    ["0011", [0.0, 0.0, True, 1.0], [0.0, 0.0, 1.0]],
)
def test_preprocess_rejects_non_numeric_bbox_shape(
    module: ObjectCountingModule,
    sample_image: Path,
    invalid_bbox: object,
) -> None:
    with pytest.raises(ValidationError):
        module.preprocess({
            "image": str(sample_image),
            "object_type": "vehicle",
            "region_bbox": invalid_bbox,
        })


def test_with_reasoning_mode_preserves_contract(
    module: ObjectCountingModule,
    sample_image: Path,
) -> None:
    result = module({
        "image": str(sample_image),
        "object_type": "building",
        "counting_mode": "with_reasoning",
    })

    assert result["status"] == "success"
    assert result["count"] == 3
    assert result["counting_mode"] == "with_reasoning"


def test_color_attribute_filters_detected_instances(tmp_path: Path) -> None:
    image_path = tmp_path / "colored-vehicles.png"
    image = Image.new("RGB", (100, 100), color=(25, 25, 25))
    pixels = image.load()
    for left, top, right, bottom, color in (
        (8, 12, 22, 28, (220, 30, 30)),
        (38, 18, 56, 38, (30, 60, 220)),
        (68, 58, 86, 82, (220, 30, 30)),
    ):
        for y in range(top, bottom):
            for x in range(left, right):
                pixels[x, y] = color
    image.save(image_path)
    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
        "input_size": [64, 64],
        "min_confidence": 0.3,
    })

    result = module({
        "image": str(image_path),
        "object_type": "vehicle",
        "attribute_filters": {"color": "red"},
    })

    assert result["status"] == "success"
    assert result["count"] == 2
    assert result["applied_attribute_filters"] == {"color": "red"}
    assert len(result["detection_details"]) == 2
    assert result["color_filter_summary"] == {
        "requested_color": "red",
        "candidate_count": 3,
        "matched_count": 2,
        "score_threshold": 0.35,
    }
    assert all(
        0.0 <= detection["color_confidence"] <= 1.0
        and 0.0 <= detection["combined_confidence"] <= 1.0
        for detection in result["detection_details"]
    )


def test_production_mode_requires_checkpoint(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="checkpoint not found"):
        ObjectCountingModule({
            "device": "cpu",
            "precision": "fp32",
            "mock_mode": False,
            "checkpoint": str(tmp_path / "missing.pth"),
        })


def test_explicit_checkpoint_runs_production_chain(
    tmp_path: Path,
    sample_image: Path,
) -> None:
    checkpoint = tmp_path / "detector.pth"
    trained_shape = TinyObjectDetector(["ship"], width=8)
    torch.save({
        "state_dict": trained_shape.state_dict(),
        "class_names": ["ship"],
        "model_config": {"width": 8},
    }, checkpoint)

    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "input_size": [32, 32],
        "min_confidence": 0.0,
        "max_detections": 5,
    })
    result = module({
        "image": str(sample_image),
        "object_type": "ship",
    })

    assert result["status"] == "success"
    assert result["object_type"] == "ship"
    assert 0 <= result["count"] <= 5


def test_large_image_uses_tiled_inference_through_module_contract(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "large-scene.png"
    Image.new("RGB", (112, 96), color=(32, 64, 96)).save(image_path)
    checkpoint = tmp_path / "detector.pth"
    trained_shape = TinyObjectDetector(["vehicle"], width=8)
    torch.save({
        "state_dict": trained_shape.state_dict(),
        "class_names": ["vehicle"],
        "model_config": {"width": 8},
    }, checkpoint)
    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "input_size": [32, 32],
        "min_confidence": 0.99,
        "large_image_threshold": 64,
        "tile_size": 64,
        "tile_overlap": 0.25,
        "max_tiles": 16,
    })

    result = module({
        "image": str(image_path),
        "object_type": "vehicle",
    })

    assert result["status"] == "success"
    assert result["inference_strategy"] == "tiled"
    assert result["processed_tiles"] == 4
    assert result["count"] == 0
    rendered = Image.open(io.BytesIO(base64.b64decode(
        result["annotated_image_base64"]
    )))
    assert rendered.size == (112, 96)


def test_large_image_tiles_only_explicit_region_bbox(tmp_path: Path) -> None:
    image_path = tmp_path / "large-region-scene.png"
    Image.new("RGB", (112, 96), color=(32, 64, 96)).save(image_path)
    checkpoint = tmp_path / "detector.pth"
    trained_shape = TinyObjectDetector(["vehicle"], width=8)
    torch.save({
        "state_dict": trained_shape.state_dict(),
        "class_names": ["vehicle"],
        "model_config": {"width": 8},
    }, checkpoint)
    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": False,
        "checkpoint": str(checkpoint),
        "input_size": [32, 32],
        "min_confidence": 0.99,
        "large_image_threshold": 64,
        "tile_size": 64,
        "tile_overlap": 0.25,
        "max_tiles": 16,
    })

    result = module({
        "image": str(image_path),
        "object_type": "vehicle",
        "counting_mode": "regional",
        "region_bbox": [0.5, 0.5, 1.0, 1.0],
    })

    assert result["status"] == "success"
    assert result["inference_strategy"] == "tiled"
    assert result["processed_tiles"] == 1


def test_detector_stays_below_parameter_target() -> None:
    model = TinyObjectDetector()
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    assert parameter_count < 5_000_000


def test_per_class_confidence_threshold_uses_normalized_alias() -> None:
    module = ObjectCountingModule({
        "mock_mode": True,
        "min_confidence": 0.3,
        "class_confidence_thresholds": {"airplane": 0.45},
    })

    assert module._confidence_threshold("aircraft") == 0.45
    assert module._confidence_threshold("ship") == 0.3
