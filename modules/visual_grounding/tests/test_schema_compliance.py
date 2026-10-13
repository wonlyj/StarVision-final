"""Canonical Schema and geometry compliance tests."""

from pathlib import Path
import json
import re

from jsonschema import Draft7Validator
from PIL import Image

from modules.visual_grounding.src.module import VisualGroundingModule
from modules.visual_grounding.src.utils import (
    normalize_bbox,
    oriented_corners_to_horizontal,
)


def _canonical_schemas() -> tuple[dict, dict]:
    schema_path = (
        Path(__file__).resolve().parents[3]
        / "docs"
        / "schemas"
        / "visual-grounding.md"
    )
    blocks = re.findall(
        r"```json\s*(.*?)\s*```",
        schema_path.read_text(encoding="utf-8"),
        flags=re.DOTALL | re.IGNORECASE,
    )
    return json.loads(blocks[0]), json.loads(blocks[1])


def test_schemas_are_valid_draft7() -> None:
    Draft7Validator.check_schema(VisualGroundingModule.input_schema)
    Draft7Validator.check_schema(VisualGroundingModule.output_schema)


def test_schemas_match_canonical_document() -> None:
    canonical_input, canonical_output = _canonical_schemas()
    assert VisualGroundingModule.input_schema == canonical_input
    assert VisualGroundingModule.output_schema == canonical_output


def test_success_output_matches_schema(tmp_path: Path) -> None:
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (48, 48), color="black").save(image_path)
    module = VisualGroundingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
    })
    result = module({
        "image": str(image_path),
        "referring_expression": "the airport at the center",
    })

    Draft7Validator(module.output_schema).validate(result)


def test_vrsbench_oriented_box_is_clipped_to_valid_hbb() -> None:
    bbox = oriented_corners_to_horizontal([
        0.80,
        0.25,
        1.14,
        0.25,
        1.14,
        0.55,
        0.80,
        0.55,
    ])
    assert bbox == [0.8, 0.25, 1.0, 0.55]


def test_degenerate_bbox_is_rejected() -> None:
    try:
        normalize_bbox([0.4, 0.3, 0.4, 0.8])
    except ValueError as error:
        assert "positive area" in str(error)
    else:
        raise AssertionError("Expected degenerate bbox to be rejected")
