"""Canonical Schema compliance tests for object counting."""

from pathlib import Path
import json
import re

from jsonschema import Draft7Validator
from PIL import Image

from modules.object_counting.src.module import ObjectCountingModule


def _canonical_schemas() -> tuple[dict, dict]:
    schema_path = (
        Path(__file__).resolve().parents[3]
        / "docs"
        / "schemas"
        / "object-counting.md"
    )
    blocks = re.findall(
        r"```json\s*(.*?)\s*```",
        schema_path.read_text(encoding="utf-8"),
        flags=re.DOTALL | re.IGNORECASE,
    )
    return json.loads(blocks[0]), json.loads(blocks[1])


def test_schemas_are_valid_draft7() -> None:
    Draft7Validator.check_schema(ObjectCountingModule.input_schema)
    Draft7Validator.check_schema(ObjectCountingModule.output_schema)


def test_schemas_match_canonical_document() -> None:
    canonical_input, canonical_output = _canonical_schemas()
    assert ObjectCountingModule.input_schema == canonical_input
    assert ObjectCountingModule.output_schema == canonical_output


def test_success_output_matches_schema(tmp_path: Path) -> None:
    image_path = tmp_path / "scene.png"
    Image.new("RGB", (48, 48), color="black").save(image_path)
    module = ObjectCountingModule({
        "device": "cpu",
        "precision": "fp32",
        "mock_mode": True,
        "input_size": [32, 32],
    })

    result = module({
        "image": str(image_path),
        "object_type": "aircraft",
    })

    Draft7Validator(module.output_schema).validate(result)
