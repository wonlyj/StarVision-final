import json
import re
from pathlib import Path

from jsonschema import Draft7Validator

from modules.image_captioning.src.module import ImageCaptioningModule


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DOC = PROJECT_ROOT / "docs" / "schemas" / "image-captioning.md"


def _canonical_schemas():
    blocks = re.findall(
        r"```json\s*(.*?)\s*```",
        SCHEMA_DOC.read_text(encoding="utf-8"),
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert len(blocks) >= 2
    return json.loads(blocks[0]), json.loads(blocks[1])


def test_input_schema_matches_canonical_document():
    canonical_input, _ = _canonical_schemas()

    assert ImageCaptioningModule.input_schema == canonical_input


def test_output_schema_matches_canonical_document():
    _, canonical_output = _canonical_schemas()

    assert ImageCaptioningModule.output_schema == canonical_output


def test_schemas_are_valid_draft7_objects():
    Draft7Validator.check_schema(ImageCaptioningModule.input_schema)
    Draft7Validator.check_schema(ImageCaptioningModule.output_schema)
    assert ImageCaptioningModule.input_schema["type"] == "object"
    assert ImageCaptioningModule.output_schema["type"] == "object"
    assert ImageCaptioningModule.input_schema["additionalProperties"] is False
