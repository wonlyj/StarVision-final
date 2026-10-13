import json
import re
from pathlib import Path

from jsonschema import Draft7Validator

from modules.change_captioning.src.module import ChangeCaptioningModule


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DOC = PROJECT_ROOT / "docs" / "schemas" / "change-captioning.md"


def canonical_schemas() -> tuple[dict, dict]:
    text = SCHEMA_DOC.read_text(encoding="utf-8")
    blocks = re.findall(
        r"```json\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert len(blocks) >= 2
    return json.loads(blocks[0]), json.loads(blocks[1])


def test_input_schema_matches_canonical_document():
    expected_input, _ = canonical_schemas()

    assert ChangeCaptioningModule.input_schema == expected_input
    Draft7Validator.check_schema(ChangeCaptioningModule.input_schema)


def test_output_schema_matches_canonical_document():
    _, expected_output = canonical_schemas()

    assert ChangeCaptioningModule.output_schema == expected_output
    Draft7Validator.check_schema(ChangeCaptioningModule.output_schema)
