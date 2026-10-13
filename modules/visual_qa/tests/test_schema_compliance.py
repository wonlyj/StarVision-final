import json
import re
from pathlib import Path

import jsonschema

from modules.visual_qa.src.module import VisualQAModule


PROJECT_ROOT = Path(__file__).resolve().parents[3]
SCHEMA_DOC = PROJECT_ROOT / "docs" / "schemas" / "visual-qa.md"


def test_input_schema_is_valid_json_schema():
    jsonschema.Draft7Validator.check_schema(VisualQAModule.input_schema)


def test_output_schema_is_valid_json_schema():
    jsonschema.Draft7Validator.check_schema(VisualQAModule.output_schema)


def test_input_schema_matches_canonical_document():
    canonical_input, _ = _canonical_schemas()

    assert VisualQAModule.input_schema == canonical_input


def test_output_schema_matches_canonical_document():
    _, canonical_output = _canonical_schemas()

    assert VisualQAModule.output_schema == canonical_output


def _canonical_schemas():
    text = SCHEMA_DOC.read_text(encoding="utf-8")
    blocks = re.findall(
        r"```json\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    assert len(blocks) >= 2
    return json.loads(blocks[0]), json.loads(blocks[1])
