import json
from pathlib import Path

import pytest

from modules.image_captioning.src.data import (
    load_caption_annotations,
    prepare_caption_conversations,
    write_jsonl,
)


FIXTURES = Path(__file__).parent / "fixtures"


def copy_scene(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((FIXTURES / "scene.ppm").read_bytes())
    return target


def test_prepare_conversations_filters_vrsbench_caption_turns(tmp_path):
    data_root = tmp_path / "vrsbench"
    image = copy_scene(data_root / "Images_train" / "Images_train" / "scene.ppm")
    (data_root / "VRSBench_train.json").write_text(
        json.dumps([
            {
                "id": "Final_Data/v1.2",
                "image": "scene.ppm",
                "conversations": [
                    {
                        "from": "human",
                        "value": "<image>\n[caption] Could you describe this image?",
                    },
                    {
                        "from": "gpt",
                        "value": "A remote sensing scene with roads and buildings.",
                    },
                    {
                        "from": "human",
                        "value": "<image>\n[vqa] How many roads are visible?",
                    },
                    {"from": "gpt", "value": "2"},
                ],
            }
        ]),
        encoding="utf-8",
    )

    records = prepare_caption_conversations(data_root, language="en")

    assert len(records) == 1
    assert records[0]["caption"] == "A remote sensing scene with roads and buildings."
    assert records[0]["caption_index"] == 0
    assert records[0]["source_dataset"] == "VRSBench"
    assert records[0]["images"] == [str(image.resolve())]
    assert "<image>" not in records[0]["messages"][0]["content"]


def test_prepare_conversations_accepts_eval_caption_format(tmp_path):
    data_root = tmp_path / "vrsbench"
    image = copy_scene(data_root / "Images_val" / "eval_scene.ppm")
    (data_root / "VRSBench_EVAL_Cap.json").write_text(
        json.dumps([
            {
                "image_id": "eval_scene.ppm",
                "ground_truth": "The image shows an airport apron.",
                "question": "Describe the image in detail",
                "question_id": 7,
                "type": "caption",
            }
        ]),
        encoding="utf-8",
    )

    records = prepare_caption_conversations(
        data_root,
        "VRSBench_EVAL_Cap.json",
        language="en",
    )

    assert len(records) == 1
    assert records[0]["id"] == "7"
    assert records[0]["caption"] == "The image shows an airport apron."
    assert records[0]["images"] == [str(image.resolve())]


def test_prepare_conversations_expands_multiple_caption_fields(tmp_path):
    data_root = tmp_path / "custom"
    image = copy_scene(data_root / "Images" / "scene.ppm")
    (data_root / "annotations.json").write_text(
        json.dumps([
            {
                "id": "multi",
                "image": "Images/scene.ppm",
                "captions": ["first caption", "second caption"],
            }
        ]),
        encoding="utf-8",
    )

    records = prepare_caption_conversations(data_root, "annotations.json")

    assert [record["caption"] for record in records] == [
        "first caption",
        "second caption",
    ]
    assert [record["caption_index"] for record in records] == [0, 1]
    assert records[0]["images"] == [str(image.resolve())]


def test_load_caption_annotations_raises_for_missing_caption_records(tmp_path):
    data_root = tmp_path / "empty"
    data_root.mkdir()
    (data_root / "annotations.json").write_text("[]", encoding="utf-8")

    with pytest.raises(ValueError, match="no caption annotations"):
        load_caption_annotations(data_root, "annotations.json")


def test_write_jsonl_returns_row_count(tmp_path):
    output = tmp_path / "prepared" / "captions.jsonl"

    count = write_jsonl([{"id": "a"}, {"id": "b"}], output)

    assert count == 2
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert rows == [{"id": "a"}, {"id": "b"}]
