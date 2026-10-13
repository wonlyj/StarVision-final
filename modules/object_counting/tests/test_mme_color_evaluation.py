"""Color-conditioned MME count evaluation behavior."""

from pathlib import Path
from typing import Any, Dict

from PIL import Image

from modules.object_counting.scripts.evaluate_mme_color import (
    evaluate_color_conditioned_samples,
    parse_mme_color_count_sample,
)


def _red_car_question(image: str = "remote_sensing/a.png") -> Dict[str, Any]:
    return {
        "Question_id": "perception/remote_sensing/count/1",
        "Subtask": "remote_sensing",
        "Category": "count",
        "Image": image,
        "Text": "How many red cars are visible?",
        "Answer choices": ["(A) 1", "(B) 2", "(C) 3"],
        "Ground truth": "B",
    }


def test_parse_mme_color_count_sample_preserves_color_condition() -> None:
    parsed = parse_mme_color_count_sample(_red_car_question())

    assert parsed is not None
    assert parsed["object_type"] == "vehicle"
    assert parsed["attribute_filters"] == {"color": "red"}


def test_parse_mme_color_scopes_color_to_counted_target() -> None:
    sample = _red_car_question()
    sample["Text"] = (
        "How many black cars are visible in this red-toned satellite image?"
    )

    parsed = parse_mme_color_count_sample(sample)

    assert parsed is not None
    assert parsed["object_type"] == "vehicle"
    assert parsed["attribute_filters"] == {"color": "black"}


def test_parse_mme_color_rejects_reference_color_and_unsupported_target() -> None:
    sample = _red_car_question()
    sample["Text"] = (
        "How many circles are there next to the red boat on the left side?"
    )

    assert parse_mme_color_count_sample(sample) is None


def test_parse_mme_color_rejects_negated_color_filter() -> None:
    sample = _red_car_question()
    sample["Text"] = (
        "How many non-white cars are parked below the main road?"
    )

    assert parse_mme_color_count_sample(sample) is None


def test_parse_mme_color_rejects_reference_grounding_question() -> None:
    sample = _red_car_question()
    sample["Text"] = (
        "How many red cars are in the park below the white square roof building "
        "in the bottom right area?"
    )

    assert parse_mme_color_count_sample(sample) is None

    sample["Text"] = "How many ships next to the red board are there?"
    assert parse_mme_color_count_sample(sample) is None

    for question in (
        "How many gray buildings are on the left side of the parking lot?",
        "How many red cars are under the white roof?",
        "How many white ships are beside the gray dock?",
        "How many blue vehicles are inside the fenced area?",
        "How many red cars are on the lower right side of the road?",
    ):
        sample["Text"] = question
        assert parse_mme_color_count_sample(sample) is None


def test_color_evaluation_passes_attribute_filter_to_module(tmp_path: Path) -> None:
    image = tmp_path / "remote_sensing" / "a.png"
    image.parent.mkdir()
    Image.new("RGB", (16, 16), color=(200, 0, 0)).save(image)
    received: list[Dict[str, Any]] = []

    def fake_module(inputs: Dict[str, Any]) -> Dict[str, Any]:
        received.append(inputs)
        return {
            "status": "success",
            "count": 2,
            "inference_strategy": "tiled",
            "processed_tiles": 4,
            "color_filter_summary": {
                "candidate_count": 3,
                "matched_count": 2,
                "score_threshold": 0.35,
            },
        }

    result = evaluate_color_conditioned_samples(
        [_red_car_question()],
        dataset_root=tmp_path,
        module=fake_module,
    )

    assert received == [{
        "image": str(image),
        "object_type": "vehicle",
        "attribute_filters": {"color": "red"},
    }]
    assert result["evaluated"] == 1
    assert result["multiple_choice_accuracy"] == 1.0
    assert result["samples"] == [{
        "question_id": "perception/remote_sensing/count/1",
        "image": "remote_sensing/a.png",
        "object_type": "vehicle",
        "color": "red",
        "region_bbox": None,
        "target_count": 2,
        "predicted_count": 2,
        "absolute_error": 0,
        "multiple_choice_correct": True,
        "inference_strategy": "tiled",
        "processed_tiles": 4,
        "detector_candidates": 3,
        "color_matches": 2,
        "color_score_threshold": 0.35,
    }]
