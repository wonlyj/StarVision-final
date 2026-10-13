"""MME-RealWorld stress parser tests."""

from modules.object_counting.scripts.evaluate_mme import parse_mme_count_sample


def test_parse_mme_remote_count_question() -> None:
    parsed = parse_mme_count_sample({
        "Question_id": "perception/remote_sensing/count/1",
        "Subtask": "remote_sensing",
        "Category": "count",
        "Image": "remote_sensing/a.png",
        "Text": "How many boats are in the top right area?",
        "Answer choices": ["(A) 1", "(B) Two", "(C) 3"],
        "Ground truth": "B",
    })

    assert parsed is not None
    assert parsed["object_type"] == "ship"
    assert parsed["region"] == "top right"
    assert parsed["target_count"] == 2
