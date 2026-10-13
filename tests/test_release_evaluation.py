from __future__ import annotations

import json

import numpy as np
from PIL import Image
import pytest

from evaluation.evaluator import POTSDAM_COLOR_MAP, evaluate_task
from evaluation.inference import default_config
from evaluation.io import PROJECT_ROOT, load_jsonl, sha256_file, write_jsonl
from evaluation.metrics import (
    cider_d_score,
    classification_metrics,
    counting_metrics,
    grounding_metrics,
    horizontal_iou,
    segmentation_metrics,
    vqa_metrics,
)
from evaluation.run_task import parser as task_parser
from evaluation.benchmark_mllm import summarize_generation_efficiency
from evaluation.resources import ResourceSampler
from shared.vision_encoder import SharedVisionEncoder
from evaluation.xlrs_vqa import (
    EXPECTED_ABBREVIATIONS,
    normalize_choice,
    normalize_prediction_choice,
    official_prompt,
    prepare_references,
    repair_resume_predictions,
    score_vqa,
)


def _claim(task: str, manifest_path, sample_count: int, dataset: str) -> dict:
    metadata = {
        "dataset": dataset,
        "sample_count": sample_count,
        "manifest_sha256": sha256_file(manifest_path),
        "protocol": f"evaluation/protocols/{task}.yaml",
        "protocol_sha256": sha256_file(PROJECT_ROOT / "evaluation" / "protocols" / f"{task}.yaml"),
        "full_test_set": True,
        "data_complete": True,
        "mock_mode": False,
        "split": "test-fixture",
    }
    inventory = PROJECT_ROOT / "evaluation" / "artifact-inventory.json"
    if inventory.is_file():
        metadata["artifact_inventory_sha256"] = sha256_file(inventory)
    package = PROJECT_ROOT / "PACKAGE_MANIFEST.json"
    if package.is_file():
        metadata["package_manifest_sha256"] = sha256_file(package)
    return metadata


def test_segmentation_metrics_preserve_per_class_protocol() -> None:
    matrix = np.array([[8, 2], [1, 9]])
    result = segmentation_metrics(matrix, ["background", "change"])
    assert result["pixel_accuracy"] == 0.85
    assert set(result["per_class_iou"]) == {"background", "change"}
    assert result["per_class_precision"]["background"] == 8 / 9
    assert result["per_class_recall"]["change"] == 0.9
    assert result["confusion_matrix"] == [[8, 2], [1, 9]]


def test_grounding_reports_only_locked_accuracy_thresholds() -> None:
    ious = [horizontal_iou([0, 0, 1, 1], [0, 0, 1, 1]), 0.6, 0.2]
    result = grounding_metrics(ious)
    assert result["acc_at_0_5"] == 2 / 3
    assert result["acc_at_0_7"] == 1 / 3
    assert set(result) == {"acc_at_0_5", "acc_at_0_7"}


def test_vqa_exact_and_normalized_scores_stay_separate() -> None:
    result = vqa_metrics([("The Airport!", "the airport", "scene"), ("two", "three", "count")])
    assert result["exact_match"] == 0.0
    assert result["normalized_accuracy"] == 0.5
    assert result["normalized_accuracy_by_type"]["scene"] == 1.0


def test_counting_and_classification_metrics() -> None:
    assert counting_metrics([1, 3], [1, 1]) == {"exact_match_accuracy": 0.5, "mae": 1.0, "rmse": np.sqrt(2.0)}
    result = classification_metrics([0, 1, 0], [0, 1, 1], ["a", "b"])
    assert result["overall_accuracy"] == 2 / 3
    assert result["confusion_matrix"] == [[1, 0], [1, 1]]


def test_cider_d_is_high_for_exact_consensus_caption() -> None:
    rows = [
        ("1", ["a small red building", "a small red building"], "a small red building"),
        ("2", ["two ships beside harbor", "two ships beside harbor"], "two ships beside harbor"),
    ]
    assert cider_d_score(rows) > 9.0


def test_change_detection_requires_complete_three_class_manifest(tmp_path) -> None:
    target = np.array([[0, 1], [2, 2]], dtype=np.uint8)
    Image.fromarray(target).save(tmp_path / "target.png")
    Image.fromarray(target).save(tmp_path / "prediction.png")
    manifest_path = tmp_path / "manifest.jsonl"
    prediction_path = tmp_path / "predictions.jsonl"
    manifest = [{"id": "x", "inputs": {"image_t1": "a", "image_t2": "b"}, "mask": str(tmp_path / "target.png")}]
    predictions = [{"id": "x", "status": "success", "mask": str(tmp_path / "prediction.png")}]
    write_jsonl(manifest_path, manifest)
    write_jsonl(prediction_path, predictions)
    result = evaluate_task(
        "change_detection",
        load_jsonl(prediction_path),
        load_jsonl(manifest_path),
        prediction_path=prediction_path,
        manifest_path=manifest_path,
        claim_metadata=_claim("change_detection", manifest_path, 1, "LEVIR-MCI"),
    )
    assert result["official_claim_eligible"] is True
    assert result["metrics"]["miou"] == 1.0
    assert set(result["metrics"]["per_class_iou"]) == {"background", "road", "building"}


def test_change_detection_maps_original_three_class_gray_values(tmp_path) -> None:
    target = np.array([[0, 128], [255, 255]], dtype=np.uint8)
    Image.fromarray(target).save(tmp_path / "target.png")
    Image.fromarray(target).save(tmp_path / "prediction.png")
    manifest_path = tmp_path / "manifest.jsonl"
    prediction_path = tmp_path / "predictions.jsonl"
    write_jsonl(manifest_path, [{"id": "x", "inputs": {}, "mask": str(tmp_path / "target.png")}])
    write_jsonl(prediction_path, [{"id": "x", "status": "success", "mask": str(tmp_path / "prediction.png")}])
    result = evaluate_task(
        "change_detection",
        load_jsonl(prediction_path),
        load_jsonl(manifest_path),
        prediction_path=prediction_path,
        manifest_path=manifest_path,
    )
    assert result["metrics"]["miou"] == 1.0
    assert result["official_claim_eligible"] is False


def test_change_detection_reports_binary_deployment_without_claiming_paper_protocol(tmp_path) -> None:
    target_path = tmp_path / "target.png"
    prediction_mask_path = tmp_path / "prediction.png"
    Image.fromarray(np.array([[0, 128], [255, 0]], dtype=np.uint8)).save(target_path)
    Image.fromarray(np.array([[0, 255], [255, 0]], dtype=np.uint8)).save(prediction_mask_path)
    manifest_path = tmp_path / "manifest.jsonl"
    prediction_path = tmp_path / "predictions.jsonl"
    write_jsonl(manifest_path, [{"id": "x", "inputs": {}, "mask": str(target_path)}])
    write_jsonl(prediction_path, [{"id": "x", "status": "success", "mask": str(prediction_mask_path), "label_map_id": "binary-change-v1"}])
    result = evaluate_task(
        "change_detection",
        load_jsonl(prediction_path),
        load_jsonl(manifest_path),
        prediction_path=prediction_path,
        manifest_path=manifest_path,
        claim_metadata=_claim("change_detection", manifest_path, 1, "LEVIR-MCI"),
    )
    assert result["protocol_id"] == "starvision_binary_change_v1"
    assert result["report_claim_eligible"] is True
    assert result["official_claim_eligible"] is False
    assert result["metrics"]["miou"] == 1.0
    assert set(result["metrics"]["per_class_iou"]) == {"background", "change"}


def test_potsdam_rgb_labels_are_supported_without_mixing_protocols(tmp_path) -> None:
    colors = np.array([[next(iter(POTSDAM_COLOR_MAP)), (0, 0, 255)]], dtype=np.uint8)
    Image.fromarray(colors, mode="RGB").save(tmp_path / "rgb.png")
    Image.fromarray(np.array([[0, 1]], dtype=np.uint8), mode="L").save(tmp_path / "prediction.png")
    manifest_path = tmp_path / "manifest.jsonl"
    prediction_path = tmp_path / "predictions.jsonl"
    write_jsonl(manifest_path, [{
        "id": "x",
        "inputs": {},
        "mask": str(tmp_path / "rgb.png"),
        "official_eroded_mask": str(tmp_path / "rgb.png"),
    }])
    write_jsonl(prediction_path, [{"id": "x", "status": "success", "mask": str(tmp_path / "prediction.png")}])
    result = evaluate_task(
        "semantic_segmentation",
        load_jsonl(prediction_path),
        load_jsonl(manifest_path),
        prediction_path=prediction_path,
        manifest_path=manifest_path,
    )
    assert result["metrics"]["whole_tile"]["miou"] == 1.0
    assert result["metrics"]["isprs_official_columns"]["overall_accuracy_uneroded_reference"] == 1.0


def test_task_specific_parser_cannot_override_task_positionally() -> None:
    parser = task_parser("change_detection")
    with pytest.raises(SystemExit):
        parser.parse_args([
            "visual_qa",
            "--manifest", "manifest.jsonl",
            "--predictions", "predictions.jsonl",
            "--output", "result.json",
        ])


def test_visual_grounding_default_config_initializes_shared_encoder(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        "shared.vision_encoder.get_shared_mllm_runtime",
        lambda config: object(),
    )
    config = default_config(
        "visual_grounding",
        tmp_path,
        "cuda:0",
        "bf16",
    )

    encoder = SharedVisionEncoder(config.get("vision_encoder"))

    assert encoder.output_dim == 1024
    assert config["vision_encoder"]["shared_mllm"] == {
        "model_path": str(
            (tmp_path / "models/Qwen2-VL-2B-Instruct").resolve()
        ),
        "device": "cuda:0",
        "precision": "bf16",
        "fallback_precisions": ["bf16"],
        "local_files_only": True,
        "trust_remote_code": True,
    }


def test_jsonl_loader_rejects_duplicate_ids(tmp_path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({"id": "same"}) + "\n" + json.dumps({"id": "same"}) + "\n", encoding="utf-8")
    try:
        load_jsonl(path)
    except ValueError as exc:
        assert "duplicate id" in str(exc)
    else:
        raise AssertionError("duplicate ids must be rejected")


def test_xlrs_choice_normalization_and_official_prompt() -> None:
    assert normalize_choice("The answer is (B).") == "B"
    assert normalize_choice("C and A", multi_select=True) == "A C"
    prompt = official_prompt("Which class?", ["one", "two", "three", "four"], "OC")
    assert "(A) one" in prompt
    assert "Only respond with the letter" in prompt
    multi_prompt = official_prompt("Select land uses", ["a", "b", "c", "d"], "OLUC")
    assert "There may be more than one correct option" in multi_prompt


def test_xlrs_binary_prompt_and_option_text_normalization() -> None:
    prompt = official_prompt("Is the object moving?", ["(A) Yes", "(B) No"], "OMS")
    assert "(A) Yes" in prompt
    assert "(B) No" in prompt
    assert "(A) (A)" not in prompt
    assert "(C)" not in prompt
    assert "(A, B)" in prompt
    assert normalize_prediction_choice("No", ["(A) Yes", "(B) No"]) == "B"
    assert normalize_prediction_choice(
        "The answer is Bottom right.",
        ["(A) Top left", "(B) Bottom right corner", "(C) Above", "(D) Below"],
    ) == "B"


def test_xlrs_resume_rewrites_successes_and_discards_failed_rows() -> None:
    references = [{
        "id": "success",
        "options": ["Top left", "Bottom right", "Above", "Below"],
        "subtask": "OSR",
    }, {
        "id": "failed",
        "options": ["Yes", "No"],
        "subtask": "OMS",
    }]
    existing = [{
        "id": "success",
        "status": "success",
        "answer": "",
        "raw_answer": "Bottom right",
        "wall_time_ms": 12.5,
    }, {
        "id": "failed",
        "status": "error",
        "error": "requires four options",
        "wall_time_ms": 0.2,
    }]

    repaired, discarded = repair_resume_predictions(references, existing)

    assert discarded == 1
    assert repaired == [{
        "id": "success",
        "status": "success",
        "answer": "B",
        "raw_answer": "Bottom right",
        "wall_time_ms": 12.5,
    }]


def test_xlrs_scoring_recovers_choice_from_raw_option_text() -> None:
    references = [{
        "id": "sample",
        "answer": "B",
        "options": ["Top left", "Bottom right", "Above", "Below"],
        "subtask": "OSR",
        "group": "perception",
    }]
    predictions = [{
        "id": "sample",
        "status": "success",
        "answer": "",
        "raw_answer": "Bottom right",
    }]

    result = score_vqa(references, predictions)

    assert result["subtasks"]["OSR"]["accuracy"] == 1.0


def test_xlrs_reference_preparation_recovers_subtask_from_parquet_path(
    tmp_path,
    monkeypatch,
) -> None:
    class DatasetFixture(list):
        def remove_columns(self, column):
            assert column == "image"
            return self

    dataset = DatasetFixture([{
        "path": (
            "/dataset/mcq/en/Counting__Overall_counting/data.parquet"
        ),
        "index": 7,
        "question": "How many objects?",
        "multi-choice options": ["one", "two", "three", "four"],
        "answer": "B",
        "category": "default",
        "l2-category": "default",
    }])
    monkeypatch.setattr(
        "evaluation.xlrs_vqa._load_saved_dataset",
        lambda dataset_root, split: dataset,
    )

    rows = prepare_references(tmp_path, "train")

    assert rows[0]["subtask"] == "OC"
    assert rows[0]["group"] == "perception"
    assert rows[0]["source_l2_category"] == "Overall_counting"


def test_xlrs_reference_ids_do_not_require_global_source_indexes(
    tmp_path,
    monkeypatch,
) -> None:
    class DatasetFixture(list):
        def remove_columns(self, column):
            assert column == "image"
            return self

    common = {
        "index": 0,
        "question": "Question?",
        "multi-choice options": ["a", "b", "c", "d"],
        "answer": "A",
        "category": "default",
        "l2-category": "default",
    }
    dataset = DatasetFixture([
        {
            **common,
            "path": "/mcq/en/Counting__Overall_counting/data.parquet",
        },
        {
            **common,
            "path": "/mcq/en/Counting__Regional_counting/data.parquet",
        },
    ])
    monkeypatch.setattr(
        "evaluation.xlrs_vqa._load_saved_dataset",
        lambda dataset_root, split: dataset,
    )

    rows = prepare_references(tmp_path, "train")

    assert [row["id"] for row in rows] == [
        "xlrs-lite-000000",
        "xlrs-lite-000001",
    ]
    assert [row["source_index"] for row in rows] == [0, 0]


def test_xlrs_vqa_reports_macro_accuracy_across_exactly_13_subtasks() -> None:
    references = []
    predictions = []
    for index, subtask in enumerate(sorted(EXPECTED_ABBREVIATIONS)):
        group = "reasoning" if subtask in {"RP", "AD", "ECR", "CCR", "RCCD"} else "perception"
        sample_id = f"sample-{index}"
        references.append({"id": sample_id, "answer": "A", "subtask": subtask, "group": group})
        predictions.append({
            "id": sample_id,
            "status": "success",
            "answer": "B" if subtask == "AD" else "A",
        })
    result = score_vqa(references, predictions)
    assert result["report_claim_eligible"] is False
    assert result["overall_macro_accuracy"] == pytest.approx(12 / 13)
    assert result["overall_micro_accuracy"] == pytest.approx(12 / 13)
    assert result["groups"]["reasoning"]["macro_accuracy"] == pytest.approx(4 / 5)
    assert result["groups"]["perception"]["macro_accuracy"] == 1.0
    assert result["expected_sample_count"] == 3080


def test_resource_summary_separates_process_and_whole_device_gpu_memory() -> None:
    sampler = ResourceSampler()
    sampler.rss_bytes = [100, 250]
    sampler.gpu_used_bytes = [1_000, 2_000]
    sampler.process_gpu_used_bytes = [400, 700]
    sampler.torch_peak_allocated_bytes = 600
    sampler.torch_peak_reserved_bytes = 800

    result = sampler.summary()

    assert result["peak_process_rss_bytes"] == 250
    assert result["peak_process_gpu_used_bytes"] == 700
    assert result["peak_torch_allocated_bytes"] == 600
    assert result["peak_torch_reserved_bytes"] == 800
    assert result["peak_device_used_bytes"] == 2_000
    assert result["report_primary_gpu_memory_field"] == "peak_process_gpu_used_bytes"


def test_single_token_generation_marks_decode_throughput_not_applicable() -> None:
    result = summarize_generation_efficiency([{
        "ttft_ms": 120.0,
        "end_to_end_generation_ms": 125.0,
        "input_tokens": 100,
        "output_tokens": 1,
        "decode_tokens": 0,
        "decode_seconds": 0.0,
        "output_tokens_per_second": None,
    }])

    assert result["decode_throughput_applicable"] is False
    assert result["aggregate_output_tokens_per_second"] is None
    assert result["decode_throughput_reason"] == "single-token outputs do not have a decoding interval"


def test_generation_throughput_uses_tokens_after_first_token() -> None:
    result = summarize_generation_efficiency([{
        "ttft_ms": 100.0,
        "end_to_end_generation_ms": 300.0,
        "input_tokens": 50,
        "output_tokens": 5,
        "decode_tokens": 4,
        "decode_seconds": 0.2,
        "output_tokens_per_second": 20.0,
    }, {
        "ttft_ms": 120.0,
        "end_to_end_generation_ms": 520.0,
        "input_tokens": 70,
        "output_tokens": 9,
        "decode_tokens": 8,
        "decode_seconds": 0.4,
        "output_tokens_per_second": 20.0,
    }])

    assert result["decode_throughput_applicable"] is True
    assert result["aggregate_output_tokens_per_second"] == pytest.approx(20.0)
    assert result["total_output_tokens"] == 14
    assert result["total_decode_tokens"] == 12
