"""Metric tests for object counting."""

from modules.object_counting.src.metrics import (
    CountingMetricAccumulator,
    calibrate_count_thresholds,
    detection_precision_recall,
    detection_recall_by_size,
)


def test_detection_precision_recall_matches_greedily() -> None:
    predictions = [
        {"bbox": [0.1, 0.1, 0.3, 0.3], "confidence": 0.9},
        {"bbox": [0.6, 0.6, 0.8, 0.8], "confidence": 0.8},
    ]
    targets = [[0.1, 0.1, 0.3, 0.3]]

    tp, fp, fn = detection_precision_recall(predictions, targets)

    assert (tp, fp, fn) == (1, 1, 0)


def test_counting_metric_accumulator() -> None:
    accumulator = CountingMetricAccumulator()
    accumulator.update(
        class_name="ship",
        predicted_count=3,
        target_count=2,
        true_positive=2,
        false_positive=1,
        false_negative=0,
    )
    accumulator.update(
        class_name="ship",
        predicted_count=1,
        target_count=1,
        true_positive=1,
        false_positive=0,
        false_negative=0,
    )

    metrics = accumulator.compute()

    assert metrics["samples"] == 2
    assert metrics["accuracy"] == 0.5
    assert metrics["mae"] == 0.5
    assert metrics["precision"] == 0.75
    assert metrics["recall"] == 1.0
    assert metrics["per_class"]["ship"]["samples"] == 2


def test_counting_metrics_report_signed_error_and_count_buckets() -> None:
    accumulator = CountingMetricAccumulator()
    accumulator.update(class_name="ship", predicted_count=1, target_count=0)
    accumulator.update(class_name="ship", predicted_count=1, target_count=2)
    accumulator.update(class_name="vehicle", predicted_count=5, target_count=4)
    accumulator.update(class_name="vehicle", predicted_count=5, target_count=7)

    metrics = accumulator.compute()

    assert metrics["mean_signed_error"] == -0.25
    assert metrics["per_count_bucket"]["count_0"]["mean_signed_error"] == 1.0
    assert metrics["per_count_bucket"]["count_1_2"]["mae"] == 1.0
    assert metrics["per_count_bucket"]["count_3_5"]["accuracy"] == 0.0
    assert metrics["per_count_bucket"]["count_6_plus"]["rmse"] == 2.0


def test_threshold_calibration_uses_dev_scan_and_rare_fallback() -> None:
    samples = [
        {"class_name": "ship", "confidences": [0.8, 0.4], "target_count": 1},
        {"class_name": "ship", "confidences": [0.7, 0.2], "target_count": 1},
        {"class_name": "helicopter", "confidences": [0.9], "target_count": 1},
    ]

    result = calibrate_count_thresholds(
        samples,
        candidates=[0.3, 0.5, 0.7],
        shared_threshold=0.3,
        min_samples_per_class=2,
    )

    assert result["thresholds"]["ship"] == 0.5
    assert result["thresholds"]["helicopter"] == 0.3
    assert result["details"]["helicopter"]["source"] == "shared_fallback"


def test_detection_recall_is_stratified_by_target_area() -> None:
    result = detection_recall_by_size(
        [{"bbox": [0.1, 0.1, 0.2, 0.2], "confidence": 0.9}],
        [[0.1, 0.1, 0.2, 0.2], [0.4, 0.4, 0.9, 0.9]],
    )

    assert result["small"] == {"matched": 1, "targets": 1}
    assert result["large"] == {"matched": 0, "targets": 1}
