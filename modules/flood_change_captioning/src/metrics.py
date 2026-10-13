"""Evaluation helpers that avoid unsupported-label macro inflation."""

from __future__ import annotations

from typing import Mapping, Sequence


def active_label_macro_f1(
    truth: Mapping[str, Sequence[int]], predictions: Mapping[str, Sequence[int]]
) -> dict[str, object]:
    """Compute macro F1 only over labels with truth or prediction support."""
    if set(truth) != set(predictions):
        raise ValueError("truth and prediction labels differ")
    per_label: dict[str, float] = {}
    support: dict[str, int] = {}
    active: list[str] = []
    for label in sorted(truth):
        actual, predicted = list(truth[label]), list(predictions[label])
        if len(actual) != len(predicted):
            raise ValueError(f"length mismatch for {label}")
        positives = sum(actual)
        predicted_positives = sum(predicted)
        support[label] = positives
        if not positives and not predicted_positives:
            continue
        active.append(label)
        tp = sum(int(a == 1 and p == 1) for a, p in zip(actual, predicted))
        fp = sum(int(a == 0 and p == 1) for a, p in zip(actual, predicted))
        fn = sum(int(a == 1 and p == 0) for a, p in zip(actual, predicted))
        per_label[label] = 0.0 if 2 * tp + fp + fn == 0 else (2 * tp) / (2 * tp + fp + fn)
    return {
        "macro_f1": sum(per_label.values()) / len(per_label) if per_label else 0.0,
        "per_label_f1": per_label,
        "support": support,
        "active_labels": active,
    }
