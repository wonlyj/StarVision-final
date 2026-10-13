"""Metric implementations with explicit competition-reporting semantics."""

from __future__ import annotations

from collections import Counter, defaultdict
import math
import re
from typing import Any, Iterable, Sequence

import numpy as np


def safe_divide(numerator: float, denominator: float) -> float | None:
    return None if denominator == 0 else float(numerator / denominator)


def confusion_matrix(
    target: np.ndarray,
    prediction: np.ndarray,
    num_classes: int,
    *,
    ignore_label: int | None = None,
) -> np.ndarray:
    if target.shape != prediction.shape:
        raise ValueError(f"mask shape mismatch: target={target.shape}, prediction={prediction.shape}")
    valid = (target >= 0) & (target < num_classes)
    if ignore_label is not None:
        valid &= target != ignore_label
    invalid_prediction = valid & ((prediction < 0) | (prediction >= num_classes))
    if np.any(invalid_prediction):
        values = np.unique(prediction[invalid_prediction]).tolist()
        raise ValueError(f"prediction contains undeclared class ids: {values[:10]}")
    encoded = num_classes * target[valid] + prediction[valid]
    return np.bincount(encoded, minlength=num_classes**2).reshape(num_classes, num_classes)


def segmentation_metrics(matrix: np.ndarray, class_names: Sequence[str]) -> dict[str, Any]:
    matrix = np.asarray(matrix, dtype=np.float64)
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("confusion matrix shape does not match class names")
    tp = np.diag(matrix)
    target = matrix.sum(axis=1)
    predicted = matrix.sum(axis=0)
    union = target + predicted - tp
    ious = [safe_divide(tp[i], union[i]) for i in range(len(class_names))]
    precisions = [safe_divide(tp[i], predicted[i]) for i in range(len(class_names))]
    recalls = [safe_divide(tp[i], target[i]) for i in range(len(class_names))]
    f1s = [safe_divide(2 * tp[i], target[i] + predicted[i]) for i in range(len(class_names))]
    valid_ious = [value for value in ious if value is not None]
    return {
        "pixel_accuracy": safe_divide(float(tp.sum()), float(matrix.sum())),
        "miou": float(np.mean(valid_ious)) if valid_ious else None,
        "per_class_iou": {name: ious[i] for i, name in enumerate(class_names)},
        "per_class_precision": {name: precisions[i] for i, name in enumerate(class_names)},
        "per_class_recall": {name: recalls[i] for i, name in enumerate(class_names)},
        "per_class_f1": {name: f1s[i] for i, name in enumerate(class_names)},
        "support_pixels": {name: int(target[i]) for i, name in enumerate(class_names)},
        "confusion_matrix": matrix.astype(np.int64).tolist(),
    }


def horizontal_iou(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != 4 or len(second) != 4:
        raise ValueError("horizontal boxes must contain [x1, y1, x2, y2]")
    ax1, ay1, ax2, ay2 = map(float, first)
    bx1, by1, bx2, by2 = map(float, second)
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1) + max(0.0, bx2 - bx1) * max(0.0, by2 - by1) - intersection
    return 0.0 if union <= 0 else intersection / union


def grounding_metrics(ious: Sequence[float]) -> dict[str, Any]:
    if not ious:
        raise ValueError("no grounding samples were evaluated")
    return {
        "acc_at_0_5": sum(value >= 0.5 for value in ious) / len(ious),
        "acc_at_0_7": sum(value >= 0.7 for value in ious) / len(ious),
    }


_PUNCTUATION = re.compile(r"[^\w\s]", flags=re.UNICODE)


def normalize_answer(value: Any) -> str:
    text = str(value).strip().casefold().replace("_", " ")
    return " ".join(_PUNCTUATION.sub(" ", text).split())


def vqa_metrics(records: Iterable[tuple[str, str, str]]) -> dict[str, Any]:
    per_type_exact: dict[str, list[int]] = defaultdict(list)
    per_type_normalized: dict[str, list[int]] = defaultdict(list)
    total = 0
    for prediction, reference, question_type in records:
        exact = int(str(prediction).strip() == str(reference).strip())
        normalized = int(normalize_answer(prediction) == normalize_answer(reference))
        key = str(question_type or "unknown")
        per_type_exact[key].append(exact)
        per_type_normalized[key].append(normalized)
        total += 1
    if total == 0:
        raise ValueError("no VQA samples were evaluated")
    return {
        "exact_match": sum(map(sum, per_type_exact.values())) / total,
        "normalized_accuracy": sum(map(sum, per_type_normalized.values())) / total,
        "exact_match_by_type": {key: sum(values) / len(values) for key, values in sorted(per_type_exact.items())},
        "normalized_accuracy_by_type": {key: sum(values) / len(values) for key, values in sorted(per_type_normalized.items())},
        "sample_count_by_type": {key: len(values) for key, values in sorted(per_type_exact.items())},
    }


def counting_metrics(predictions: Sequence[int], references: Sequence[int]) -> dict[str, Any]:
    if len(predictions) != len(references) or not predictions:
        raise ValueError("counting predictions and references must be non-empty and aligned")
    errors = np.asarray(predictions, dtype=np.float64) - np.asarray(references, dtype=np.float64)
    return {
        "exact_match_accuracy": float(np.mean(errors == 0)),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
    }


def classification_metrics(predictions: Sequence[int], references: Sequence[int], class_names: Sequence[str]) -> dict[str, Any]:
    matrix = np.zeros((len(class_names), len(class_names)), dtype=np.int64)
    for prediction, reference in zip(predictions, references):
        if not 0 <= reference < len(class_names) or not 0 <= prediction < len(class_names):
            raise ValueError("classification class index outside declared label map")
        matrix[reference, prediction] += 1
    total = int(matrix.sum())
    if total == 0:
        raise ValueError("no classification samples were evaluated")
    return {
        "overall_accuracy": float(np.trace(matrix) / total),
        "confusion_matrix": matrix.tolist(),
        "class_names": list(class_names),
        "sample_count": total,
    }


def _caption_dict(rows: Sequence[tuple[str, Sequence[str], str]]) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    references: dict[str, list[str]] = {}
    predictions: dict[str, list[str]] = {}
    for sample_id, refs, prediction in rows:
        references[sample_id] = [str(value) for value in refs]
        predictions[sample_id] = [str(prediction)]
    return references, predictions


def coco_caption_metrics(rows: Sequence[tuple[str, Sequence[str], str]], *, cider_d: bool) -> dict[str, Any]:
    """Run COCO scorers. Java is required by the official METEOR wrapper."""
    if not rows:
        raise ValueError("no caption samples were evaluated")
    try:
        from pycocoevalcap.bleu.bleu import Bleu
        from pycocoevalcap.meteor.meteor import Meteor
        from pycocoevalcap.rouge.rouge import Rouge
        from pycocoevalcap.cider.cider import Cider
    except ImportError as exc:
        raise RuntimeError("pycocoevalcap is required for paper-aligned caption metrics") from exc
    references, predictions = _caption_dict(rows)
    try:
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    except ImportError as exc:
        raise RuntimeError("pycocoevalcap PTBTokenizer is required for paper-aligned caption metrics") from exc
    tokenizer = PTBTokenizer()
    reference_objects = {key: [{"caption": value} for value in values] for key, values in references.items()}
    prediction_objects = {key: [{"caption": value} for value in values] for key, values in predictions.items()}
    references = tokenizer.tokenize(reference_objects)
    predictions = tokenizer.tokenize(prediction_objects)
    bleu, _ = Bleu(4).compute_score(references, predictions)
    meteor, _ = Meteor().compute_score(references, predictions)
    rouge, _ = Rouge().compute_score(references, predictions)
    result: dict[str, Any] = {
        "caption_metric_backend": "pycocoevalcap with Stanford PTBTokenizer",
        "bleu_1": float(bleu[0]),
        "bleu_2": float(bleu[1]),
        "bleu_3": float(bleu[2]),
        "bleu_4": float(bleu[3]),
        "meteor": float(meteor),
        "rouge_l": float(rouge),
    }
    if cider_d:
        tokenized_rows = [(sample_id, references[sample_id], predictions[sample_id][0]) for sample_id, _, _ in rows]
        result["cider_d"] = float(cider_d_score(tokenized_rows))
        result["cider_backend"] = "CIDEr-D consensus formula n=4 sigma=6.0 x10"
    else:
        score, _ = Cider().compute_score(references, predictions)
        result["cider"] = float(score)
        result["cider_backend"] = "pycocoevalcap.cider.Cider"
    return result


def _precook(sentence: str, n: int = 4) -> Counter[tuple[str, ...]]:
    words = sentence.strip().lower().split()
    counts: Counter[tuple[str, ...]] = Counter()
    for size in range(1, n + 1):
        for index in range(len(words) - size + 1):
            counts[tuple(words[index:index + size])] += 1
    return counts


def cider_d_score(rows: Sequence[tuple[str, Sequence[str], str]], sigma: float = 6.0) -> float:
    """CIDEr-D (n=4, sigma=6, x10) following the official consensus formula."""
    document_frequency: Counter[tuple[str, ...]] = Counter()
    cooked_refs: list[list[Counter[tuple[str, ...]]]] = []
    for _, refs, _ in rows:
        cooked = [_precook(ref) for ref in refs]
        cooked_refs.append(cooked)
        document_frequency.update(set().union(*(set(item) for item in cooked)))
    log_documents = math.log(max(1.0, float(len(rows))))

    def vector(counts: Counter[tuple[str, ...]]) -> tuple[list[dict[tuple[str, ...], float]], list[float], int]:
        values = [dict() for _ in range(4)]
        norms = [0.0] * 4
        length = 0
        for ngram, term_frequency in counts.items():
            order = len(ngram) - 1
            idf = log_documents - math.log(max(1.0, float(document_frequency[ngram])))
            weight = float(term_frequency) * idf
            values[order][ngram] = weight
            norms[order] += weight * weight
            if order == 0:
                length += term_frequency
        return values, [math.sqrt(value) for value in norms], length

    sample_scores: list[float] = []
    for (_, _, prediction), references in zip(rows, cooked_refs):
        hypothesis, hyp_norm, hyp_length = vector(_precook(prediction))
        score = np.zeros(4, dtype=np.float64)
        for reference in references:
            ref_vector, ref_norm, ref_length = vector(reference)
            penalty = math.exp(-((hyp_length - ref_length) ** 2) / (2 * sigma * sigma))
            for order in range(4):
                dot = sum(min(weight, ref_vector[order].get(ngram, 0.0)) * ref_vector[order].get(ngram, 0.0) for ngram, weight in hypothesis[order].items())
                if hyp_norm[order] and ref_norm[order]:
                    score[order] += dot / (hyp_norm[order] * ref_norm[order]) * penalty
        sample_scores.append(float(np.mean(score / max(1, len(references))) * 10.0))
    return float(np.mean(sample_scores))


def multilabel_prf(predicted: Sequence[set[str]], expected: Sequence[set[str]]) -> dict[str, Any]:
    tp = sum(len(p & e) for p, e in zip(predicted, expected))
    fp = sum(len(p - e) for p, e in zip(predicted, expected))
    fn = sum(len(e - p) for p, e in zip(predicted, expected))
    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    f1 = None if precision is None or recall is None or precision + recall == 0 else 2 * precision * recall / (precision + recall)
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}
