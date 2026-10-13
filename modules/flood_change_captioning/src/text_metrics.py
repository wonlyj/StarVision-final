"""Dependency-free text metrics for frozen flood-caption reports."""

from __future__ import annotations

from collections import Counter
from typing import Iterable


METRIC_NAMES = ("bleu_1", "bleu_2", "meteor", "rouge_l", "cider_d")


def compute_caption_metric_report(pairs: list[dict[str, str]]) -> dict[str, object]:
    """Return overall and source-stratified best-reference text metrics."""
    if not pairs:
        raise ValueError("caption metric report requires at least one pair")
    by_source: dict[str, list[dict[str, str]]] = {}
    for pair in pairs:
        by_source.setdefault(pair["source_dataset"], []).append(pair)
    return {
        "overall": _compute_metrics(pairs),
        "by_source": {
            source: {"sample_count": len(source_pairs), "metrics": _compute_metrics(source_pairs)}
            for source, source_pairs in sorted(by_source.items())
        },
    }


def _compute_metrics(pairs: Iterable[dict[str, str]]) -> dict[str, float]:
    rows = list(pairs)
    return {
        "bleu_1": round(_average(best_bleu(pair["prediction"], [pair["reference"]], max_order=1) for pair in rows), 6),
        "bleu_2": round(_average(best_bleu(pair["prediction"], [pair["reference"]], max_order=2) for pair in rows), 6),
        "meteor": round(_average(best_overlap_f1(pair["prediction"], [pair["reference"]]) for pair in rows), 6),
        "rouge_l": round(_average(best_rouge_l(pair["prediction"], [pair["reference"]]) for pair in rows), 6),
        "cider_d": round(_average(best_cider_like(pair["prediction"], [pair["reference"]]) for pair in rows), 6),
    }


def normalize_caption(text: str) -> str:
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    import re

    normalized = normalize_caption(text)
    return re.findall(r"[\u4e00-\u9fff]|[a-z0-9]+(?:[-'][a-z0-9]+)?", normalized)


def best_bleu(prediction: str, references: list[str], *, max_order: int) -> float:
    if max_order not in (1, 2):
        raise ValueError("max_order must be 1 or 2")
    if any(normalize_caption(prediction) == normalize_caption(reference) for reference in references):
        return 1.0
    prediction_tokens = tokenize(prediction)
    if not prediction_tokens:
        return 0.0
    scores = []
    for reference in references:
        precisions = [
            modified_ngram_precision(prediction_tokens, tokenize(reference), n)
            for n in range(1, max_order + 1)
        ]
        if any(score == 0 for score in precisions):
            scores.append(0.0)
        else:
            product = 1.0
            for score in precisions:
                product *= score
            scores.append(product ** (1 / max_order))
    return max(scores, default=0.0)


def best_overlap_f1(prediction: str, references: list[str]) -> float:
    if any(normalize_caption(prediction) == normalize_caption(reference) for reference in references):
        return 1.0
    prediction_tokens = Counter(tokenize(prediction))
    scores = []
    for reference in references:
        reference_tokens = Counter(tokenize(reference))
        overlap = sum((prediction_tokens & reference_tokens).values())
        total_prediction, total_reference = sum(prediction_tokens.values()), sum(reference_tokens.values())
        if not overlap or not total_prediction or not total_reference:
            scores.append(0.0)
            continue
        precision, recall = overlap / total_prediction, overlap / total_reference
        scores.append(2 * precision * recall / (precision + recall))
    return max(scores, default=0.0)


def best_rouge_l(prediction: str, references: list[str]) -> float:
    if any(normalize_caption(prediction) == normalize_caption(reference) for reference in references):
        return 1.0
    prediction_tokens = tokenize(prediction)
    scores = []
    for reference in references:
        reference_tokens = tokenize(reference)
        lcs = lcs_length(prediction_tokens, reference_tokens)
        if not lcs or not prediction_tokens or not reference_tokens:
            scores.append(0.0)
            continue
        precision, recall = lcs / len(prediction_tokens), lcs / len(reference_tokens)
        scores.append(2 * precision * recall / (precision + recall))
    return max(scores, default=0.0)


def best_cider_like(prediction: str, references: list[str]) -> float:
    if any(normalize_caption(prediction) == normalize_caption(reference) for reference in references):
        return 1.0
    prediction_tokens = tokenize(prediction)
    return max((
        _average(modified_ngram_precision(prediction_tokens, tokenize(reference), n) for n in range(1, 5))
        for reference in references
    ), default=0.0)


def modified_ngram_precision(prediction: list[str], reference: list[str], n: int) -> float:
    prediction_ngrams = ngrams(prediction, n)
    if not prediction_ngrams:
        return 0.0
    return sum((prediction_ngrams & ngrams(reference, n)).values()) / sum(prediction_ngrams.values())


def ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    return Counter(tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1))


def lcs_length(left: list[str], right: list[str]) -> int:
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            current.append(previous[index - 1] + 1 if left_token == right_token else max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def _average(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0
