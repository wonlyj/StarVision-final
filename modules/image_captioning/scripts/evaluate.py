"""Evaluation entry point for image captioning."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import re
import sys


METRICS = ["bleu_4", "meteor", "rouge_l", "cider"]


def build_parser() -> argparse.ArgumentParser:
    """Build the image-captioning evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate image captioning")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--data-root", default="datasets/VRSBench")
    parser.add_argument("--adapter-path", default="modules/image_captioning/weights/lora_adapter")
    parser.add_argument("--predictions")
    parser.add_argument("--references")
    parser.add_argument("--output")
    return parser


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the image-captioning metric evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "evaluate",
        "module": "image_captioning",
        "dataset": args.dataset,
        "data_root": args.data_root,
        "adapter_path": args.adapter_path,
        "metrics": METRICS,
    }
    if args.dry_run:
        print_json(plan)
        return 0

    if not args.predictions or not args.references:
        print(
            "--predictions and --references are required unless --dry-run is used",
            file=sys.stderr,
        )
        return 2

    try:
        result = evaluate_prediction_file(
            Path(args.predictions),
            Path(args.references),
        )
        if args.output:
            output = Path(args.output).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(
                json.dumps(result, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        print_json(result)
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def evaluate_prediction_file(
    predictions_path: Path,
    references_path: Path,
) -> dict[str, Any]:
    """Evaluate caption predictions against reference JSONL records."""
    predictions = load_predictions(predictions_path)
    references = load_references(references_path)
    matched = []
    for sample_id, caption in predictions.items():
        if sample_id in references:
            matched.append((caption, references[sample_id]))
    if not matched:
        raise ValueError("no prediction ids matched reference ids")

    metrics = {
        "bleu_4": average(best_bleu_4(prediction, refs) for prediction, refs in matched),
        "meteor": average(best_overlap_f1(prediction, refs) for prediction, refs in matched),
        "rouge_l": average(best_rouge_l(prediction, refs) for prediction, refs in matched),
        "cider": average(best_cider_like(prediction, refs) for prediction, refs in matched),
    }
    rounded_metrics = {
        name: None if value is None else round(value, 6)
        for name, value in metrics.items()
    }
    return {
        "action": "evaluate",
        "module": "image_captioning",
        "evaluated_samples": len(matched),
        "metrics": rounded_metrics,
    }


def load_predictions(path: Path) -> dict[str, str]:
    """Load prediction captions keyed by sample id."""
    rows = load_jsonl(path)
    predictions: dict[str, str] = {}
    for row in rows:
        sample_id = str(row.get("id", ""))
        caption = str(row.get("caption") or row.get("prediction") or "")
        if sample_id and caption:
            predictions[sample_id] = caption
    if not predictions:
        raise ValueError(f"no predictions found in {path}")
    return predictions


def load_references(path: Path) -> dict[str, list[str]]:
    """Load reference captions keyed by sample id."""
    rows = load_jsonl(path)
    references: dict[str, list[str]] = {}
    for row in rows:
        sample_id = str(row.get("id", ""))
        raw_refs = (
            row.get("references")
            or row.get("captions")
            or row.get("caption")
            or row.get("ground_truth")
        )
        if isinstance(raw_refs, str):
            refs = [raw_refs]
        elif isinstance(raw_refs, list):
            refs = [str(ref) for ref in raw_refs if str(ref).strip()]
        else:
            refs = []
        if sample_id and refs:
            references[sample_id] = refs
    if not references:
        raise ValueError(f"no references found in {path}")
    return references


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def average(values: Any) -> float:
    """Average a finite iterable."""
    values = list(values)
    if not values:
        return 0.0
    return sum(values) / len(values)


def normalize_caption(text: str) -> str:
    """Normalize caption text for metric comparisons."""
    return " ".join(text.lower().split())


def tokenize(text: str) -> list[str]:
    """Tokenize English or Chinese caption text."""
    text = normalize_caption(text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    latin = re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)?", text)
    return cjk + latin


def best_bleu_4(prediction: str, references: list[str]) -> float:
    """Compute the best sentence BLEU-4 score over references."""
    if any(normalize_caption(prediction) == normalize_caption(ref) for ref in references):
        return 1.0
    pred_tokens = tokenize(prediction)
    if not pred_tokens:
        return 0.0
    scores = []
    for reference in references:
        ref_tokens = tokenize(reference)
        precisions = [
            modified_ngram_precision(pred_tokens, ref_tokens, n)
            for n in range(1, 5)
        ]
        if any(score == 0 for score in precisions):
            scores.append(0.0)
        else:
            product = 1.0
            for score in precisions:
                product *= score
            scores.append(product ** 0.25)
    return max(scores, default=0.0)


def modified_ngram_precision(
    prediction: list[str],
    reference: list[str],
    n: int,
) -> float:
    """Return clipped n-gram precision."""
    pred_ngrams = ngrams(prediction, n)
    if not pred_ngrams:
        return 0.0
    ref_ngrams = ngrams(reference, n)
    overlap = sum((pred_ngrams & ref_ngrams).values())
    return overlap / sum(pred_ngrams.values())


def ngrams(tokens: list[str], n: int) -> Counter[tuple[str, ...]]:
    """Build n-gram counts."""
    return Counter(
        tuple(tokens[index:index + n])
        for index in range(len(tokens) - n + 1)
    )


def best_overlap_f1(prediction: str, references: list[str]) -> float:
    """Return best token overlap F1 as a METEOR-style proxy."""
    if any(normalize_caption(prediction) == normalize_caption(ref) for ref in references):
        return 1.0
    pred_tokens = Counter(tokenize(prediction))
    scores = []
    for reference in references:
        ref_tokens = Counter(tokenize(reference))
        overlap = sum((pred_tokens & ref_tokens).values())
        total_pred = sum(pred_tokens.values())
        total_ref = sum(ref_tokens.values())
        if not overlap or not total_pred or not total_ref:
            scores.append(0.0)
            continue
        precision = overlap / total_pred
        recall = overlap / total_ref
        scores.append(2 * precision * recall / (precision + recall))
    return max(scores, default=0.0)


def best_rouge_l(prediction: str, references: list[str]) -> float:
    """Return best ROUGE-L F1 over references."""
    if any(normalize_caption(prediction) == normalize_caption(ref) for ref in references):
        return 1.0
    pred_tokens = tokenize(prediction)
    scores = []
    for reference in references:
        ref_tokens = tokenize(reference)
        lcs = lcs_length(pred_tokens, ref_tokens)
        if not lcs or not pred_tokens or not ref_tokens:
            scores.append(0.0)
            continue
        precision = lcs / len(pred_tokens)
        recall = lcs / len(ref_tokens)
        scores.append(2 * precision * recall / (precision + recall))
    return max(scores, default=0.0)


def lcs_length(left: list[str], right: list[str]) -> int:
    """Compute longest common subsequence length."""
    previous = [0] * (len(right) + 1)
    for left_token in left:
        current = [0]
        for index, right_token in enumerate(right, start=1):
            if left_token == right_token:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[-1]))
        previous = current
    return previous[-1]


def best_cider_like(prediction: str, references: list[str]) -> float:
    """Return a compact CIDEr-style n-gram overlap score."""
    if any(normalize_caption(prediction) == normalize_caption(ref) for ref in references):
        return 1.0
    scores = [
        average(
            modified_ngram_precision(tokenize(prediction), tokenize(reference), n)
            for n in range(1, 5)
        )
        for reference in references
    ]
    return max(scores, default=0.0)


if __name__ == "__main__":
    raise SystemExit(main())
