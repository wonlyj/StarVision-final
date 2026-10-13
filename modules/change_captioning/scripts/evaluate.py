"""Evaluation entry point for change captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
from collections import Counter
import json
import math
import statistics
import sys


METRICS = ["bleu_4", "meteor", "rouge_l", "cider_d"]


def build_parser() -> argparse.ArgumentParser:
    """Build the change-captioning evaluation parser."""
    parser = argparse.ArgumentParser(description="Evaluate change captioning")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--annotation-file", default="LevirCCcaptions.json")
    parser.add_argument("--adapter-path", default="modules/change_captioning/weights/lora_adapter")
    parser.add_argument("--base-model", default="models/Qwen2-VL-2B-Instruct")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", default="int4")
    parser.add_argument("--language", default="en", choices=["zh", "en"])
    parser.add_argument("--generate-predictions", action="store_true")
    parser.add_argument("--split", choices=["train", "val"], default="val")
    parser.add_argument("--manifest")
    parser.add_argument("--predictions")
    parser.add_argument("--references")
    parser.add_argument("--output")
    parser.add_argument("--require-complete", action="store_true")
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--stratify-field", default="changeflag", choices=["changeflag"])
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the captioning metric evaluation job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    plan = {
        "action": "evaluate",
        "module": "change_captioning",
        "dataset": args.dataset,
        "metrics": METRICS,
        "adapter_path": args.adapter_path,
        "base_model": args.base_model,
        "language": args.language,
        "split": args.split,
        "generate_predictions": args.generate_predictions,
    }
    if args.data_root:
        plan["data_root"] = args.data_root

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
        if args.generate_predictions:
            if not args.data_root and not args.manifest:
                raise ValueError(
                    "--data-root or --manifest is required with --generate-predictions"
                )
            generate_prediction_files(
                data_root=Path(args.data_root) if args.data_root else None,
                annotation_file=args.annotation_file,
                split=args.split,
                manifest_path=Path(args.manifest) if args.manifest else None,
                predictions_path=Path(args.predictions),
                references_path=Path(args.references),
                adapter_path=Path(args.adapter_path),
                base_model=Path(args.base_model),
                language=args.language,
                device=args.device,
                precision=args.precision,
            )
        result = evaluate_prediction_file(
            Path(args.predictions),
            Path(args.references),
            require_complete=args.require_complete,
            expected_samples=args.expected_samples,
            stratify_field=args.stratify_field,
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


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def evaluate_prediction_file(
    predictions_path: Path,
    references_path: Path,
    *,
    require_complete: bool = False,
    expected_samples: int | None = None,
    stratify_field: str = "changeflag",
) -> dict[str, Any]:
    """Evaluate caption predictions against reference JSONL records."""
    predictions, prediction_audit = _load_predictions_with_audit(predictions_path)
    timings, timing_audit = _load_prediction_timings_with_audit(predictions_path)
    references, reference_audit = _load_references_with_audit(references_path)
    if stratify_field != "changeflag":
        raise ValueError("only changeflag stratification is supported")
    matched: list[tuple[str, str, list[str], int | None]] = []
    for sample_id, caption in predictions.items():
        if sample_id in references:
            reference = references[sample_id]
            matched.append((
                sample_id,
                caption,
                reference["captions"],
                reference["changeflag"],
            ))
    if not matched:
        raise ValueError("no prediction ids matched reference ids")

    missing_ids = sorted(set(references) - set(predictions))
    unexpected_ids = sorted(set(predictions) - set(references))
    if expected_samples is not None and len(references) != expected_samples:
        raise ValueError(
            f"expected {expected_samples} references, found {len(references)}"
        )
    if require_complete and (missing_ids or unexpected_ids):
        raise ValueError(
            "incomplete prediction coverage: "
            f"missing={len(missing_ids)}, unexpected={len(unexpected_ids)}"
        )

    metrics = _compute_metrics(matched)
    strata = {}
    for name, flag in (("changed", 1), ("no_change", 0)):
        rows = [row for row in matched if row[3] == flag]
        if rows:
            strata[name] = {
                "evaluated_samples": len(rows),
                "metrics": _compute_metrics(rows),
            }
    if require_complete and set(strata) != {"changed", "no_change"}:
        raise ValueError("complete stratified evaluation requires both changeflag values")
    classified = [row for row in matched if row[3] in (0, 1)]
    changed_rows = [row for row in classified if row[3] == 1]
    no_change_rows = [row for row in classified if row[3] == 0]
    classification = {
        "change_status_accuracy": round(average(
            (not is_no_change_caption(row[1])) if row[3] == 1
            else is_no_change_caption(row[1])
            for row in classified
        ), 6),
        "changed_recall": round(average(
            not is_no_change_caption(row[1]) for row in changed_rows
        ), 6),
        "no_change_accuracy": round(average(
            is_no_change_caption(row[1]) for row in no_change_rows
        ), 6),
    }
    return {
        "action": "evaluate",
        "module": "change_captioning",
        "evaluated_samples": len(matched),
        "coverage": {
            "predictions": len(predictions),
            "references": len(references),
            "matched": len(matched),
            "missing_prediction_ids": missing_ids,
            "unexpected_prediction_ids": unexpected_ids,
            "prediction_rows": prediction_audit,
            "reference_rows": reference_audit,
            "timing_rows": timing_audit,
        },
        "metrics": metrics,
        "strata": strata,
        "classification": classification,
        "performance": _performance_summary(timings),
    }


def _performance_summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {}
    ordered = sorted(values)
    p95_index = max(0, math.ceil(len(ordered) * 0.95) - 1)
    total_seconds = sum(values) / 1000.0
    return {
        "samples": len(values),
        "mean_inference_ms": round(sum(values) / len(values), 6),
        "median_inference_ms": round(statistics.median(values), 6),
        "p95_inference_ms": round(ordered[p95_index], 6),
        "throughput_samples_per_s": round(len(values) / total_seconds, 6),
    }


def _compute_metrics(
    rows: list[tuple[str, str, list[str], int | None]],
) -> dict[str, float]:
    metrics = {
        "bleu_4": average(
            best_bleu_4(prediction, refs) for _, prediction, refs, _ in rows
        ),
        "meteor": average(
            best_overlap_f1(prediction, refs) for _, prediction, refs, _ in rows
        ),
        "rouge_l": average(
            best_rouge_l(prediction, refs) for _, prediction, refs, _ in rows
        ),
        "cider_d": average(
            best_cider_like(prediction, refs) for _, prediction, refs, _ in rows
        ),
    }
    return {name: round(value, 6) for name, value in metrics.items()}


def generate_prediction_files(
    *,
    data_root: Path | None,
    annotation_file: str,
    split: str,
    manifest_path: Path | None,
    predictions_path: Path,
    references_path: Path,
    adapter_path: Path,
    base_model: Path,
    language: str,
    device: str,
    precision: str,
    module_factory: Any = None,
) -> int:
    """Run real adapter inference and persist pair-level evidence JSONL."""
    if split == "test":
        raise ValueError("round2 prediction generation must not read test")
    if manifest_path is not None:
        pairs = load_pair_manifest(manifest_path)
    else:
        if data_root is None:
            raise ValueError("data_root is required without a pair manifest")
        from modules.change_captioning.src.dataset import prepare_evaluation_pairs

        pairs = prepare_evaluation_pairs(
            data_root,
            annotation_file,
            split=split,
        )
    if any(pair.get("source_split") == "test" for pair in pairs):
        raise ValueError("round2 prediction generation must not read test")
    if module_factory is None:
        from modules.change_captioning.src.module import ChangeCaptioningModule

        module_factory = ChangeCaptioningModule
    module = module_factory({
        "mock_mode": False,
        "adapter_name": "change_captioning",
        "adapter_path": str(adapter_path.expanduser().resolve()),
        "model_path": str(base_model.expanduser().resolve()),
        "device": device,
        "precision": precision,
        "local_files_only": True,
        "language": language,
        "detailed": True,
    })
    predictions_path = predictions_path.expanduser().resolve()
    references_path = references_path.expanduser().resolve()
    if predictions_path.exists() or references_path.exists():
        raise FileExistsError("prediction/reference output already exists")
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    references_path.parent.mkdir(parents=True, exist_ok=True)
    with (
        predictions_path.open("x", encoding="utf-8", newline="\n") as pred_handle,
        references_path.open("x", encoding="utf-8", newline="\n") as ref_handle,
    ):
        for pair in pairs:
            result = module({
                "image_t1": pair["image_t1"],
                "image_t2": pair["image_t2"],
                "language": language,
                "detailed": True,
            })
            if result.get("status") != "success":
                raise RuntimeError(
                    f"inference failed for {pair['id']}: {result.get('error')}"
                )
            pred_handle.write(json.dumps({
                "id": pair["id"],
                "caption": result["caption"],
                "changeflag": pair["changeflag"],
                "source_split": pair["source_split"],
                "inference_time_ms": result.get("inference_time_ms"),
            }, ensure_ascii=False) + "\n")
            ref_handle.write(json.dumps({
                "id": pair["id"],
                "references": pair["references"],
                "changeflag": pair["changeflag"],
                "source_split": pair["source_split"],
            }, ensure_ascii=False) + "\n")
            pred_handle.flush()
            ref_handle.flush()
    return len(pairs)


def load_pair_manifest(path: Path) -> list[dict[str, Any]]:
    """Collapse caption-level prepared rows into deterministic pair records."""
    grouped: dict[str, dict[str, Any]] = {}
    for row in load_jsonl(path):
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise ValueError("pair manifest row lacks id")
        current = grouped.setdefault(sample_id, {
            "id": sample_id,
            "image_t1": str(row.get("image_t1", "")),
            "image_t2": str(row.get("image_t2", "")),
            "references": [],
            "changeflag": row.get("changeflag"),
            "source_split": str(row.get("source_split", "")),
        })
        identity = (
            str(row.get("image_t1", "")),
            str(row.get("image_t2", "")),
            row.get("changeflag"),
            str(row.get("source_split", "")),
        )
        expected = (
            current["image_t1"],
            current["image_t2"],
            current["changeflag"],
            current["source_split"],
        )
        if identity != expected:
            raise ValueError(f"inconsistent pair metadata for id: {sample_id}")
        caption = str(row.get("caption", "")).strip()
        if not caption:
            raise ValueError(f"pair manifest row has blank caption: {sample_id}")
        current["references"].append(caption)
    pairs = list(grouped.values())
    if not pairs or any(not pair["references"] for pair in pairs):
        raise ValueError(f"pair manifest has no usable references: {path}")
    return pairs


def load_predictions(path: Path) -> dict[str, str]:
    """Load prediction captions keyed by sample id."""
    predictions, _ = _load_predictions_with_audit(path)
    return predictions


def _load_predictions_with_audit(
    path: Path,
) -> tuple[dict[str, str], dict[str, int]]:
    """Load predictions and return strict row-integrity evidence."""
    rows = load_jsonl(path)
    predictions: dict[str, str] = {}
    for row in rows:
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise ValueError("blank prediction id")
        caption = str(row.get("caption") or row.get("prediction") or "").strip()
        if not caption:
            raise ValueError(f"blank prediction caption: {sample_id}")
        if sample_id in predictions:
            raise ValueError(f"duplicate prediction id: {sample_id}")
        predictions[sample_id] = caption
    if not predictions:
        raise ValueError(f"no predictions found in {path}")
    return predictions, {
        "raw_rows": len(rows),
        "valid_rows": len(rows),
        "unique_ids": len(predictions),
        "duplicate_ids": 0,
        "invalid_rows": 0,
    }


def load_prediction_timings(path: Path) -> list[float]:
    """Load positive per-sample inference timings when generation recorded them."""
    timings, _ = _load_prediction_timings_with_audit(path)
    return timings


def _load_prediction_timings_with_audit(
    path: Path,
) -> tuple[list[float], dict[str, int]]:
    """Load timings and report explicit timing-field coverage."""
    timings = []
    rows = load_jsonl(path)
    for row in rows:
        raw = row.get("inference_time_ms")
        if isinstance(raw, (int, float)) and raw > 0:
            timings.append(float(raw))
    return timings, {
        "raw_rows": len(rows),
        "valid_rows": len(timings),
        "invalid_or_missing_rows": len(rows) - len(timings),
    }


def load_references(path: Path) -> dict[str, dict[str, Any]]:
    """Load reference captions keyed by sample id."""
    references, _ = _load_references_with_audit(path)
    return references


def _load_references_with_audit(
    path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Load references and return strict row-integrity evidence."""
    rows = load_jsonl(path)
    references: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise ValueError("blank reference id")
        raw_refs = row.get("references") or row.get("captions") or row.get("caption")
        if isinstance(raw_refs, str):
            refs = [raw_refs.strip()]
        elif isinstance(raw_refs, list):
            if not raw_refs or any(
                not isinstance(ref, str) or not ref.strip()
                for ref in raw_refs
            ):
                raise ValueError(f"blank reference caption: {sample_id}")
            refs = [ref.strip() for ref in raw_refs]
        else:
            refs = []
        if not refs or any(not ref for ref in refs):
            raise ValueError(f"blank reference caption: {sample_id}")
        if sample_id in references:
            raise ValueError(f"duplicate reference id: {sample_id}")
        raw_flag = row.get("changeflag")
        changeflag = int(raw_flag) if raw_flag in (0, 1, False, True) else None
        references[sample_id] = {
            "captions": refs,
            "changeflag": changeflag,
        }
    if not references:
        raise ValueError(f"no references found in {path}")
    return references, {
        "raw_rows": len(rows),
        "valid_rows": len(rows),
        "unique_ids": len(references),
        "duplicate_ids": 0,
        "invalid_rows": 0,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL records."""
    path = path.expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"file not found: {path}")
    rows = []
    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if line.strip():
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(
                    f"JSONL row must be a JSON object: {path}:{line_number}"
                )
            rows.append(row)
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


def is_no_change_caption(text: str) -> bool:
    """Classify common English no-change descriptions for stratified audit."""
    normalized = normalize_caption(text)
    phrases = (
        "no change",
        "no difference",
        "nothing has changed",
        "nothing changed",
        "remain unchanged",
        "remains unchanged",
        "scenes are identical",
        "scenes seem identical",
        "same as before",
        "scene is the same",
    )
    return any(phrase in normalized for phrase in phrases)


def tokenize(text: str) -> list[str]:
    """Tokenize English or Chinese caption text."""
    import re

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
    return Counter(tuple(tokens[index:index + n]) for index in range(len(tokens) - n + 1))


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
    """Return a compact CIDEr-D style n-gram overlap score."""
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
