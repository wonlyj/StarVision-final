"""Eight-task metric dispatch; independent of historical evaluation scripts."""

from __future__ import annotations

from collections import defaultdict
import statistics
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.io import PROJECT_ROOT, load_mask, rows_by_id, sha256_file
from evaluation.metrics import (
    classification_metrics,
    coco_caption_metrics,
    confusion_matrix,
    counting_metrics,
    grounding_metrics,
    horizontal_iou,
    segmentation_metrics,
    vqa_metrics,
)


TASK_DATASETS = {
    "change_detection": "LEVIR-MCI",
    "change_captioning": "LEVIR-MCI",
    "image_captioning": "VRSBench",
    "visual_grounding": "VRSBench",
    "visual_qa": "VRSBench",
    "object_counting": "VRSBench",
    "scene_classification": "NWPU-RESISC45",
    "semantic_segmentation": "POTSDAM",
}
CHANGE_CLASSES = ["background", "road", "building"]
POTSDAM_CLASSES = [
    "impervious_surface",
    "building",
    "low_vegetation",
    "tree",
    "car",
    "clutter_background",
]
POTSDAM_COLOR_MAP = {
    (255, 255, 255): 0,
    (0, 0, 255): 1,
    (0, 255, 255): 2,
    (0, 255, 0): 3,
    (255, 255, 0): 4,
    (255, 0, 0): 5,
    (0, 0, 0): 255,
}


def _align(
    predictions: list[dict[str, Any]],
    references: list[dict[str, Any]],
    *,
    require_complete: bool,
) -> tuple[list[tuple[str, dict[str, Any], dict[str, Any]]], dict[str, Any]]:
    pred = rows_by_id(predictions)
    ref = rows_by_id(references)
    missing = sorted(set(ref) - set(pred))
    unexpected = sorted(set(pred) - set(ref))
    failed = sorted(sample_id for sample_id, row in pred.items() if row.get("status") == "error")
    if require_complete and (missing or unexpected or failed):
        raise ValueError(
            f"incomplete evaluation: missing={len(missing)}, unexpected={len(unexpected)}, failed={len(failed)}"
        )
    aligned = [
        (sample_id, pred[sample_id], ref[sample_id])
        for sample_id in sorted(set(pred) & set(ref))
        if pred[sample_id].get("status") != "error"
    ]
    if not aligned:
        raise ValueError("no successful prediction ids matched references")
    coverage = {
        "reference_count": len(ref),
        "prediction_count": len(pred),
        "evaluated_count": len(aligned),
        "failed_count": len(failed),
        "missing_count": len(missing),
        "unexpected_count": len(unexpected),
        "coverage": len(aligned) / len(ref) if ref else 0.0,
        "missing_ids_preview": missing[:20],
        "failed_ids_preview": failed[:20],
        "unexpected_ids_preview": unexpected[:20],
    }
    return aligned, coverage


def evaluate_task(
    task: str,
    predictions: list[dict[str, Any]],
    references: list[dict[str, Any]],
    *,
    prediction_path: str | Path,
    manifest_path: str | Path,
    require_complete: bool = True,
    claim_metadata: dict[str, Any] | None = None,
    generation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    aligned, coverage = _align(predictions, references, require_complete=require_complete)
    handlers = {
        "change_detection": _change_detection,
        "change_captioning": _change_captioning,
        "image_captioning": _image_captioning,
        "visual_grounding": _visual_grounding,
        "visual_qa": _visual_qa,
        "object_counting": _object_counting,
        "scene_classification": _scene_classification,
        "semantic_segmentation": _semantic_segmentation,
    }
    try:
        handler = handlers[task]
    except KeyError as exc:
        raise ValueError(f"unknown task: {task}") from exc
    metrics, notes = handler(aligned, Path(prediction_path), Path(manifest_path))
    protocol_id = metrics.pop("_protocol_id", f"{task}_official_v1")
    official_protocol_match = bool(metrics.pop("_official_protocol_match", True))
    claim = _validate_claim(
        task,
        references,
        Path(manifest_path),
        claim_metadata,
        generation,
        notes,
    )
    report_claim_eligible = (
        coverage["coverage"] == 1.0
        and coverage["failed_count"] == 0
        and claim["eligible"]
    )
    return {
        "schema_version": "starvision-evaluation-result/v1",
        "task": task,
        "dataset": TASK_DATASETS[task],
        "protocol_id": protocol_id,
        "official_protocol_match": official_protocol_match,
        "report_claim_eligible": report_claim_eligible,
        "official_claim_eligible": report_claim_eligible and official_protocol_match,
        "claim_validation": claim,
        "coverage": coverage,
        "metrics": metrics,
        "metric_notes": notes,
    }


def _validate_claim(
    task: str,
    references: list[dict[str, Any]],
    manifest_path: Path,
    metadata: dict[str, Any] | None,
    generation: dict[str, Any] | None,
    notes: list[str],
) -> dict[str, Any]:
    reasons: list[str] = []
    if metadata is None:
        return {"eligible": False, "reasons": ["--claim-metadata was not supplied; result is diagnostic"]}
    expected = {
        "dataset": TASK_DATASETS[task],
        "sample_count": len(references),
        "manifest_sha256": sha256_file(manifest_path),
        "protocol": f"evaluation/protocols/{task}.yaml",
        "protocol_sha256": sha256_file(PROJECT_ROOT / "evaluation" / "protocols" / f"{task}.yaml"),
        "full_test_set": True,
        "data_complete": True,
        "mock_mode": False,
    }
    identity_files = {
        "artifact_inventory_sha256": PROJECT_ROOT / "evaluation" / "artifact-inventory.json",
        "package_manifest_sha256": PROJECT_ROOT / "PACKAGE_MANIFEST.json",
    }
    for key, path in identity_files.items():
        if path.is_file():
            expected[key] = sha256_file(path)
    for key, value in expected.items():
        if metadata.get(key) != value:
            reasons.append(f"claim metadata {key!r} must equal {value!r}")
    if not str(metadata.get("split", "")).strip():
        reasons.append("claim metadata must declare a non-empty split")
    if generation is not None and bool(generation.get("config", {}).get("mock_mode", False)):
        reasons.append("mock generation is never eligible for a formal claim")
    if task == "semantic_segmentation" and any("derived_classwise_erosion" in note for note in notes):
        reasons.append("strict ISPRS claim requires provided official eroded reference masks")
    return {"eligible": not reasons, "reasons": reasons, "validated_fields": expected}


def _change_detection(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], prediction_path: Path, manifest_path: Path) -> tuple[dict[str, Any], list[str]]:
    binary_protocol = any(
        prediction.get("label_map_id") == "binary-change-v1"
        for _, prediction, _ in aligned
    )
    if binary_protocol and not all(
        prediction.get("label_map_id") == "binary-change-v1"
        for _, prediction, _ in aligned
    ):
        raise ValueError("change_detection predictions mix binary and three-class label maps")

    if binary_protocol:
        matrix = np.zeros((2, 2), dtype=np.int64)
        for _, prediction, reference in aligned:
            target = _map_levir_binary_mask(
                load_mask(reference["mask"], manifest_path),
                kind="reference",
            )
            output = _map_levir_binary_mask(
                load_mask(prediction["mask"], prediction_path),
                kind="prediction",
            )
            matrix += confusion_matrix(target, output, 2, ignore_label=-1)
        metrics = segmentation_metrics(matrix, ["background", "change"])
        metrics["_protocol_id"] = "starvision_binary_change_v1"
        metrics["_official_protocol_match"] = False
        return metrics, [
            "Current deployed protocol: binary background/change segmentation on LEVIR-MCI labels.",
            "Road and building reference labels are merged into change; this is not the LEVIR-MCI paper's background/road/building three-class protocol.",
            "Report this result only as the disclosed StarVision binary deployment protocol, never as official-paper three-class mIoU.",
        ]

    matrix = np.zeros((3, 3), dtype=np.int64)
    for _, prediction, reference in aligned:
        target = _map_levir_mask(load_mask(reference["mask"], manifest_path), kind="reference")
        output = _map_levir_mask(load_mask(prediction["mask"], prediction_path), kind="prediction")
        matrix += confusion_matrix(target, output, 3, ignore_label=reference.get("ignore_label", 255))
    return segmentation_metrics(matrix, CHANGE_CLASSES), [
        "Primary protocol: LEVIR-MCI three-class background/road/building mIoU and per-class IoU.",
        "A binary change/no-change score is not substituted for the paper protocol.",
    ]


def _map_levir_binary_mask(mask: np.ndarray, *, kind: str) -> np.ndarray:
    values = set(np.unique(mask).tolist())
    if values <= {0, 1}:
        return mask.astype(np.int64, copy=False)
    if values <= {0, 255}:
        return (mask != 0).astype(np.int64)
    if values <= {0, 1, 2} or values <= {0, 128, 255}:
        return (mask != 0).astype(np.int64)
    raise ValueError(
        f"{kind} LEVIR-MCI binary mask has unsupported labels: {sorted(values)[:10]}"
    )


def _map_levir_mask(mask: np.ndarray, *, kind: str) -> np.ndarray:
    values = set(np.unique(mask).tolist())
    if values <= {0, 1, 2}:
        return mask
    if values <= {0, 128, 255}:
        mapped = np.full(mask.shape, -1, dtype=np.int64)
        mapped[mask == 0] = 0
        mapped[mask == 128] = 1
        mapped[mask == 255] = 2
        return mapped
    raise ValueError(f"{kind} LEVIR-MCI mask has unsupported labels: {sorted(values)[:10]}")


def _captions(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> list[tuple[str, list[str], str]]:
    rows: list[tuple[str, list[str], str]] = []
    for sample_id, prediction, reference in aligned:
        refs = reference.get("references", reference.get("captions"))
        if isinstance(refs, str):
            refs = [refs]
        if not isinstance(refs, list) or not refs:
            raise ValueError(f"{sample_id}: references/captions must be a non-empty list")
        rows.append((sample_id, [str(value) for value in refs], str(prediction["caption"])))
    return rows


def _change_captioning(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], *_: Path) -> tuple[dict[str, Any], list[str]]:
    return coco_caption_metrics(_captions(aligned), cider_d=True), [
        "BLEU-1/2/3/4, METEOR, ROUGE-L and CIDEr-D are the offline caption metrics.",
    ]


def _image_captioning(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], *_: Path) -> tuple[dict[str, Any], list[str]]:
    captions = _captions(aligned)
    result = coco_caption_metrics(captions, cider_d=False)
    result["average_generated_length_words"] = statistics.fmean(len(prediction.split()) for _, _, prediction in captions)
    return result, ["No online model judge or externally generated auxiliary score is used."]


def _visual_grounding(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], *_: Path) -> tuple[dict[str, Any], list[str]]:
    ious = [horizontal_iou(prediction["bbox"], reference["bbox"]) for _, prediction, reference in aligned]
    result = grounding_metrics(ious)
    return result, ["Acc@0.5 and Acc@0.7 are reported.", "All boxes must be horizontal [x1,y1,x2,y2] in the same coordinate system."]


def _visual_qa(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], *_: Path) -> tuple[dict[str, Any], list[str]]:
    result = vqa_metrics((str(prediction["answer"]), str(reference["answer"]), str(reference.get("question_type", "unknown"))) for _, prediction, reference in aligned)
    return result, ["Only deterministic offline exact/normalized accuracy is reported; no external model judge is used."]


def _object_counting(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], *_: Path) -> tuple[dict[str, Any], list[str]]:
    predictions = [int(prediction["count"]) for _, prediction, _ in aligned]
    references = [int(reference["count"]) for _, _, reference in aligned]
    result = counting_metrics(predictions, references)
    mme = [(prediction, reference) for _, prediction, reference in aligned if reference.get("benchmark") == "MME-Real-RS" and "choice" in prediction and "choice" in reference]
    result["mme_real_rs_official_multiple_choice"] = ({"status": "computed", "accuracy": sum(str(p["choice"]).strip().casefold() == str(r["choice"]).strip().casefold() for p, r in mme) / len(mme), "samples": len(mme)} if mme else {"status": "not_computable", "reason": "no MME-Real-RS choice records supplied"})
    return result, ["MME-Real-RS official multiple-choice accuracy is a separate benchmark result."]


def _scene_classification(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], *_: Path) -> tuple[dict[str, Any], list[str]]:
    names = aligned[0][2].get("class_names")
    if not isinstance(names, list) or not names:
        raise ValueError("scene manifest rows must declare class_names")
    result = classification_metrics([int(p["label_index"]) for _, p, _ in aligned], [int(r["label_index"]) for _, _, r in aligned], [str(v) for v in names])
    result["ten_repeat_protocol"] = {"status": "single_run_only", "reason": "Use evaluation/aggregate_runs.py with 10 independently seeded run results for mean and standard deviation."}
    return result, ["A single fixed split must not be described as the paper's 10-repeat protocol."]


def _eroded_target(target: np.ndarray, class_count: int, radius: int) -> np.ndarray:
    output = np.full(target.shape, 255, dtype=np.int64)
    for class_id in range(class_count):
        binary = target == class_id
        if radius <= 0:
            interior = binary
        else:
            padded = np.pad(binary, radius, mode="constant", constant_values=False)
            windows = np.lib.stride_tricks.sliding_window_view(
                padded,
                (2 * radius + 1, 2 * radius + 1),
            )
            interior = windows.all(axis=(-2, -1))
        output[interior] = class_id
    return output


def _semantic_segmentation(aligned: list[tuple[str, dict[str, Any], dict[str, Any]]], prediction_path: Path, manifest_path: Path) -> tuple[dict[str, Any], list[str]]:
    whole = np.zeros((6, 6), dtype=np.int64)
    official = np.zeros((6, 6), dtype=np.int64)
    official_sources: set[str] = set()
    for _, prediction, reference in aligned:
        output = load_mask(prediction["mask"], prediction_path, color_map=POTSDAM_COLOR_MAP)
        target = load_mask(reference["mask"], manifest_path, color_map=POTSDAM_COLOR_MAP)
        whole += confusion_matrix(target, output, 6, ignore_label=reference.get("ignore_label", 255))
        if "official_eroded_mask" in reference:
            official_target = load_mask(reference["official_eroded_mask"], manifest_path, color_map=POTSDAM_COLOR_MAP)
            official_sources.add("provided_official_eroded_mask")
        else:
            radius = int(reference.get("erosion_radius", 3))
            official_target = _eroded_target(target, 6, radius)
            official_sources.add(f"derived_classwise_erosion_radius_{radius}")
        official += confusion_matrix(official_target, output, 6, ignore_label=255)
    whole_metrics = segmentation_metrics(whole, POTSDAM_CLASSES)
    official_metrics = segmentation_metrics(official, POTSDAM_CLASSES)
    isprs = {
        "overall_accuracy_uneroded_reference": whole_metrics["pixel_accuracy"],
        "foreground_f1": {name: official_metrics["per_class_f1"][name] for name in POTSDAM_CLASSES[:5]},
        "boundary_reference_source": sorted(official_sources),
        "eroded_boundary_confusion_matrix": official_metrics["confusion_matrix"],
    }
    notes = [
        "Whole-tile mIoU/pixel accuracy/per-class IoU and the ISPRS reporting columns are kept separate.",
        "ISPRS foreground-class F1 uses eroded-boundary references; Overall Accuracy uses the uneroded full reference.",
        "For strict leaderboard comparability, supply the official eroded reference masks instead of locally derived erosion.",
    ]
    notes.extend(f"boundary_source:{source}" for source in sorted(official_sources))
    return {"whole_tile": whole_metrics, "isprs_official_columns": isprs}, notes
