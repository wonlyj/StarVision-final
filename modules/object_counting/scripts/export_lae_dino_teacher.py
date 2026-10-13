"""Export auditable LAE-DINO predictions for object-counting distillation.

The ``infer`` command is intended for an isolated official LAE-DINO
environment. It reads the already prepared VRSBench train manifest instead of
scanning the dataset, and writes raw predictions plus resource evidence.

The ``finalize`` command runs in the StarVision environment and uses the
existing external-teacher importer to create the final teacher manifest and
metadata consumed by ``scripts/audit_teacher.py`` and ``scripts/train.py``.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Sequence
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import time

from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


LAE_DINO_CLASS_SPEC = (
    {"prompt": "vehicle", "target": "vehicle"},
    {"prompt": "ship", "target": "ship"},
    {"prompt": "airplane", "target": "airplane"},
    {"prompt": "building", "target": "building"},
    {"prompt": "tennis court", "target": "tennis-court"},
    {"prompt": "harbor", "target": "harbor"},
    {"prompt": "bridge", "target": "bridge"},
    {"prompt": "storage tank", "target": "storage-tank"},
    {"prompt": "baseball diamond", "target": "baseball-diamond"},
    {"prompt": "windmill", "target": "windmill"},
    {"prompt": "ground track field", "target": "ground-track-field"},
    {"prompt": "overpass", "target": "overpass"},
    {"prompt": "basketball court", "target": "basketball-court"},
    {"prompt": "swimming pool", "target": "swimming-pool"},
    {"prompt": "stadium", "target": "stadium"},
    {"prompt": "expressway service area", "target": "expressway-service-area"},
    {"prompt": "train station", "target": "trainstation"},
    {"prompt": "roundabout", "target": "roundabout"},
    {"prompt": "airport", "target": "airport"},
    {"prompt": "expressway toll station", "target": "expressway-toll-station"},
    {"prompt": "chimney", "target": "chimney"},
    {"prompt": "soccer ball field", "target": "soccer-ball-field"},
    {"prompt": "dam", "target": "dam"},
    {"prompt": "golf field", "target": "golffield"},
    {"prompt": "helicopter", "target": "helicopter"},
    {"prompt": "container crane", "target": "container-crane"},
    {"prompt": "helipad", "target": "helipad"},
)

DEFAULT_EXPORT_THRESHOLD = 0.05
DOWNSTREAM_CONFIDENCE_THRESHOLD = 0.25
TEACHER_NAME = "LAE-DINO"
TEACHER_LICENSE = "MIT"
EXPORT_IDENTITY_KEYS = (
    "schema_version",
    "teacher_name",
    "teacher_version",
    "teacher_license",
    "checkpoint_sha256",
    "config_sha256",
    "source_manifest_sha256",
    "lae_repository_commit",
    "device",
    "score_threshold",
    "prompt",
    "class_spec",
    "full_source_images",
    "selected_images",
)


def build_text_prompt() -> str:
    """Return the custom-entity prompt in official Grounding-DINO format."""
    return " . ".join(item["prompt"] for item in LAE_DINO_CLASS_SPEC) + " ."


def build_parser() -> argparse.ArgumentParser:
    """Build the two-stage LAE-DINO exporter CLI."""
    parser = argparse.ArgumentParser(
        description="Export and finalize an auditable LAE-DINO teacher manifest"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    infer = subparsers.add_parser(
        "infer",
        help="run official LAE-DINO and export raw predictions",
    )
    infer.add_argument("--source-manifest", required=True)
    infer.add_argument("--data-root", required=True)
    infer.add_argument("--lae-dino-root", required=True)
    infer.add_argument("--config", required=True)
    infer.add_argument("--checkpoint", required=True)
    infer.add_argument("--output-dir", required=True)
    infer.add_argument("--teacher-version", required=True)
    infer.add_argument("--lae-repository-commit")
    infer.add_argument("--device", default="cuda:0")
    infer.add_argument(
        "--score-threshold",
        type=float,
        default=DEFAULT_EXPORT_THRESHOLD,
    )
    infer.add_argument("--max-images", type=int)
    infer.add_argument("--resume", action="store_true")
    infer.add_argument("--dry-run", action="store_true")

    finalize = subparsers.add_parser(
        "finalize",
        help="normalize a complete raw export into the StarVision schema",
    )
    finalize.add_argument("--raw-manifest", required=True)
    finalize.add_argument("--resource-metadata", required=True)
    finalize.add_argument("--class-map", required=True)
    finalize.add_argument("--checkpoint", required=True)
    finalize.add_argument("--output-manifest", required=True)
    finalize.add_argument("--dry-run", action="store_true")
    return parser


def export_predictions(
    *,
    source_manifest: str | Path,
    data_root: str | Path,
    lae_dino_root: str | Path,
    config: str | Path,
    checkpoint: str | Path,
    output_dir: str | Path,
    teacher_version: str,
    device: str = "cuda:0",
    score_threshold: float = DEFAULT_EXPORT_THRESHOLD,
    max_images: Optional[int] = None,
    resume: bool = False,
    inferencer: Any = None,
    synchronize: Optional[Callable[[], None]] = None,
    peak_memory_mb: Optional[Callable[[], float]] = None,
    repository_commit: Optional[str] = None,
    inferencer_factory: Optional[Callable[..., Any]] = None,
) -> Dict[str, Any]:
    """Run manifest-aligned inference and write resumable export evidence."""
    source_path = _require_file(source_manifest, "source manifest")
    root = _require_directory(data_root, "data root")
    repository = _require_directory(lae_dino_root, "LAE-DINO repository")
    config_path = _require_file(config, "LAE-DINO config")
    checkpoint_path = _require_file(checkpoint, "LAE-DINO checkpoint")
    version = str(teacher_version).strip()
    if not version or version.lower() == "unknown":
        raise ValueError("teacher_version must be explicit")
    threshold = float(score_threshold)
    if not 0.0 <= threshold <= DOWNSTREAM_CONFIDENCE_THRESHOLD:
        raise ValueError(
            "score_threshold must be in [0, 0.25] so downstream filtering "
            "remains reproducible"
        )
    if max_images is not None and int(max_images) <= 0:
        raise ValueError("max_images must be positive")

    source_records = _load_source_manifest(source_path)
    full_source_images = len(source_records)
    selected_records = (
        source_records[: int(max_images)] if max_images is not None else source_records
    )
    if not selected_records:
        raise ValueError("source manifest contains no records")

    commit = repository_commit or _git_commit(repository)
    if not _is_git_sha(commit):
        raise ValueError("LAE-DINO repository commit must be a 40-character Git SHA")

    destination = Path(output_dir).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    partial_path = destination / "lae_dino_raw.partial.jsonl"
    raw_path = destination / "lae_dino_raw.jsonl"
    state_path = destination / "export_state.json"
    resources_path = destination / "teacher_resources.json"
    class_map_path = destination / "lae_dino_class_map.json"

    identity = {
        "schema_version": "1.0",
        "teacher_name": TEACHER_NAME,
        "teacher_version": version,
        "teacher_license": TEACHER_LICENSE,
        "checkpoint_sha256": _sha256(checkpoint_path),
        "config_sha256": _sha256(config_path),
        "source_manifest_sha256": _sha256(source_path),
        "lae_repository_commit": commit,
        "device": str(device),
        "score_threshold": threshold,
        "prompt": build_text_prompt(),
        "class_spec": list(LAE_DINO_CLASS_SPEC),
        "full_source_images": full_source_images,
        "selected_images": len(selected_records),
    }
    identity_sha256 = _json_sha256(identity)

    start_index = 0
    elapsed_before = 0.0
    if resume:
        if not state_path.is_file() or not partial_path.is_file():
            raise ValueError("resume requires export_state.json and partial manifest")
        previous = json.loads(state_path.read_text(encoding="utf-8"))
        if previous.get("identity_sha256") != identity_sha256:
            raise ValueError("resume identity differs from the existing export")
        partial_records = _load_jsonl(partial_path)
        _validate_resume_prefix(partial_records, selected_records)
        start_index = len(partial_records)
        elapsed_before = float(previous.get("inference_seconds", 0.0))
    else:
        occupied = [
            path
            for path in (state_path, partial_path, raw_path, resources_path)
            if path.exists()
        ]
        if occupied:
            raise FileExistsError(
                "output directory already contains exporter state; use --resume "
                "only for the same incomplete identity"
            )
        partial_path.touch()

    state = {
        **identity,
        "identity_sha256": identity_sha256,
        "status": "running",
        "completed_images": start_index,
        "inference_seconds": elapsed_before,
    }
    _write_json_atomic(state_path, state)

    elapsed = elapsed_before
    boxes_written = sum(
        len(record.get("boxes", [])) for record in _load_jsonl(partial_path)
    )
    try:
        if inferencer is None:
            factory = inferencer_factory or _create_inferencer
            inferencer = factory(
                repository=repository,
                config=config_path,
                checkpoint=checkpoint_path,
                device=str(device),
            )
        if synchronize is None or peak_memory_mb is None:
            default_sync, default_peak = _cuda_resource_hooks(str(device))
            synchronize = synchronize or default_sync
            peak_memory_mb = peak_memory_mb or default_peak
        with partial_path.open("a", encoding="utf-8") as handle:
            for index in range(start_index, len(selected_records)):
                source = selected_records[index]
                image_path = _resolve_image(root, source["image"])
                with Image.open(image_path) as image:
                    width, height = image.size
                synchronize()
                started = time.perf_counter()
                result = inferencer(
                    inputs=str(image_path),
                    texts=build_text_prompt(),
                    custom_entities=True,
                    batch_size=1,
                    no_save_vis=True,
                    no_save_pred=True,
                    return_datasamples=False,
                    pred_score_thr=threshold,
                )
                synchronize()
                elapsed += time.perf_counter() - started
                prediction = _single_prediction(result)
                boxes, labels, scores = _normalize_prediction(
                    prediction,
                    image_width=width,
                    image_height=height,
                    score_threshold=threshold,
                )
                record = {
                    "sample_id": source.get(
                        "sample_id",
                        f"lae-dino/{index:08d}",
                    ),
                    "image": source["image"],
                    "boxes": boxes,
                    "labels": labels,
                    "scores": scores,
                    "source": "lae_dino_raw_predictions",
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                boxes_written += len(boxes)
                state.update({
                    "completed_images": index + 1,
                    "inference_seconds": elapsed,
                    "peak_cuda_memory_mb": float(peak_memory_mb()),
                })
                _write_json_atomic(state_path, state)
    except (Exception, KeyboardInterrupt) as error:
        state.update({
            "status": "failed",
            "error_type": type(error).__name__,
            "error": str(error),
            "inference_seconds": elapsed,
        })
        _write_json_atomic(state_path, state)
        raise

    partial_path.replace(raw_path)
    complete = len(selected_records) == full_source_images
    class_mapping = {
        str(index): item["target"]
        for index, item in enumerate(LAE_DINO_CLASS_SPEC)
    }
    _write_json_atomic(class_map_path, class_mapping)
    resources = {
        **identity,
        "identity_sha256": identity_sha256,
        "complete": complete,
        "images": len(selected_records),
        "boxes": boxes_written,
        "inference_seconds": elapsed,
        "peak_cuda_memory_mb": float(peak_memory_mb()),
        "raw_manifest_sha256": _sha256(raw_path),
        "class_map_sha256": _sha256(class_map_path),
    }
    _write_json_atomic(resources_path, resources)
    state.update({
        "status": "complete" if complete else "partial_smoke",
        "complete": complete,
        "completed_images": len(selected_records),
        "inference_seconds": elapsed,
        "raw_manifest_sha256": resources["raw_manifest_sha256"],
    })
    _write_json_atomic(state_path, state)
    return {
        "raw_manifest": str(raw_path),
        "resource_metadata": str(resources_path),
        "class_map": str(class_map_path),
        "state": str(state_path),
        "images": len(selected_records),
        "boxes": boxes_written,
        "complete": complete,
    }


def finalize_teacher_manifest(
    *,
    raw_manifest: str | Path,
    resource_metadata: str | Path,
    class_map: str | Path,
    checkpoint: str | Path,
    output_manifest: str | Path,
) -> Dict[str, Any]:
    """Validate export identity and create the teacher-audit inputs."""
    raw_path = _require_file(raw_manifest, "raw LAE-DINO manifest")
    resources_path = _require_file(resource_metadata, "teacher resource metadata")
    class_map_path = _require_file(class_map, "LAE-DINO class map")
    checkpoint_path = _require_file(checkpoint, "LAE-DINO checkpoint")
    resources = json.loads(resources_path.read_text(encoding="utf-8"))
    if not isinstance(resources, dict) or resources.get("complete") is not True:
        raise ValueError("teacher export is incomplete and cannot be finalized")
    try:
        export_identity = {
            key: resources[key]
            for key in EXPORT_IDENTITY_KEYS
        }
    except KeyError as error:
        raise ValueError(
            f"teacher resource metadata is missing identity field: {error.args[0]}"
        ) from error
    if resources.get("identity_sha256") != _json_sha256(export_identity):
        raise ValueError("export identity SHA256 differs from resource metadata")
    if resources.get("raw_manifest_sha256") != _sha256(raw_path):
        raise ValueError("raw manifest SHA256 differs from resource metadata")
    if resources.get("class_map_sha256") != _sha256(class_map_path):
        raise ValueError("class map SHA256 differs from resource metadata")
    if resources.get("checkpoint_sha256") != _sha256(checkpoint_path):
        raise ValueError("checkpoint SHA256 differs from resource metadata")
    for key, expected in (
        ("teacher_name", TEACHER_NAME),
        ("teacher_license", TEACHER_LICENSE),
    ):
        if resources.get(key) != expected:
            raise ValueError(f"teacher resource metadata has invalid {key}")
    if not str(resources.get("teacher_version", "")).strip():
        raise ValueError("teacher resource metadata is missing teacher_version")
    raw_records = _load_jsonl(raw_path)
    if int(resources.get("images", -1)) != len(raw_records):
        raise ValueError("teacher resource image count differs from raw manifest")

    from modules.object_counting.scripts.prepare_data import (
        import_external_teacher_manifest,
    )

    result = import_external_teacher_manifest(
        source_manifest=raw_path,
        output_manifest=output_manifest,
        teacher_checkpoint=str(checkpoint_path),
        teacher_name=str(resources["teacher_name"]),
        teacher_version=str(resources["teacher_version"]),
        teacher_license=str(resources["teacher_license"]),
        teacher_resource_metadata=str(resources_path),
        teacher_class_map=str(class_map_path),
    )
    final_metadata = json.loads(Path(result["metadata"]).read_text(encoding="utf-8"))
    for key in ("teacher_name", "teacher_version", "checkpoint_sha256"):
        if str(final_metadata.get(key, "")) != str(resources.get(key, "")):
            raise RuntimeError(f"final teacher metadata identity mismatch: {key}")
    return result


def _load_source_manifest(path: Path) -> list[Dict[str, Any]]:
    records = _load_jsonl(path)
    seen_images: set[str] = set()
    seen_sample_ids: set[str] = set()
    normalized = []
    for index, record in enumerate(records):
        image = str(record.get("image", "")).replace("\\", "/").strip()
        sample_id = str(record.get("sample_id", "")).strip()
        if not image:
            raise ValueError(f"source manifest record {index} has an empty image")
        if not sample_id:
            raise ValueError(f"source manifest record {index} has an empty sample_id")
        if image in seen_images:
            raise ValueError(f"source manifest contains duplicate image '{image}'")
        if sample_id in seen_sample_ids:
            raise ValueError(
                f"source manifest contains duplicate sample_id '{sample_id}'"
            )
        seen_images.add(image)
        seen_sample_ids.add(sample_id)
        item = dict(record)
        item["image"] = image
        item["sample_id"] = sample_id
        normalized.append(item)
    return normalized


def _load_jsonl(path: Path) -> list[Dict[str, Any]]:
    records: list[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"invalid JSONL at {path}:{line_number}: {error}"
                ) from error
            if not isinstance(record, dict):
                raise ValueError(f"JSONL record must be an object: {path}:{line_number}")
            records.append(record)
    return records


def _validate_resume_prefix(
    partial_records: Sequence[Dict[str, Any]],
    source_records: Sequence[Dict[str, Any]],
) -> None:
    if len(partial_records) > len(source_records):
        raise ValueError("partial manifest is longer than the source manifest")
    for index, partial in enumerate(partial_records):
        source = source_records[index]
        if (
            str(partial.get("image", "")).replace("\\", "/") != source["image"]
            or str(partial.get("sample_id", "")) != source["sample_id"]
        ):
            raise ValueError(
                f"partial manifest is not a valid source prefix at record {index}"
            )


def _single_prediction(result: Any) -> Dict[str, Any]:
    if not isinstance(result, dict):
        raise ValueError("LAE-DINO inferencer returned a non-object result")
    predictions = result.get("predictions")
    if not isinstance(predictions, list) or len(predictions) != 1:
        raise ValueError("LAE-DINO inferencer must return exactly one prediction")
    prediction = predictions[0]
    if not isinstance(prediction, dict):
        raise ValueError("LAE-DINO prediction must be an object")
    return prediction


def _normalize_prediction(
    prediction: Dict[str, Any],
    *,
    image_width: int,
    image_height: int,
    score_threshold: float,
) -> tuple[list[list[float]], list[int], list[float]]:
    boxes = prediction.get("bboxes", [])
    labels = prediction.get("labels", [])
    scores = prediction.get("scores", [])
    if len(boxes) != len(labels) or len(scores) != len(labels):
        raise ValueError("LAE-DINO boxes, labels, and scores lengths differ")
    if image_width <= 0 or image_height <= 0:
        raise ValueError("input image dimensions must be positive")

    normalized_boxes: list[list[float]] = []
    normalized_labels: list[int] = []
    normalized_scores: list[float] = []
    for box, raw_label, raw_score in zip(boxes, labels, scores):
        label = int(raw_label)
        if not 0 <= label < len(LAE_DINO_CLASS_SPEC):
            raise ValueError(
                f"prediction label {label} is outside LAE-DINO prompt vocabulary"
            )
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError("LAE-DINO prediction score must be finite")
        if score < float(score_threshold):
            continue
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            raise ValueError("LAE-DINO bbox must contain four coordinates")
        coordinates = [float(value) for value in box]
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("LAE-DINO bbox coordinates must be finite")
        x1, y1, x2, y2 = coordinates
        x1 = min(float(image_width), max(0.0, x1))
        y1 = min(float(image_height), max(0.0, y1))
        x2 = min(float(image_width), max(0.0, x2))
        y2 = min(float(image_height), max(0.0, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        normalized_boxes.append([
            x1 / image_width,
            y1 / image_height,
            x2 / image_width,
            y2 / image_height,
        ])
        normalized_labels.append(label)
        normalized_scores.append(min(1.0, max(0.0, score)))
    return normalized_boxes, normalized_labels, normalized_scores


def _resolve_image(data_root: Path, image: str) -> Path:
    root = data_root.resolve()
    candidate = (root / str(image)).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as error:
        raise ValueError(f"image escapes data root: {image}") from error
    if not candidate.is_file():
        raise FileNotFoundError(f"manifest image not found: {candidate}")
    return candidate


def _create_inferencer(
    *,
    repository: Path,
    config: Path,
    checkpoint: Path,
    device: str,
) -> Any:
    source_root = repository / "mmdetection_lae"
    if not source_root.is_dir():
        raise FileNotFoundError(
            f"official LAE-DINO mmdetection_lae directory not found: {source_root}"
        )
    if str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
    try:
        from mmengine import Config
        from mmdet.apis import DetInferencer
        from mmdet.utils.misc import get_test_pipeline_cfg
    except ImportError as error:
        raise RuntimeError(
            "LAE-DINO dependencies are unavailable; run infer in the isolated "
            "official Python 3.8/MMDetection environment"
        ) from error
    previous_working_directory = Path.cwd()
    try:
        os.chdir(source_root)
        model_config = Config.fromfile(str(config))
        pipeline_config = deepcopy(get_test_pipeline_cfg(model_config))
        if not isinstance(pipeline_config, (list, tuple)):
            raise TypeError("LAE-DINO test pipeline must be a sequence")
        inference_pipeline = [
            transform
            for transform in pipeline_config
            if transform.get("type") != "LoadAnnotations"
        ]
        if not inference_pipeline:
            raise ValueError("LAE-DINO inference pipeline is empty")
        model_config.test_dataloader.dataset.pipeline = inference_pipeline
        return DetInferencer(
            model=model_config,
            weights=str(checkpoint),
            device=device,
            palette="random",
        )
    finally:
        os.chdir(previous_working_directory)


def _cuda_resource_hooks(
    device: str,
) -> tuple[Callable[[], None], Callable[[], float]]:
    if not str(device).startswith("cuda"):
        return (lambda: None), (lambda: 0.0)
    try:
        import torch
    except ImportError as error:
        raise RuntimeError("CUDA export requires PyTorch") from error
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA device requested but unavailable: {device}")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    return (
        lambda: torch.cuda.synchronize(device),
        lambda: float(torch.cuda.max_memory_allocated(device) / (1024**2)),
    )


def _git_commit(repository: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-C", str(repository), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as error:
        raise ValueError(
            "unable to determine LAE-DINO repository commit; pass "
            "--lae-repository-commit explicitly"
        ) from error
    return result.stdout.strip()


def _is_git_sha(value: str) -> bool:
    text = str(value).strip()
    return len(text) == 40 and all(character in "0123456789abcdefABCDEF" for character in text)


def _require_file(path: str | Path, description: str) -> Path:
    candidate = Path(path).expanduser().resolve()
    if not candidate.is_file():
        raise FileNotFoundError(f"{description} not found: {candidate}")
    return candidate


def _require_directory(path: str | Path, description: str) -> Path:
    candidate = Path(path).expanduser().resolve()
    if not candidate.is_dir():
        raise FileNotFoundError(f"{description} not found: {candidate}")
    return candidate


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(payload: Dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(path)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the LAE-DINO export or finalization command."""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "infer":
            plan = {
                "command": "infer",
                "source_manifest": args.source_manifest,
                "data_root": args.data_root,
                "lae_dino_root": args.lae_dino_root,
                "config": args.config,
                "checkpoint": args.checkpoint,
                "output_dir": args.output_dir,
                "teacher_version": args.teacher_version,
                "device": args.device,
                "score_threshold": args.score_threshold,
                "max_images": args.max_images,
                "resume": bool(args.resume),
            }
            if args.dry_run:
                _emit_json(plan)
                return 0
            result = export_predictions(
                source_manifest=args.source_manifest,
                data_root=args.data_root,
                lae_dino_root=args.lae_dino_root,
                config=args.config,
                checkpoint=args.checkpoint,
                output_dir=args.output_dir,
                teacher_version=args.teacher_version,
                device=args.device,
                score_threshold=args.score_threshold,
                max_images=args.max_images,
                resume=args.resume,
                repository_commit=args.lae_repository_commit,
            )
        else:
            plan = {
                "command": "finalize",
                "raw_manifest": args.raw_manifest,
                "resource_metadata": args.resource_metadata,
                "class_map": args.class_map,
                "checkpoint": args.checkpoint,
                "output_manifest": args.output_manifest,
            }
            if args.dry_run:
                _emit_json(plan)
                return 0
            result = finalize_teacher_manifest(
                raw_manifest=args.raw_manifest,
                resource_metadata=args.resource_metadata,
                class_map=args.class_map,
                checkpoint=args.checkpoint,
                output_manifest=args.output_manifest,
            )
        _emit_json(result)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        sys.stderr.write(f"[object_counting LAE-DINO exporter] {error}\n")
        return 2


def _emit_json(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
