"""Export raw Change-Agent/MCI segmentation logits for real distillation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional, Sequence
import argparse
import hashlib
import json
import os
import sys

import numpy as np


MEAN = np.asarray([0.39073, 0.38623, 0.32989], dtype=np.float32) * 255.0
STD = np.asarray([0.15329, 0.14628, 0.13648], dtype=np.float32) * 255.0
SOURCE_FILES = (
    "predict.py",
    "data/LEVIR_MCI.py",
    "model/model_encoder_att.py",
    "model/segformer.py",
    "model/pretrained/mit_b1.pth",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Export Change-Agent raw [background, road, building] logits"
    )
    parser.add_argument("--train-jsonl", required=True)
    parser.add_argument("--teacher-repo", required=True)
    parser.add_argument("--teacher-checkpoint", required=True)
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--logits-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    teacher_repo = Path(args.teacher_repo).expanduser().resolve()
    checkpoint = Path(args.teacher_checkpoint).expanduser().resolve()
    manifest = Path(args.train_jsonl).expanduser().resolve()
    plan = {
        "action": "export_change_agent_logits",
        "module": "change_detection",
        "teacher_repo": str(teacher_repo),
        "teacher_checkpoint": str(checkpoint),
        "train_jsonl": str(manifest),
        "output_jsonl": str(Path(args.output_jsonl).expanduser().resolve()),
        "logits_dir": str(Path(args.logits_dir).expanduser().resolve()),
        "device": args.device,
        "teacher_classes": ["background", "road", "building"],
        "output_kind": "raw_logits",
    }
    if args.dry_run:
        print_json(plan)
        return 0
    try:
        require_file(manifest, "training manifest")
        require_file(checkpoint, "teacher checkpoint")
        identity = teacher_identity(teacher_repo, checkpoint)
        records = load_input_records(manifest)
        teacher = ChangeAgentTeacher(teacher_repo, checkpoint, args.device)
        summary = export_records(
            records,
            teacher.predict,
            Path(args.output_jsonl).expanduser().resolve(),
            Path(args.logits_dir).expanduser().resolve(),
            identity,
        )
        print_json({**plan, **summary, **identity})
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def preprocess_pair(
    image_t1: Path,
    image_t2: Path,
    size: tuple[int, int] = (256, 256),
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduce Change-Agent preprocessing, resizing before CHW transpose."""
    from PIL import Image

    arrays = []
    for path in (image_t1, image_t2):
        require_file(path, "teacher input image")
        with Image.open(path) as image:
            rgb = image.convert("RGB")
            resampling = getattr(Image, "Resampling", Image).BILINEAR
            rgb = rgb.resize((size[1], size[0]), resampling)
            array = np.asarray(rgb, dtype=np.float32)
        array = (array - MEAN.reshape(1, 1, 3)) / STD.reshape(1, 1, 3)
        arrays.append(np.ascontiguousarray(array.transpose(2, 0, 1)[None, ...]))
    return arrays[0], arrays[1]


class ChangeAgentTeacher:
    """Minimal Change-Agent detection-only loader; caption decoder is omitted."""

    def __init__(self, repo: Path, checkpoint: Path, device: str):
        import torch

        if not repo.is_dir():
            raise FileNotFoundError(f"teacher repo not found: {repo}")
        require_file(checkpoint, "teacher checkpoint")
        repo_value = str(repo)
        if repo_value not in sys.path:
            sys.path.insert(0, repo_value)
        try:
            from model.model_encoder_att import AttentiveEncoder, Encoder
        except Exception as exc:
            raise RuntimeError(
                "failed to import Change-Agent; install torch, torchvision, timm, and einops"
            ) from exc

        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA device requested for teacher but CUDA is unavailable")
        self.device = torch.device(device)
        state = torch.load(
            checkpoint,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if not isinstance(state, dict):
            raise ValueError("teacher checkpoint must contain a state dictionary")
        self.encoder = Encoder("segformer-mit_b1")
        self.encoder_trans = AttentiveEncoder(
            train_stage=None,
            n_layers=3,
            feature_size=[16, 16, 512],
            heads=8,
            dropout=0.1,
        )
        self.encoder.load_state_dict(state["encoder_dict"])
        self.encoder_trans.load_state_dict(state["encoder_trans_dict"], strict=False)
        self.encoder.eval().to(self.device)
        self.encoder_trans.eval().to(self.device)

    def predict(self, image_t1: Path, image_t2: Path) -> np.ndarray:
        import torch

        array_t1, array_t2 = preprocess_pair(image_t1, image_t2)
        tensor_t1 = torch.from_numpy(array_t1).to(self.device)
        tensor_t2 = torch.from_numpy(array_t2).to(self.device)
        with torch.inference_mode():
            features_t1, features_t2 = self.encoder(tensor_t1, tensor_t2)
            _, _, raw_logits = self.encoder_trans(features_t1, features_t2)
        values = raw_logits[0].detach().float().cpu().numpy()
        return validate_raw_logits(values, image_t1.stem)


def export_records(
    records: Sequence[dict[str, Any]],
    predict: Callable[[Path, Path], np.ndarray],
    output_jsonl: Path,
    logits_dir: Path,
    identity: dict[str, Any],
) -> dict[str, int]:
    """Export raw logits atomically and reuse only valid matching outputs."""
    if not records:
        raise ValueError("no teacher input records")
    logits_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    exported = reused = 0
    seen: set[str] = set()
    for index, record in enumerate(records, 1):
        sample_id = str(record.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"teacher input row {index} must include id")
        if sample_id in seen:
            raise ValueError(f"duplicate teacher input id: {sample_id}")
        seen.add(sample_id)
        image_t1 = Path(str(record.get("image_t1", ""))).expanduser().resolve()
        image_t2 = Path(str(record.get("image_t2", ""))).expanduser().resolve()
        image_t1_sha256 = file_sha256(image_t1)
        image_t2_sha256 = file_sha256(image_t2)
        cache_identity = json.dumps(
            {
                "id": sample_id,
                "image_t1_sha256": image_t1_sha256,
                "image_t2_sha256": image_t2_sha256,
                "teacher": identity,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        safe_id = hashlib.sha256(cache_identity).hexdigest()[:24]
        logits_path = logits_dir / f"{safe_id}.npy"
        values = None
        if logits_path.is_file():
            try:
                values = validate_raw_logits(
                    np.load(logits_path, allow_pickle=False),
                    sample_id,
                )
                reused += 1
            except (OSError, ValueError):
                values = None
        if values is None:
            values = validate_raw_logits(predict(image_t1, image_t2), sample_id)
            atomic_save_npy(logits_path, values)
            exported += 1
        rows.append({
            "id": sample_id,
            "teacher_logits": str(logits_path.resolve()),
            "shape": list(values.shape),
            "dtype": str(values.dtype),
            "sha256": file_sha256(logits_path),
            "image_t1_sha256": image_t1_sha256,
            "image_t2_sha256": image_t2_sha256,
            **identity,
        })
    atomic_write_jsonl(output_jsonl, rows)
    return {"exported": exported, "reused": reused, "samples": len(rows)}


def validate_raw_logits(values: np.ndarray, sample_id: str) -> np.ndarray:
    """Require finite float32 [3,H,W] pre-softmax teacher output."""
    values = np.asarray(values)
    if values.ndim != 3 or values.shape[0] != 3:
        raise ValueError(
            f"raw teacher logits for {sample_id} must have shape [3,H,W], got {values.shape}"
        )
    values = values.astype(np.float32, copy=False)
    if not np.isfinite(values).all():
        raise ValueError(f"raw teacher logits for {sample_id} contain NaN or Inf")
    return np.ascontiguousarray(values)


def load_input_records(manifest: Path) -> list[dict[str, Any]]:
    """Load strict teacher inputs and resolve image paths from the manifest."""
    rows = []
    for line_number, line in enumerate(manifest.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        sample_id = str(row.get("id", "")).strip()
        if not sample_id:
            raise ValueError(f"teacher input row {line_number} must include id")
        resolved = {**row, "id": sample_id}
        for field in ("image_t1", "image_t2"):
            value = row.get(field)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"teacher input row {line_number} must include {field}")
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = manifest.parent / path
            require_file(path.resolve(), field)
            resolved[field] = str(path.resolve())
        rows.append(resolved)
    if not rows:
        raise ValueError(f"empty teacher input manifest: {manifest}")
    return rows


def teacher_identity(repo: Path, checkpoint: Path) -> dict[str, Any]:
    """Bind teacher outputs to exact checkpoint and relevant source files."""
    source_hashes = {}
    for relative in SOURCE_FILES:
        path = repo / relative
        require_file(path, "teacher source")
        source_hashes[relative] = file_sha256(path)
    return {
        "teacher_checkpoint_sha256": file_sha256(checkpoint),
        "source_sha256": source_hashes,
        "preprocessing": "change-agent-mci-256-v1",
        "output_kind": "raw_logits",
        "class_names": ["background", "road", "building"],
    }


def atomic_save_npy(path: Path, values: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def atomic_write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def file_sha256(path: Path) -> str:
    require_file(path, "hash input")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} not found: {path}")


def print_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    raise SystemExit(main())
