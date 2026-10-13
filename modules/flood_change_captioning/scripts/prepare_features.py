"""Build an identity-bound Qwen visual-token cache for R1-R3 evidence training."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Sequence

from modules.flood_change_captioning.src.feature_store import FeatureCacheWriter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Extract paired Qwen visual tokens for flood evidence training")
    parser.add_argument("--manifest", help="frozen R0 manifest.jsonl")
    parser.add_argument("--r0-identity", help="matching R0 dataset-identity.json")
    parser.add_argument("--data-root", help="RSCC data root for EBD logical paths")
    parser.add_argument("--derived-xbd-root", help="validated derived xBD parts root")
    parser.add_argument("--base-model", help="local Qwen2-VL base model directory")
    parser.add_argument("--output", help="feature cache directory destination")
    parser.add_argument("--shard-size", type=int, default=32, help="paired records per on-disk cache shard")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps({"stage": "R0.5", "action": "prepare_features", "writes": False, "base_loads": 0}))
        return 0
    required = ("manifest", "r0_identity", "data_root", "derived_xbd_root", "base_model", "output")
    missing = [f"--{name.replace('_', '-')}" for name in required if not getattr(args, name)]
    if missing:
        print(f"[prepare_features] required: {', '.join(missing)}")
        return 2
    try:
        _prepare_features(
            manifest_path=Path(args.manifest), identity_path=Path(args.r0_identity), data_root=Path(args.data_root),
            derived_xbd_root=Path(args.derived_xbd_root), base_model=Path(args.base_model), output_path=Path(args.output),
            device=args.device, shard_size=args.shard_size,
        )
        return 0
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"[prepare_features] {error}")
        return 2


def _prepare_features(*, manifest_path: Path, identity_path: Path, data_root: Path, derived_xbd_root: Path,
                      base_model: Path, output_path: Path, device: str, shard_size: int = 32) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

    manifest_bytes = manifest_path.read_bytes()
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if identity.get("manifest_sha256") != manifest_hash:
        raise ValueError("R0 identity does not match manifest")
    if not base_model.is_dir():
        raise ValueError(f"base model directory not found: {base_model}")
    rows = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    sample_ids = [str(row["sample_id"]) for row in rows]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("frozen manifest contains duplicate sample ids")
    writer = FeatureCacheWriter(
        output_path, manifest_sha256=manifest_hash, base_model_id=str(base_model.resolve()), shard_size=shard_size,
    )
    if writer.is_complete_for(sample_ids):
        return
    processor = AutoProcessor.from_pretrained(str(base_model), local_files_only=True)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(base_model), local_files_only=True, torch_dtype=torch.bfloat16, device_map=device,
    ).eval()
    for row in rows:
        if str(row["sample_id"]) in writer.record_ids:
            continue
        with Image.open(_resolve_image(row["image_t1"], data_root, derived_xbd_root)) as first, Image.open(
            _resolve_image(row["image_t2"], data_root, derived_xbd_root)
        ) as second:
            first_batch = processor(images=first.convert("RGB"), return_tensors="pt").to(model.device)
            second_batch = processor(images=second.convert("RGB"), return_tensors="pt").to(model.device)
        with torch.inference_mode():
            first_features = model.get_image_features(**first_batch)[0].detach().to(device="cpu", dtype=torch.float16)
            second_features = model.get_image_features(**second_batch)[0].detach().to(device="cpu", dtype=torch.float16)
        grid = _grid_size(first_batch["image_grid_thw"], model)
        if first_features.shape != second_features.shape:
            raise ValueError(f"paired feature shape mismatch: {row['sample_id']}")
        writer.add(row["sample_id"], {"t1": first_features, "t2": second_features, "grid_size": grid})
        del first_features, second_features, first_batch, second_batch
    writer.finalize(expected_sample_ids=sample_ids)


def _resolve_image(logical: str, data_root: Path, derived_xbd_root: Path) -> Path:
    path = Path(logical)
    if path.parts[0] == "EBD":
        return data_root / path
    if len(path.parts) >= 3 and path.parts[0] == "xBD":
        return derived_xbd_root / path.parts[1] / Path(*path.parts[2:])
    raise ValueError(f"unsupported logical image path: {logical}")


def _grid_size(image_grid_thw: object, model: object) -> list[int]:
    # get_image_features returns raw patch embeddings (spatial merge not applied),
    # so grid_size must be the raw grid, not the merged grid.
    values = image_grid_thw[0].tolist()
    return [int(values[1]), int(values[2])]


if __name__ == "__main__":
    raise SystemExit(main())
