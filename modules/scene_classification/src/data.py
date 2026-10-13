"""NWPU-RESISC45 discovery, manifests, and dataset loading."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import json
import random

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from shared.manifest_utils import (
    file_sha256 as _file_sha256,
    load_jsonl as load_manifest,
    write_jsonl as _write_jsonl,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
NWPU_CLASS_NAMES = (
    "airplane", "airport", "baseball_diamond", "basketball_court", "beach",
    "bridge", "chaparral", "church", "circular_farmland", "cloud",
    "commercial_area", "dense_residential", "desert", "forest", "freeway",
    "golf_course", "ground_track_field", "harbor", "industrial_area",
    "intersection", "island", "lake", "meadow", "medium_residential",
    "mobile_home_park", "mountain", "overpass", "palace", "parking_lot",
    "railway", "railway_station", "rectangular_farmland", "river", "roundabout",
    "runway", "sea_ice", "ship", "snowberg", "sparse_residential", "stadium",
    "storage_tank", "tennis_court", "terrace", "thermal_power_station", "wetland",
)
IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)


def discover_nwpu(
    data_root: str | Path,
    *,
    strict_contract: bool = True,
) -> tuple[list[str], dict[str, list[Path]]]:
    """Discover NWPU class directories and enforce its official P0 identity."""
    root = Path(data_root).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"NWPU-RESISC45 directory not found: {root}")
    by_class: dict[str, list[Path]] = {}
    for directory in sorted(path for path in root.iterdir() if path.is_dir()):
        images = sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            by_class[directory.name] = images
    if len(by_class) < 2:
        raise ValueError("NWPU dataset must contain at least two class directories")
    counts = {len(images) for images in by_class.values()}
    if len(counts) != 1:
        raise ValueError("NWPU class directories must be balanced before splitting")
    if strict_contract:
        if tuple(sorted(by_class)) != tuple(sorted(NWPU_CLASS_NAMES)):
            missing = sorted(set(NWPU_CLASS_NAMES) - set(by_class))
            extra = sorted(set(by_class) - set(NWPU_CLASS_NAMES))
            raise ValueError(
                f"NWPU must contain the official 45 classes; missing={missing}, extra={extra}"
            )
        if counts != {700}:
            raise ValueError(f"NWPU must contain exactly 700 images per class, got {sorted(counts)}")
    return sorted(by_class), by_class


def build_nwpu_manifests(
    data_root: str | Path,
    output_dir: str | Path,
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    seed: int = 42,
    strict_contract: bool = True,
) -> dict[str, Path]:
    """Audit NWPU and write deterministic, hashed, stratified manifests."""
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1:
        raise ValueError("train_ratio and val_ratio must be in (0, 1)")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1")
    root = Path(data_root).expanduser().resolve()
    classes, by_class = discover_nwpu(root, strict_contract=strict_contract)
    file_metadata: dict[Path, dict[str, Any]] = {}
    content_groups: dict[str, list[Path]] = {}
    for paths in by_class.values():
        for image_path in paths:
            try:
                with Image.open(image_path) as source:
                    source.load()
                    width, height = source.size
                    mode = source.mode
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot decode NWPU image '{image_path}': {error}") from error
            if strict_contract:
                validate_nwpu_image_contract(
                    width=width,
                    height=height,
                    mode=mode,
                    image_path=image_path,
                )
            digest = _file_sha256(image_path)
            content_groups.setdefault(digest, []).append(image_path)
            file_metadata[image_path] = {
                "sha256": digest,
                "width": width,
                "height": height,
                "mode": mode,
            }
    conflicting_groups = [
        paths for paths in content_groups.values()
        if len({path.parent.name for path in paths}) > 1
    ]
    if conflicting_groups:
        preview = [str(path) for path in conflicting_groups[0]]
        raise ValueError(f"NWPU duplicate content has conflicting class labels: {preview}")
    records: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for class_index, class_name in enumerate(classes):
        train_count, val_count, _ = compute_split_counts(
            len(by_class[class_name]),
            train_ratio=train_ratio,
            val_ratio=val_ratio,
        )
        partitions = _split_class_without_content_leakage(
            by_class[class_name],
            file_metadata,
            targets={
                "train": train_count,
                "val": val_count,
                "test": len(by_class[class_name]) - train_count - val_count,
            },
            seed=f"{seed}:{class_name}",
        )
        if any(not partition for partition in partitions.values()):
            raise ValueError(f"Class '{class_name}' is too small for the requested split")
        for split, paths in partitions.items():
            for image_path in paths:
                relative = image_path.relative_to(root).as_posix()
                records[split].append({
                    "id": f"nwpu:{relative}",
                    "image": relative,
                    "label": class_name,
                    "class_index": class_index,
                    "split": split,
                    "duplicate_group_size": len(content_groups[file_metadata[image_path]["sha256"]]),
                    **file_metadata[image_path],
                })
    target = Path(output_dir).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    for split, rows in records.items():
        rows.sort(key=lambda row: row["id"])
        path = target / f"{split}.jsonl"
        _write_jsonl(path, rows)
        outputs[split] = path
    label_map = target / "label_map.json"
    label_map.write_text(
        json.dumps({"label_map_id": "nwpu-resisc45-v1", "classes": classes}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    outputs["label_map"] = label_map
    identity = target / "dataset_identity.json"
    identity.write_text(json.dumps({
        "dataset": "NWPU-RESISC45",
        "manifest_version": 1,
        "strict_contract": strict_contract,
        "class_count": len(classes),
        "images_per_class": len(next(iter(by_class.values()))),
        "total_images": sum(len(paths) for paths in by_class.values()),
        "seed": seed,
        "split_ratios": {
            "train": train_ratio,
            "val": val_ratio,
            "test": round(1 - train_ratio - val_ratio, 12),
        },
        "manifest_sha256": {
            split: _file_sha256(outputs[split]) for split in ("train", "val", "test")
        },
        "duplicate_content_count": sum(
            len(paths) - 1 for paths in content_groups.values() if len(paths) > 1
        ),
        "duplicate_groups": [
            {
                "sha256": digest,
                "files": [path.relative_to(root).as_posix() for path in paths],
            }
            for digest, paths in sorted(content_groups.items())
            if len(paths) > 1
        ],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    outputs["identity"] = identity
    return outputs


def validate_nwpu_image_contract(
    *,
    width: int,
    height: int,
    mode: str,
    image_path: str | Path,
) -> None:
    """Require the official 256x256 native-RGB NWPU image contract."""
    if (width, height) != (256, 256):
        raise ValueError(
            f"NWPU image must be 256x256, got {width}x{height}: {image_path}"
        )
    if mode != "RGB":
        raise ValueError(
            f"NWPU image must use native RGB mode, got {mode}: {image_path}"
        )


def _split_class_without_content_leakage(
    images: Sequence[Path],
    metadata: Mapping[Path, Mapping[str, Any]],
    *,
    targets: Mapping[str, int],
    seed: str,
) -> dict[str, list[Path]]:
    """Assign identical files to one split while preserving exact class counts."""
    grouped: dict[str, list[Path]] = {}
    for image in images:
        grouped.setdefault(str(metadata[image]["sha256"]), []).append(image)
    groups = list(grouped.values())
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)
    partitions = {split: [] for split in ("train", "val", "test")}
    remaining = {split: int(targets[split]) for split in partitions}
    for group in groups:
        eligible = [split for split, capacity in remaining.items() if capacity >= len(group)]
        if not eligible:
            raise ValueError(
                "NWPU duplicate group cannot fit the requested leakage-free split counts"
            )
        split = max(
            eligible,
            key=lambda name: (remaining[name] / max(int(targets[name]), 1), remaining[name]),
        )
        partitions[split].extend(group)
        remaining[split] -= len(group)
    if any(remaining.values()):
        raise RuntimeError(f"NWPU group-aware split did not reach exact targets: {remaining}")
    return partitions


def compute_split_counts(
    total: int,
    *,
    train_ratio: float,
    val_ratio: float,
) -> tuple[int, int, int]:
    """Convert ratios to stable per-class counts without binary-float truncation."""
    train = int(round(total * train_ratio))
    val = int(round(total * val_ratio))
    test = total - train - val
    if min(train, val, test) <= 0:
        raise ValueError("Each per-class split must contain at least one image")
    return train, val, test


def image_to_tensor(image: Image.Image, size: tuple[int, int]) -> torch.Tensor:
    """Resize and ImageNet-normalize an RGB image."""
    resized = ImageOps.fit(image.convert("RGB"), (size[1], size[0]), method=Image.Resampling.BILINEAR)
    array = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return (torch.from_numpy(array) - IMAGENET_MEAN) / IMAGENET_STD


class NWPUSceneDataset(Dataset):
    """Manifest-backed NWPU dataset with optional geometric augmentation."""
    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        data_root: str | Path,
        *,
        input_size: tuple[int, int] = (256, 256),
        augment: bool = False,
    ) -> None:
        """Store immutable records and preprocessing configuration."""
        self.records = [dict(row) for row in records]
        self.data_root = Path(data_root).expanduser().resolve()
        self.input_size = input_size
        self.augment = augment

    def __len__(self) -> int:
        """Return the number of manifest rows."""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode one image and return its class-index target."""
        row = self.records[index]
        path = self.data_root / row["image"]
        with Image.open(path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        if self.augment:
            if torch.rand(()) < 0.5:
                image = ImageOps.mirror(image)
            if torch.rand(()) < 0.5:
                image = ImageOps.flip(image)
        return image_to_tensor(image, self.input_size), torch.tensor(int(row["class_index"]), dtype=torch.long)
