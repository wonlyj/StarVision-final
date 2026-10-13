"""Potsdam palette validation, LOGCAN-compatible repair, and manifests."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
from hashlib import sha256
import json
import random
import re

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

from shared.manifest_utils import (
    file_sha256 as _file_sha256,
    load_jsonl as load_manifest,
    write_jsonl as _write_jsonl,
)


ISPRS_CLASS_NAMES = (
    "impervious_surface",
    "building",
    "low_vegetation",
    "tree",
    "car",
    "clutter_background",
)
ISPRS_PALETTE = (
    (255, 255, 255),
    (0, 0, 255),
    (0, 255, 255),
    (0, 255, 0),
    (255, 255, 0),
    (255, 0, 0),
)
POTSDAM_LABEL_MAP_ID = "isprs-potsdam-6class-v1"
_PATCH_RE = re.compile(r"^top_potsdam_(\d+_\d+)_RGB_(\d+)\.(?:tif|tiff)$", re.IGNORECASE)


def legacy_logcan_starts(length: int, *, patch_size: int = 1024, stride: int = 512) -> list[int]:
    """Reproduce LOGCAN++ edge clamping, including duplicate border windows."""
    if length < patch_size:
        raise ValueError("source tile is smaller than patch_size")
    if patch_size <= 0 or stride <= 0:
        raise ValueError("patch_size and stride must be positive")
    return [min(position, length - patch_size) for position in range(0, length, stride)]


def legacy_logcan_windows(
    width: int,
    height: int,
    *,
    patch_size: int = 1024,
    stride: int = 512,
) -> list[tuple[int, int, int, int]]:
    """Return row-major legacy windows matching LOGCAN patch indices."""
    xs = legacy_logcan_starts(width, patch_size=patch_size, stride=stride)
    ys = legacy_logcan_starts(height, patch_size=patch_size, stride=stride)
    return [(x, y, x + patch_size, y + patch_size) for y in ys for x in xs]


def rgb_mask_to_index(mask: np.ndarray, *, allow_black_ignore: bool = False) -> np.ndarray:
    """Convert the official ISPRS RGB palette to class indices."""
    array = np.asarray(mask)
    if array.ndim != 3 or array.shape[2] < 3:
        raise ValueError("RGB label mask must have shape [height, width, 3]")
    rgb = array[:, :, :3].astype(np.uint8, copy=False)
    result = np.full(rgb.shape[:2], 255, dtype=np.uint8)
    known = np.zeros(rgb.shape[:2], dtype=bool)
    for class_index, color in enumerate(ISPRS_PALETTE):
        selected = np.all(rgb == color, axis=2)
        result[selected] = class_index
        known |= selected
    if allow_black_ignore:
        black = np.all(rgb == (0, 0, 0), axis=2)
        known |= black
    if not bool(known.all()):
        unknown = np.unique(rgb[~known].reshape(-1, 3), axis=0)
        preview = [tuple(int(value) for value in row) for row in unknown[:10]]
        raise ValueError(f"Label mask contains unknown RGB colors: {preview}")
    return result


def _discover_processed_patches(processed_root: Path) -> dict[str, list[tuple[int, Path]]]:
    directory = processed_root / "train" / "images_1024"
    if not directory.is_dir():
        raise FileNotFoundError(f"Processed Potsdam images not found: {directory}")
    by_tile: dict[str, list[tuple[int, Path]]] = {}
    for path in directory.iterdir():
        match = _PATCH_RE.match(path.name)
        if match:
            by_tile.setdefault(match.group(1), []).append((int(match.group(2)), path))
    if not by_tile:
        raise ValueError("No LOGCAN-style Potsdam image patches were discovered")
    for rows in by_tile.values():
        rows.sort(key=lambda item: item[0])
    return dict(sorted(by_tile.items()))


def build_potsdam_manifests(
    processed_root: str | Path,
    participant_labels_root: str | Path,
    output_root: str | Path,
    *,
    repair_tiles: Sequence[str] = ("4_12", "6_7"),
    val_tiles: Sequence[str] | None = None,
    val_tile_count: int = 4,
    seed: int = 42,
    patch_size: int = 1024,
    stride: int = 512,
) -> dict[str, Path]:
    """Create a non-destructive repaired-mask overlay and tile-grouped manifests."""
    processed = Path(processed_root).expanduser().resolve()
    labels = Path(participant_labels_root).expanduser().resolve()
    target = Path(output_root).expanduser().resolve()
    by_tile = _discover_processed_patches(processed)
    available_tiles = list(by_tile)
    source_metadata: dict[str, dict[str, Any]] = {}
    windows_by_tile: dict[str, list[tuple[int, int, int, int]]] = {}
    for tile_id in available_tiles:
        source_label = labels / f"top_potsdam_{tile_id}_label.tif"
        if not source_label.is_file():
            raise FileNotFoundError(f"Participant label not found: {source_label}")
        with Image.open(source_label) as source:
            width, height = source.size
        windows = legacy_logcan_windows(
            width,
            height,
            patch_size=patch_size,
            stride=stride,
        )
        expected = [index for index, _ in by_tile[tile_id]]
        if expected != list(range(len(windows))):
            raise ValueError(
                f"Patch indices for tile {tile_id} do not match the legacy window sequence"
            )
        windows_by_tile[tile_id] = windows
        source_metadata[tile_id] = {
            "label_file": source_label.name,
            "label_sha256": _file_sha256(source_label),
            "source_width": width,
            "source_height": height,
        }
    repair_set = {str(tile) for tile in repair_tiles}
    missing_repair = sorted(repair_set - set(available_tiles))
    if missing_repair:
        raise ValueError(f"Repair tiles are absent from processed data: {missing_repair}")
    if val_tiles is None:
        candidates = available_tiles.copy()
        random.Random(seed).shuffle(candidates)
        val_set = set(candidates[:val_tile_count])
    else:
        val_set = {str(tile) for tile in val_tiles}
    if not val_set or val_set == set(available_tiles):
        raise ValueError("Validation tiles must be a non-empty strict subset")
    if not val_set <= set(available_tiles):
        raise ValueError(f"Unknown validation tiles: {sorted(val_set - set(available_tiles))}")

    repaired_dir = target / "repaired_masks"
    manifests_dir = target / "manifests"
    repaired_dir.mkdir(parents=True, exist_ok=True)
    manifests_dir.mkdir(parents=True, exist_ok=True)
    repaired_paths: dict[tuple[str, int], Path] = {}
    for tile_id in sorted(repair_set):
        source_label = labels / f"top_potsdam_{tile_id}_label.tif"
        if not source_label.is_file():
            raise FileNotFoundError(f"Clean participant label not found: {source_label}")
        with Image.open(source_label) as source:
            label = source.convert("RGB")
            rgb_mask_to_index(np.asarray(label))
            windows = windows_by_tile[tile_id]
            for index, window in enumerate(windows):
                patch = label.crop(window)
                rgb_mask_to_index(np.asarray(patch))
                output = repaired_dir / f"top_potsdam_{tile_id}_RGB_{index}.png"
                patch.save(output, format="PNG", optimize=True)
                repaired_paths[(tile_id, index)] = output

    records: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for tile_id, patches in by_tile.items():
        split = "val" if tile_id in val_set else "train"
        coordinate_counts: dict[tuple[int, int, int, int], int] = {}
        for patch_index, image_path in patches:
            window = windows_by_tile[tile_id][patch_index]
            occurrence = coordinate_counts.get(window, 0)
            coordinate_counts[window] = occurrence + 1
            default_mask = processed / "train" / "masks_1024" / f"top_potsdam_{tile_id}_RGB_{patch_index}.png"
            if (tile_id, patch_index) in repaired_paths:
                mask_path = repaired_paths[(tile_id, patch_index)]
                mask_source = "repaired_overlay"
                mask_relative = mask_path.relative_to(target).as_posix()
            else:
                if not default_mask.is_file():
                    raise FileNotFoundError(f"Processed mask not found: {default_mask}")
                with Image.open(default_mask) as source:
                    mask_image = source.convert("RGB")
                rgb_mask_to_index(np.asarray(mask_image))
                mask_source = "processed_original"
                mask_relative = default_mask.relative_to(processed).as_posix()
                mask_path = default_mask
            try:
                with Image.open(image_path) as source:
                    image_size = source.size
                    source.load()
                with Image.open(mask_path) as source:
                    mask_size = source.size
                    source.load()
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot decode Potsdam patch {image_path}: {error}") from error
            if image_size != mask_size or image_size != (patch_size, patch_size):
                raise ValueError(
                    f"Potsdam image/mask size mismatch for {image_path.name}: "
                    f"image={image_size}, mask={mask_size}, expected={(patch_size, patch_size)}"
                )
            records[split].append({
                "id": f"potsdam:{tile_id}:{patch_index}",
                "image": image_path.relative_to(processed).as_posix(),
                "mask": mask_relative,
                "mask_source": mask_source,
                "source_tile": tile_id,
                "patch_index": patch_index,
                "split": split,
                "label_map_id": POTSDAM_LABEL_MAP_ID,
                "image_sha256": _file_sha256(image_path),
                "mask_sha256": _file_sha256(mask_path),
                "source_label_sha256": source_metadata[tile_id]["label_sha256"],
                "window": {"x0": window[0], "y0": window[1], "x1": window[2], "y1": window[3]},
                "source_width": source_metadata[tile_id]["source_width"],
                "source_height": source_metadata[tile_id]["source_height"],
                "patch_size": patch_size,
                "stride": stride,
                "overlap": patch_size - stride,
                "padding": [0, 0, 0, 0],
                "ignore_index": None,
                "preprocessing_id": "logcan-rgb-1024-stride512-v1",
                "legacy_duplicate_occurrence": occurrence,
            })
    outputs: dict[str, Path] = {}
    for split, rows in records.items():
        rows.sort(key=lambda row: (row["source_tile"], row["patch_index"]))
        path = manifests_dir / f"{split}.jsonl"
        _write_jsonl(path, rows)
        outputs[split] = path
    metadata = manifests_dir / "dataset_identity.json"
    metadata_payload = {
        "dataset": "ISPRS Potsdam",
        "manifest_version": 1,
        "label_map_id": POTSDAM_LABEL_MAP_ID,
        "repair_tiles": sorted(repair_set),
        "validation_tiles": sorted(val_set),
        "patch_size": patch_size,
        "stride": stride,
        "legacy_edge_duplicates_preserved": True,
        "source_mutated": False,
        "repair_sources": {
            tile: source_metadata[tile] for tile in sorted(repair_set)
        },
        "manifest_sha256": {
            split: _file_sha256(outputs[split]) for split in ("train", "val")
        },
    }
    metadata.write_text(
        json.dumps(metadata_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    outputs["identity"] = metadata
    return outputs


def build_pre_repaired_potsdam_manifests(
    processed_root: str | Path,
    output_root: str | Path,
    *,
    repaired_tiles: Sequence[str] = ("4_12", "6_7"),
    val_tiles: Sequence[str] | None = None,
    val_tile_count: int = 4,
    seed: int = 42,
    patch_size: int = 1024,
    stride: int = 512,
    source_size: tuple[int, int] = (6000, 6000),
    repair_contract: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Path]:
    """Audit a self-contained P0 copy and write source-tile manifests.

    The function never modifies ``processed_root``. Unlike
    :func:`build_potsdam_manifests`, it expects corrected masks to have already
    been copied into ``train/masks_1024`` and therefore needs no raw label files.
    """
    processed = Path(processed_root).expanduser().resolve()
    target = Path(output_root).expanduser().resolve()
    by_tile = _discover_processed_patches(processed)
    available_tiles = list(by_tile)
    width, height = (int(source_size[0]), int(source_size[1]))
    windows = legacy_logcan_windows(
        width, height, patch_size=patch_size, stride=stride,
    )
    for tile_id, patches in by_tile.items():
        indices = [index for index, _ in patches]
        if indices != list(range(len(windows))):
            raise ValueError(
                f"Patch indices for tile {tile_id} do not match the P0 window sequence"
            )
    repair_set = {str(tile) for tile in repaired_tiles}
    if not repair_set <= set(available_tiles):
        raise ValueError(
            f"Pre-repaired tiles are absent: {sorted(repair_set - set(available_tiles))}"
        )
    verified_repairs: dict[str, dict[str, Any]] = {}
    if repair_contract is not None:
        if set(repair_contract) != repair_set:
            raise ValueError("Repair contract tiles do not exactly match --repair-tiles")
        mask_dir = processed / "train" / "masks_1024"
        for tile_id in sorted(repair_set):
            files = sorted(
                mask_dir.glob(f"top_potsdam_{tile_id}_RGB_*.png"),
                key=lambda path: int(path.stem.rsplit("_", 1)[1]),
            )
            lines = "".join(
                f"{path.name}\t{_file_sha256(path)}\n" for path in files
            ).encode("utf-8")
            actual = {
                "patch_count": len(files),
                "canonical_patch_manifest_sha256": sha256(lines).hexdigest(),
                "official_source_label_sha256": str(
                    repair_contract[tile_id]["official_source_label_sha256"]
                ),
            }
            for key in ("patch_count", "canonical_patch_manifest_sha256"):
                if actual[key] != repair_contract[tile_id][key]:
                    raise ValueError(
                        f"Pre-repaired mask identity mismatch for {tile_id}: {key}"
                    )
            verified_repairs[tile_id] = actual
    if val_tiles is None:
        candidates = available_tiles.copy()
        random.Random(seed).shuffle(candidates)
        val_set = set(candidates[:val_tile_count])
    else:
        val_set = {str(tile) for tile in val_tiles}
    if not val_set or val_set == set(available_tiles):
        raise ValueError("Validation tiles must be a non-empty strict subset")
    if not val_set <= set(available_tiles):
        raise ValueError(f"Unknown validation tiles: {sorted(val_set - set(available_tiles))}")

    manifests_dir = target / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)
    records: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for tile_id, patches in by_tile.items():
        split = "val" if tile_id in val_set else "train"
        coordinate_counts: dict[tuple[int, int, int, int], int] = {}
        for patch_index, image_path in patches:
            window = windows[patch_index]
            occurrence = coordinate_counts.get(window, 0)
            coordinate_counts[window] = occurrence + 1
            mask_path = (
                processed / "train" / "masks_1024"
                / f"top_potsdam_{tile_id}_RGB_{patch_index}.png"
            )
            if not mask_path.is_file():
                raise FileNotFoundError(f"P0 mask not found: {mask_path}")
            try:
                with Image.open(image_path) as source:
                    image_size = source.size
                    source.load()
                with Image.open(mask_path) as source:
                    mask = source.convert("RGB")
                    mask_size = mask.size
                    rgb_mask_to_index(np.asarray(mask))
            except (OSError, ValueError) as error:
                raise ValueError(f"Cannot audit P0 patch {image_path}: {error}") from error
            if image_size != mask_size or image_size != (patch_size, patch_size):
                raise ValueError(
                    f"P0 image/mask size mismatch for {image_path.name}: "
                    f"image={image_size}, mask={mask_size}, expected={(patch_size, patch_size)}"
                )
            records[split].append({
                "id": f"potsdam:{tile_id}:{patch_index}",
                "image": image_path.relative_to(processed).as_posix(),
                "mask": mask_path.relative_to(processed).as_posix(),
                "mask_source": "processed_original",
                "source_tile": tile_id,
                "patch_index": patch_index,
                "split": split,
                "label_map_id": POTSDAM_LABEL_MAP_ID,
                "image_sha256": _file_sha256(image_path),
                "mask_sha256": _file_sha256(mask_path),
                "source_label_sha256": (
                    verified_repairs[tile_id]["official_source_label_sha256"]
                    if tile_id in verified_repairs else None
                ),
                "window": {
                    "x0": window[0], "y0": window[1],
                    "x1": window[2], "y1": window[3],
                },
                "source_width": width,
                "source_height": height,
                "patch_size": patch_size,
                "stride": stride,
                "overlap": patch_size - stride,
                "padding": [0, 0, 0, 0],
                "ignore_index": None,
                "preprocessing_id": "logcan-rgb-1024-stride512-p0-repaired-v1",
                "legacy_duplicate_occurrence": occurrence,
            })
    outputs: dict[str, Path] = {}
    for split, rows in records.items():
        rows.sort(key=lambda row: (row["source_tile"], row["patch_index"]))
        path = manifests_dir / f"{split}.jsonl"
        _write_jsonl(path, rows)
        outputs[split] = path
    identity = manifests_dir / "dataset_identity.json"
    identity.write_text(json.dumps({
        "dataset": "ISPRS Potsdam",
        "manifest_version": 2,
        "label_map_id": POTSDAM_LABEL_MAP_ID,
        "storage_layout": "logcan_train_test_p0_copy",
        "pre_repaired_tiles": sorted(repair_set),
        "validation_tiles": sorted(val_set),
        "patch_size": patch_size,
        "stride": stride,
        "source_size": [width, height],
        "legacy_edge_duplicates_preserved": True,
        "input_mutated_by_prepare": False,
        "p0_copy_contains_pre_repaired_masks": True,
        "verified_repair_contract": verified_repairs or None,
        "manifest_sha256": {
            split: _file_sha256(outputs[split]) for split in ("train", "val")
        },
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    outputs["identity"] = identity
    return outputs


def image_to_tensor(image: Image.Image) -> torch.Tensor:
    """Convert an RGB image to an ImageNet-normalized tensor."""
    array = np.asarray(image.convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    return (torch.from_numpy(array) - mean) / std


class PotsdamSegmentationDataset(Dataset):
    """Manifest-backed Potsdam patch dataset with paired transforms."""
    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        processed_root: str | Path,
        prepared_root: str | Path,
        *,
        crop_size: int = 512,
        augment: bool = False,
    ) -> None:
        """Store immutable records and paired-crop configuration."""
        self.records = [dict(row) for row in records]
        self.processed_root = Path(processed_root).expanduser().resolve()
        self.prepared_root = Path(prepared_root).expanduser().resolve()
        self.crop_size = int(crop_size)
        self.augment = augment

    def __len__(self) -> int:
        """Return the number of manifest rows."""
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Decode one aligned RGB patch and class-index mask."""
        row = self.records[index]
        image_path = self.processed_root / row["image"]
        mask_root = self.prepared_root if row["mask_source"] == "repaired_overlay" else self.processed_root
        mask_path = mask_root / row["mask"]
        with Image.open(image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        with Image.open(mask_path) as source:
            mask = source.convert("RGB")
        if self.crop_size > 0 and (image.width > self.crop_size or image.height > self.crop_size):
            max_x = max(image.width - self.crop_size, 0)
            max_y = max(image.height - self.crop_size, 0)
            x = int(torch.randint(max_x + 1, ()).item()) if self.augment else max_x // 2
            y = int(torch.randint(max_y + 1, ()).item()) if self.augment else max_y // 2
            box = (x, y, x + self.crop_size, y + self.crop_size)
            image = image.crop(box)
            mask = mask.crop(box)
        if self.augment and torch.rand(()) < 0.5:
            image, mask = ImageOps.mirror(image), ImageOps.mirror(mask)
        indices = rgb_mask_to_index(np.asarray(mask))
        return image_to_tensor(image), torch.from_numpy(indices.astype(np.int64))
