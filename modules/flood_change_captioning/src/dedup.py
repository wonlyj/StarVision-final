"""Deterministic grouping that prevents scene and duplicate split leakage."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Mapping


def cluster_records(rows: Iterable[Mapping[str, object]]) -> dict[str, str]:
    """Assign stable exact-caption cluster identifiers without input-order dependence."""
    assignments: dict[str, str] = {}
    for row in rows:
        sample_id = str(row["sample_id"])
        caption = " ".join(str(row.get("caption", "")).lower().split())
        digest = hashlib.sha256(caption.encode("utf-8")).hexdigest()[:16]
        assignments[sample_id] = f"caption-{digest}"
    return assignments


def assign_group_splits(
    rows: Iterable[Mapping[str, object]],
    *,
    seed: int,
) -> dict[str, str]:
    """Assign connected scene/duplicate components to one deterministic split."""
    materialized = list(rows)
    parent: dict[str, str] = {}

    def find(value: str) -> str:
        parent.setdefault(value, value)
        if parent[value] != value:
            parent[value] = find(parent[value])
        return parent[value]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    by_scene: dict[str, str] = {}
    by_duplicate: dict[str, str] = {}
    for row in materialized:
        sample = str(row["sample_id"])
        find(sample)
        for key, index in (("scene_group_id", by_scene), ("duplicate_cluster_id", by_duplicate)):
            value = str(row.get(key, ""))
            if value:
                if value in index:
                    union(sample, index[value])
                else:
                    index[value] = sample

    component_split: dict[str, str] = {}
    for sample in sorted(parent):
        root = find(sample)
        if root not in component_split:
            bucket = int(hashlib.sha256(f"{seed}:{root}".encode("utf-8")).hexdigest(), 16) % 100
            component_split[root] = "train" if bucket < 80 else "dev" if bucket < 90 else "test"
    return {str(row["sample_id"]): component_split[find(str(row["sample_id"]))] for row in materialized}
def image_sha256(path: Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a stable SHA-256 digest for an image file's bytes."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk_size), b""):
            digest.update(block)
    return digest.hexdigest()


def cluster_image_pairs(rows: Iterable[Mapping[str, object]], *, include_near: bool = True) -> dict[str, str]:
    """Cluster exact and perceptually near-identical before/after image pairs."""
    materialized = sorted(rows, key=lambda row: str(row["sample_id"]))
    parent = {str(row["sample_id"]): str(row["sample_id"]) for row in materialized}
    byte_pairs: dict[str, tuple[str, str]] = {}
    visual_pairs: dict[str, tuple[tuple[int, float], tuple[int, float]] | None] = {}

    def find(sample_id: str) -> str:
        if parent[sample_id] != sample_id:
            parent[sample_id] = find(parent[sample_id])
        return parent[sample_id]

    def union(left: str, right: str) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[max(left_root, right_root)] = min(left_root, right_root)

    with ThreadPoolExecutor(max_workers=8) as executor:
        fingerprints = executor.map(_pair_fingerprint, materialized)
        for sample_id, byte_pair, visual_pair in fingerprints:
            byte_pairs[sample_id] = byte_pair
            visual_pairs[sample_id] = visual_pair

    visual_index: dict[tuple[int, int, int], list[str]] = {}
    byte_index: dict[tuple[str, str], list[str]] = {}
    for row in materialized:
        left = str(row["sample_id"])
        candidates: set[str] = set(byte_index.get(byte_pairs[left], ()))
        left_visual = visual_pairs[left]
        if left_visual is not None:
            for band in range(4):
                key = _visual_band_key(left_visual, band)
                candidates.update(visual_index.get(key, ()))
        for right in sorted(candidates):
            left_visual, right_visual = visual_pairs[left], visual_pairs[right]
            same_source = str(row.get("source_dataset", "")) == next(
                str(item.get("source_dataset", "")) for item in materialized if str(item["sample_id"]) == right
            )
            if byte_pairs[left] == byte_pairs[right] or (include_near and (
                same_source
                and
                left_visual is not None and right_visual is not None
                and _hamming_distance(left_visual[0][0], right_visual[0][0]) <= 4
                and _hamming_distance(left_visual[1][0], right_visual[1][0]) <= 4
                and abs(left_visual[0][1] - right_visual[0][1]) <= 8
                and abs(left_visual[1][1] - right_visual[1][1]) <= 8
            )):
                union(left, right)
        if left_visual is not None:
            for band in range(4):
                visual_index.setdefault(_visual_band_key(left_visual, band), []).append(left)
        byte_index.setdefault(byte_pairs[left], []).append(left)

    cluster_members: dict[str, list[str]] = {}
    for sample_id in parent:
        cluster_members.setdefault(find(sample_id), []).append(sample_id)
    assignments: dict[str, str] = {}
    for members in cluster_members.values():
        fingerprint = "|".join(
            f"{byte_pairs[sample_id][0]}:{byte_pairs[sample_id][1]}" for sample_id in sorted(members)
        )
        cluster_id = "pair-" + hashlib.sha256(fingerprint.encode("ascii")).hexdigest()[:16]
        assignments.update({sample_id: cluster_id for sample_id in members})
    return assignments


def _average_hash(path: Path) -> tuple[int, float]:
    from PIL import Image

    with Image.open(path) as image:
        pixels = list(image.convert("L").resize((8, 8)).get_flattened_data())
    average = sum(pixels) / len(pixels)
    return sum(int(value > average) << index for index, value in enumerate(pixels)), average


def _pair_fingerprint(row: Mapping[str, object]) -> tuple[str, tuple[str, str], tuple[tuple[int, float], tuple[int, float]] | None]:
    sample_id = str(row["sample_id"])
    before, after = Path(row["image_t1"]), Path(row["image_t2"])
    byte_pair = image_sha256(before), image_sha256(after)
    try:
        visual_pair: tuple[tuple[int, float], tuple[int, float]] | None = _average_hash(before), _average_hash(after)
    except (OSError, ValueError):
        visual_pair = None
    return sample_id, byte_pair, visual_pair


def _hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def _visual_band_key(pair: tuple[tuple[int, float], tuple[int, float]], band: int) -> tuple[int, int, int]:
    shift = band * 16
    return band, (pair[0][0] >> shift) & 0xFFFF, (pair[1][0] >> shift) & 0xFFFF
