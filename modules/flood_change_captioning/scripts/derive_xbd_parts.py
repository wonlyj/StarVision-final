"""Derive verified 512px xBD parts from immutable 1024px source image pairs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from modules.flood_change_captioning.src.dataset import derive_xbd_scene_parts, validate_xbd_part_reference


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Derive verified xBD 512px parts")
    parser.add_argument("--images-dir", required=True, help="read-only directory of original xBD images")
    parser.add_argument("--source-split", required=True, choices=("train", "tier3", "hold", "test"))
    parser.add_argument("--output-root", required=True, help="explicit destination for derived images only")
    parser.add_argument("--reference-images-dir", help="original test images paired with official reference parts")
    parser.add_argument("--reference-parts-dir", help="official 512px reference parts directory")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.reference_images_dir or not args.reference_parts_dir:
        print("[derive_xbd_parts] --reference-images-dir and --reference-parts-dir are required")
        return 2
    try:
        pairs = _source_pairs(Path(args.images_dir))
        validated_reference_scenes = validate_xbd_part_reference(
            Path(args.reference_images_dir), Path(args.reference_parts_dir),
        )
        destination = Path(args.output_root) / args.source_split / "images-w512-h512" / "midwest-flooding"
        if args.dry_run:
            print(json.dumps({
                "stage": "R0", "action": "derive_xbd_parts", "source_split": args.source_split,
                "scene_pairs": len(pairs), "validated_reference_scenes": validated_reference_scenes,
                "destination": str(destination), "writes": False,
            }, sort_keys=True))
            return 0
        part_pairs = 0
        for pre_image, post_image in pairs:
            part_pairs += len(derive_xbd_scene_parts(pre_image, post_image, output_dir=destination))
        print(json.dumps({
            "stage": "R0", "action": "derive_xbd_parts", "source_split": args.source_split,
            "scene_pairs": len(pairs), "part_pairs": part_pairs,
            "validated_reference_scenes": validated_reference_scenes, "destination": str(destination),
        }, sort_keys=True))
        return 0
    except (OSError, ValueError) as error:
        print(f"[derive_xbd_parts] {error}")
        return 2


def _source_pairs(images_dir: Path) -> tuple[tuple[Path, Path], ...]:
    if not images_dir.is_dir():
        raise ValueError(f"images directory does not exist: {images_dir}")
    pairs: list[tuple[Path, Path]] = []
    for pre_image in sorted(images_dir.glob("midwest-flooding_*_pre_disaster.png")):
        post_image = pre_image.with_name(pre_image.name.replace("_pre_disaster.png", "_post_disaster.png"))
        if not post_image.is_file():
            raise ValueError(f"missing post-disaster pair for: {pre_image.name}")
        pairs.append((pre_image, post_image))
    if not pairs:
        raise ValueError("no midwest-flooding source pairs found")
    return tuple(pairs)


if __name__ == "__main__":
    raise SystemExit(main())
