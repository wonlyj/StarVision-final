"""Reproducible augmentations that never mutate source dataset files."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence
import hashlib
import random
import re

from PIL import Image, ImageEnhance, ImageFilter, ImageOps


SUPPORTED_TRANSFORMS = {
    "photometric",
    "horizontal_flip",
    "vertical_flip",
    "rotate_90",
    "rotate_180",
    "rotate_270",
    "scale_075",
    "scale_125",
}


def transform_bbox(bbox: Sequence[float], transform: str) -> list[float]:
    """Transform one normalized xyxy box without touching source labels."""
    x1, y1, x2, y2 = (float(value) for value in bbox)
    if transform in {"photometric", "scale_075", "scale_125"}:
        result = [x1, y1, x2, y2]
    elif transform == "horizontal_flip":
        result = [1.0 - x2, y1, 1.0 - x1, y2]
    elif transform == "vertical_flip":
        result = [x1, 1.0 - y2, x2, 1.0 - y1]
    elif transform == "rotate_90":
        result = [1.0 - y2, x1, 1.0 - y1, x2]
    elif transform == "rotate_180":
        result = [1.0 - x2, 1.0 - y2, 1.0 - x1, 1.0 - y1]
    elif transform == "rotate_270":
        result = [y1, 1.0 - x2, y2, 1.0 - x1]
    else:
        raise ValueError(f"Unsupported augmentation transform: {transform}")
    return [round(min(1.0, max(0.0, value)), 10) for value in result]


def rewrite_spatial_expression(
    expression: str,
    transform: str,
) -> tuple[str, bool]:
    """Rewrite common direction terms; return whether geometry is safe."""
    if transform in {"photometric", "scale_075", "scale_125"}:
        return expression, True
    mappings = _direction_mapping(transform)
    if mappings is None:
        return expression, False
    rewritten = expression
    placeholders: dict[str, str] = {}
    for index, (source, target) in enumerate(
        sorted(mappings.items(), key=lambda item: len(item[0]), reverse=True)
    ):
        placeholder = f"__STARVISION_DIRECTION_{index}__"
        pattern = (
            re.compile(rf"\b{re.escape(source)}\b", re.IGNORECASE)
            if source.isascii()
            else re.compile(re.escape(source))
        )
        if pattern.search(rewritten):
            rewritten = pattern.sub(placeholder, rewritten)
            placeholders[placeholder] = target
    for placeholder, target in placeholders.items():
        rewritten = rewritten.replace(placeholder, target)

    unsafe_pattern = re.compile(
        r"\b(clockwise|counterclockwise|diagonal|orientation|heading)\b|"
        r"顺时针|逆时针|朝向|对角线",
        flags=re.IGNORECASE,
    )
    return rewritten, unsafe_pattern.search(expression) is None


def create_offline_augmentations(
    records: Sequence[Mapping[str, Any]],
    *,
    dataset_root: str | Path,
    output_root: str | Path,
    transforms: Sequence[str],
    seed: int,
    sample_ratio: float = 1.0,
) -> list[dict[str, Any]]:
    """Create generated images and records under an isolated output root."""
    root = Path(dataset_root).expanduser().resolve()
    output = Path(output_root).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not 0.0 < sample_ratio <= 1.0:
        raise ValueError("sample_ratio must be in (0, 1]")
    normalized_transforms = list(dict.fromkeys(str(item) for item in transforms))
    unsupported = set(normalized_transforms) - SUPPORTED_TRANSFORMS
    if unsupported:
        raise ValueError(f"Unsupported augmentations: {sorted(unsupported)}")
    disabled_rotations = {
        transform for transform in normalized_transforms
        if transform in {"rotate_90", "rotate_270"}
    }
    if disabled_rotations:
        raise ValueError(
            "90/270-degree augmentation is disabled until the direction "
            "vocabulary audit is complete"
        )

    generated: list[dict[str, Any]] = []
    for record in records:
        relative_image = str(record["image"])
        selection_digest = hashlib.sha1(
            f"{relative_image}|{seed}|selection".encode("utf-8")
        ).digest()
        selection_value = (
            int.from_bytes(selection_digest[:8], "big") / 2**64
        )
        if selection_value >= sample_ratio:
            continue
        source_path = (root / relative_image).resolve()
        if not source_path.is_file():
            raise FileNotFoundError(
                f"Augmentation source image not found: {source_path}"
            )
        if root not in source_path.parents:
            raise ValueError("Augmentation source must remain inside dataset_root")
        for transform in normalized_transforms:
            expression, safe = rewrite_spatial_expression(
                str(record["referring_expression"]),
                transform,
            )
            if not safe:
                continue
            digest = hashlib.sha1(
                f"{relative_image}|{transform}|{seed}".encode("utf-8")
            ).hexdigest()
            suffix = ".jpg" if transform == "photometric" else ".png"
            target = output / transform / f"{digest}{suffix}"
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.is_file():
                with Image.open(source_path) as image:
                    augmented = _apply_image_transform(
                        image.convert("RGB"),
                        transform,
                        random.Random(int(digest[:16], 16)),
                    )
                    save_kwargs = {"quality": 88} if suffix == ".jpg" else {}
                    augmented.save(target, **save_kwargs)
            value = dict(record)
            value.update({
                "sample_id": f"{record['sample_id']}@{transform}",
                "image": f"__augmented__/{transform}/{digest}{suffix}",
                "source_image": relative_image,
                "generated_image_path": str(target),
                "augmentation": transform,
                "referring_expression": expression,
                "bbox": transform_bbox(record["bbox"], transform),
            })
            generated.append(value)
    return generated


def _apply_image_transform(
    image: Image.Image,
    transform: str,
    rng: random.Random,
) -> Image.Image:
    if transform == "photometric":
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.15))
        image = ImageEnhance.Color(image).enhance(rng.uniform(0.9, 1.1))
        if rng.random() < 0.5:
            image = image.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.1, 0.6)))
        return image
    if transform == "horizontal_flip":
        return ImageOps.mirror(image)
    if transform == "vertical_flip":
        return ImageOps.flip(image)
    if transform == "rotate_90":
        return image.transpose(Image.Transpose.ROTATE_270)
    if transform == "rotate_180":
        return image.transpose(Image.Transpose.ROTATE_180)
    if transform == "rotate_270":
        return image.transpose(Image.Transpose.ROTATE_90)
    scale = 0.75 if transform == "scale_075" else 1.25
    return image.resize(
        (max(1, round(image.width * scale)), max(1, round(image.height * scale))),
        resample=Image.Resampling.BICUBIC,
    )


def _direction_mapping(transform: str) -> dict[str, str] | None:
    horizontal = {
        "upper left": "upper right", "upper right": "upper left",
        "lower left": "lower right", "lower right": "lower left",
        "top left": "top right", "top right": "top left",
        "bottom left": "bottom right", "bottom right": "bottom left",
        "left-most": "right-most", "right-most": "left-most",
        "leftmost": "rightmost", "rightmost": "leftmost",
        "left": "right", "right": "left", "east": "west", "west": "east",
        "左上": "右上", "右上": "左上", "左下": "右下", "右下": "左下",
        "左侧": "右侧", "右侧": "左侧", "左边": "右边", "右边": "左边",
    }
    vertical = {
        "upper left": "lower left", "lower left": "upper left",
        "upper right": "lower right", "lower right": "upper right",
        "top left": "bottom left", "bottom left": "top left",
        "top right": "bottom right", "bottom right": "top right",
        "top-most": "bottom-most", "bottom-most": "top-most",
        "upper": "lower", "lower": "upper", "top": "bottom", "bottom": "top",
        "above": "below", "below": "above", "north": "south", "south": "north",
        "左上": "左下", "左下": "左上", "右上": "右下", "右下": "右上",
        "上方": "下方", "下方": "上方", "顶部": "底部", "底部": "顶部",
    }
    if transform == "horizontal_flip":
        return horizontal
    if transform == "vertical_flip":
        return vertical
    if transform == "rotate_180":
        return {
            "upper left": "lower right", "upper right": "lower left",
            "lower left": "upper right", "lower right": "upper left",
            "top left": "bottom right", "top right": "bottom left",
            "bottom left": "top right", "bottom right": "top left",
            "left-most": "right-most", "right-most": "left-most",
            "top-most": "bottom-most", "bottom-most": "top-most",
            "left": "right", "right": "left", "upper": "lower", "lower": "upper",
            "top": "bottom", "bottom": "top", "above": "below", "below": "above",
            "north": "south", "south": "north", "east": "west", "west": "east",
            "左上": "右下", "右上": "左下", "左下": "右上", "右下": "左上",
            "左侧": "右侧", "右侧": "左侧", "左边": "右边", "右边": "左边",
            "上方": "下方", "下方": "上方", "顶部": "底部", "底部": "顶部",
        }
    if transform in {"rotate_90", "rotate_270"}:
        # Compound rotations are deliberately disabled until every relation
        # phrase in the training manifest has passed a vocabulary audit.
        return None
    return None
