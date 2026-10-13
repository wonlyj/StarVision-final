"""Small shared-runtime helpers for production flood caption inference."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping

from PIL import Image


def count_words(text: str, language: str) -> int:
    """Count English words or visible Chinese characters for the public contract."""
    if language == "zh":
        return sum(1 for char in text if "\u4e00" <= char <= "\u9fff")
    return len(re.findall(r"\b\w+\b", text))


def read_rgb_pair(image_t1: str, image_t2: str) -> tuple[Image.Image, Image.Image]:
    """Open both ordered image paths as detached RGB images."""
    images: list[Image.Image] = []
    for value in (image_t1, image_t2):
        path = Path(value)
        if not path.is_file():
            raise FileNotFoundError(f"image not found: {path}")
        with Image.open(path) as source:
            images.append(source.convert("RGB").copy())
    return images[0], images[1]


def forbidden_caption_reason(caption: str) -> str | None:
    """Detect output claims that are never allowed in a flood caption."""
    lowered = caption.lower()
    patterns = (
        ("construction", r"\b(?:construction|constructed|demolished|removed)\b"),
        ("casualties", r"\b(?:killed|death|deaths|casualties)\b"),
        ("exact_area", r"\b\d+(?:\.\d+)?\s*(?:ha|hectares|km2|square\s+kilometers)\b"),
    )
    for name, pattern in patterns:
        if re.search(pattern, lowered):
            return name
    return None


def generate_with_shared_handle(
    handle: Any,
    *,
    processor: Any,
    messages: list[dict[str, Any]],
    system_prompt: str,
    images: tuple[Image.Image, Image.Image],
    max_new_tokens: int,
) -> str:
    """Render a Qwen chat and decode only generated token ids."""
    chat = [{"role": "system", "content": system_prompt}, *messages]
    rendered = processor.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
    model_inputs = processor(text=[rendered], images=list(images), return_tensors="pt", padding=True)
    input_ids = model_inputs.get("input_ids")
    generated = handle.generate(**model_inputs, max_new_tokens=max_new_tokens)
    if input_ids is not None:
        generated = [row[len(input_ids[index]):] for index, row in enumerate(generated)]
    text = processor.decode(generated[0], skip_special_tokens=True)
    return str(text).strip()
