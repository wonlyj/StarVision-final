"""Utility functions for image captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import json
import re

from PIL import Image


LANGUAGES = {"zh", "en"}
STYLES = {"detailed", "concise", "bullet_points"}


def load_canonical_schemas() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the image-captioning JSON schemas from the canonical doc."""
    schema_doc = (
        Path(__file__).resolve().parents[3]
        / "docs"
        / "schemas"
        / "image-captioning.md"
    )
    text = schema_doc.read_text(encoding="utf-8")
    blocks = re.findall(
        r"```json\s*(.*?)\s*```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if len(blocks) < 2:
        raise ValueError(f"Cannot parse JSON schemas from {schema_doc}")
    return json.loads(blocks[0]), json.loads(blocks[1])


def reject_unknown_inputs(inputs: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """Reject undeclared input fields according to the module schema."""
    allowed = set(schema.get("properties", {}))
    unexpected = sorted(set(inputs) - allowed)
    if unexpected:
        raise ValueError(
            "Unexpected input field(s): " + ", ".join(unexpected)
        )


def resolve_language(inputs: Dict[str, Any], default: str = "zh") -> str:
    """Return a validated caption language."""
    language = inputs.get("language", default)
    if language not in LANGUAGES:
        raise ValueError("language must be one of: zh, en")
    return str(language)


def resolve_style(inputs: Dict[str, Any], default: str = "detailed") -> str:
    """Return a validated caption style."""
    style = inputs.get("style", default)
    if style not in STYLES:
        raise ValueError(
            "style must be one of: " + ", ".join(sorted(STYLES))
        )
    return str(style)


def load_rgb_image(path_value: Any, field_name: str = "image") -> Image.Image:
    """Load one image from a schema-declared path."""
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(f"{field_name} must be a non-empty string path")
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} not found: {path}")
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def build_prompt(*, language: str, style: str) -> str:
    """Build an image-captioning instruction without inline image tokens."""
    style_hint = {
        "detailed": "3-7 detailed sentences",
        "concise": "1-2 concise sentences",
        "bullet_points": "3-5 bullet points",
    }[style]
    if language == "en":
        return (
            "Describe the remote-sensing image. Cover visible object types, "
            "counts when evident, colors, relative size, position, and scene "
            f"context. Use {style_hint}."
        )
    return (
        "\u8bf7\u63cf\u8ff0\u8fd9\u5f20\u9065\u611f\u56fe\u50cf\uff0c"
        "\u8986\u76d6\u53ef\u89c1\u76ee\u6807\u7c7b\u578b\u3001"
        "\u6570\u91cf\u3001\u989c\u8272\u3001\u5927\u5c0f\u3001"
        "\u76f8\u5bf9\u4f4d\u7f6e\u548c\u573a\u666f\u7279\u5f81\u3002"
        f"\u8f93\u51fa\u98ce\u683c\uff1a{style}\u3002"
    )


def build_chat_messages(
    *,
    prompt: str,
    image: Any,
    caption: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build Qwen2-VL chat messages with one explicit image item."""
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if caption is not None:
        messages.append({"role": "assistant", "content": str(caption)})
    return messages


def render_chat_text(
    processor: Any,
    *,
    prompt: str,
    image: Any,
    caption: Optional[str] = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render chat-template text, falling back for simple fake processors."""
    apply_chat_template = getattr(processor, "apply_chat_template", None)
    if callable(apply_chat_template):
        return str(apply_chat_template(
            build_chat_messages(prompt=prompt, image=image, caption=caption),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        ))
    if caption is not None:
        return f"{prompt}\n{caption}"
    return prompt


def tensor_like_to_list(value: Any) -> Any:
    """Convert tensor-like model outputs to Python containers when possible."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def first_token_sequence(value: Any) -> Any:
    """Return the first generated token sequence from common output shapes."""
    value = tensor_like_to_list(value)
    if (
        isinstance(value, (list, tuple))
        and value
        and isinstance(value[0], (list, tuple))
    ):
        return list(value[0])
    return value


def input_token_count(model_inputs: Dict[str, Any]) -> int:
    """Infer prompt token length from processor outputs."""
    input_ids = model_inputs.get("input_ids")
    if input_ids is None:
        return 0
    sequence = first_token_sequence(input_ids)
    try:
        return len(sequence)
    except TypeError:
        return 0


def extract_caption(
    raw_outputs: Any,
    processor: Any = None,
    input_token_count: int = 0,
) -> str:
    """Decode model outputs into a non-empty caption string."""
    if isinstance(raw_outputs, str):
        caption = raw_outputs
    elif (
        isinstance(raw_outputs, list)
        and raw_outputs
        and isinstance(raw_outputs[0], str)
    ):
        caption = raw_outputs[0]
    elif processor is not None and hasattr(processor, "decode"):
        token_ids = first_token_sequence(raw_outputs)
        if input_token_count:
            token_ids = token_ids[input_token_count:]
        caption = processor.decode(token_ids, skip_special_tokens=True)
    else:
        caption = str(raw_outputs)

    caption = " ".join(str(caption).split())
    caption = _strip_caption_prefix(caption)
    if not caption:
        raise ValueError("Generated caption is empty")
    return caption


def count_words(text: str, language: str) -> int:
    """Count English words or CJK characters for a caption."""
    if language == "zh":
        cjk_chars = re.findall(r"[\u4e00-\u9fff]", text)
        if cjk_chars:
            return len(cjk_chars)
    return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?", text))


def _strip_caption_prefix(text: str) -> str:
    prefixes = (
        "caption:",
        "description:",
        "\u63cf\u8ff0\uff1a",
        "\u63cf\u8ff0:",
    )
    stripped = text.strip()
    lowered = stripped.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return stripped[len(prefix):].strip()
    return stripped
