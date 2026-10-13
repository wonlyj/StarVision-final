"""Utility functions for change captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import re

from PIL import Image


def reject_unknown_inputs(inputs: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """Reject undeclared input fields according to the module schema."""
    allowed = set(schema.get("properties", {}))
    unexpected = sorted(set(inputs) - allowed)
    if unexpected:
        raise ValueError(
            "Unexpected input field(s): " + ", ".join(unexpected)
        )


def resolve_language(inputs: Dict[str, Any], default: str = "zh") -> str:
    """Return a validated output language."""
    language = inputs.get("language", default)
    if language not in {"zh", "en"}:
        raise ValueError("language must be one of: zh, en")
    return str(language)


def resolve_detailed(inputs: Dict[str, Any], default: bool = True) -> bool:
    """Return a validated detail flag."""
    value = inputs.get("detailed", default)
    if not isinstance(value, bool):
        raise ValueError("detailed must be a boolean")
    return value


def load_rgb_images(inputs: Dict[str, Any]) -> List[Image.Image]:
    """Load the two temporal images as RGB PIL images."""
    return [
        load_rgb_image(inputs["image_t1"], "image_t1"),
        load_rgb_image(inputs["image_t2"], "image_t2"),
    ]


def load_rgb_image(path_value: Any, field_name: str) -> Image.Image:
    """Load one image from a schema-declared path."""
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(f"{field_name} must be a non-empty string path")
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} image not found: {path}")
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def build_prompt(language: str, detailed: bool) -> str:
    """Build the dual-image change-captioning instruction."""
    image_tokens = "<image>\n<image>\n"
    if language == "en":
        if detailed:
            return (
                image_tokens
                +
                "Describe the land-cover changes between these two remote "
                "sensing images in one to three sentences."
            )
        return image_tokens + "Briefly describe what changed between these two images."
    if detailed:
        return (
            image_tokens
            + "\u8bf7\u7528\u4e00\u5230\u4e09\u53e5\u8bdd\u8be6\u7ec6\u63cf\u8ff0"
            + "\u8fd9\u4e24\u5f20\u9065\u611f\u56fe\u50cf\u4e4b\u95f4\u7684"
            + "\u5730\u8868\u53d8\u5316\u3002"
        )
    return (
        image_tokens
        + "\u8bf7\u7b80\u8981\u63cf\u8ff0\u8fd9\u4e24\u5f20\u9065\u611f"
        + "\u56fe\u50cf\u4e4b\u95f4\u53d1\u751f\u4e86\u4ec0\u4e48\u53d8\u5316\u3002"
    )


def build_chat_messages(
    *,
    prompt: str,
    images: List[Any],
    caption: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build Qwen2-VL chat messages with two explicit image items."""
    text = _strip_leading_image_tokens(prompt)
    content = [{"type": "image", "image": image} for image in images]
    content.append({"type": "text", "text": text})
    messages: list[dict[str, Any]] = [{"role": "user", "content": content}]
    if caption is not None:
        messages.append({"role": "assistant", "content": str(caption)})
    return messages


def render_chat_text(
    processor: Any,
    *,
    prompt: str,
    images: List[Any],
    caption: Optional[str] = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render chat-template text, falling back to the legacy prompt string."""
    apply_chat_template = getattr(processor, "apply_chat_template", None)
    if callable(apply_chat_template):
        return str(apply_chat_template(
            build_chat_messages(prompt=prompt, images=images, caption=caption),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        ))
    if caption is not None:
        return f"{prompt}\n{caption}"
    return prompt


def _strip_leading_image_tokens(prompt: str) -> str:
    """Remove literal leading image tokens when chat content carries images."""
    return re.sub(r"^(?:<image>\s*)+", "", prompt).strip()


def count_words(caption: str, language: str) -> int:
    """Count words for English and non-space characters for Chinese."""
    if language == "en":
        return len(re.findall(r"[A-Za-z0-9]+(?:[-'][A-Za-z0-9]+)?", caption))
    return len(re.findall(r"\S", caption))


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
    if not caption:
        raise ValueError("Generated caption is empty")
    return caption
