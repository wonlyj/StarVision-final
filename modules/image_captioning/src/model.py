"""Deterministic mock handle for image captioning smoke tests."""

from __future__ import annotations

from typing import Any, List


class DummyImageCaptioningProcessor:
    """Small Qwen2-VL processor stand-in used only in mock mode."""

    def apply_chat_template(
        self,
        messages: List[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        """Render simple multimodal chat messages."""
        parts: list[str] = []
        for message in messages:
            content = message.get("content", "")
            if isinstance(content, list):
                for item in content:
                    if item.get("type") == "image":
                        parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                    elif item.get("type") == "text":
                        parts.append(str(item.get("text", "")))
            else:
                parts.append(str(content))
        if add_generation_prompt:
            parts.append("")
        rendered = "\n".join(part for part in parts if part)
        if tokenize:
            return rendered.split()
        return rendered

    def __call__(
        self,
        *,
        text: List[str],
        images: List[Any],
        return_tensors: str = "pt",
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Return processor-like keyword inputs for the dummy handle."""
        return {
            "prompt": text[0],
            "image_count": len(images),
            "return_tensors": return_tensors,
        }

    def decode(self, output: Any, skip_special_tokens: bool = True) -> str:
        """Decode dummy token values."""
        return str(output)


class DummyImageCaptioningHandle:
    """Deterministic handle that mimics the shared MLLM interface."""

    is_dummy = True

    def __init__(self):
        self.processor = DummyImageCaptioningProcessor()

    def generate(self, **kwargs: Any) -> list[str]:
        """Generate a stable caption from requested language and style."""
        language = str(kwargs.get("language", "zh"))
        style = str(kwargs.get("style", "detailed"))
        if language == "en":
            return [_english_caption(style)]
        return [_chinese_caption(style)]


def _english_caption(style: str) -> str:
    if style == "concise":
        return (
            "The remote-sensing image shows an airport apron with paved "
            "surfaces, small aircraft, service roads, and nearby vegetation."
        )
    if style == "bullet_points":
        return (
            "- Airport apron and service roads are visible.\n"
            "- Several light-toned structures and aircraft-like objects "
            "stand out against darker ground.\n"
            "- Vegetation appears around the paved scene."
        )
    return (
        "The remote-sensing image shows an airport-like scene with broad "
        "paved surfaces, small aircraft-shaped objects, and service roads. "
        "Light rooftops or concrete areas contrast with darker road segments. "
        "Green vegetation appears near the lower part of the scene, while "
        "compact built structures occupy the central area. The overall layout "
        "suggests transportation infrastructure with mixed open space and "
        "man-made facilities."
    )


def _chinese_caption(style: str) -> str:
    if style == "concise":
        return (
            "\u8be5\u9065\u611f\u56fe\u50cf\u5c55\u793a\u4e86"
            "\u4e00\u5904\u673a\u573a\u6216\u4ea4\u901a\u8bbe\u65bd"
            "\u533a\u57df\uff0c\u53ef\u89c1\u94fa\u88c5\u5730\u9762"
            "\u3001\u9053\u8def\u548c\u5468\u8fb9\u690d\u88ab\u3002"
        )
    if style == "bullet_points":
        return (
            "- \u753b\u9762\u4e2d\u6709\u660e\u4eae\u7684\u94fa\u88c5"
            "\u573a\u5730\u548c\u9053\u8def\u3002\n"
            "- \u4e2d\u90e8\u53ef\u89c1\u5efa\u7b51\u6216\u98de\u673a"
            "\u72b6\u76ee\u6807\u3002\n"
            "- \u4e0b\u65b9\u548c\u8fb9\u7f18\u5206\u5e03\u7eff\u8272"
            "\u690d\u88ab\u3002"
        )
    return (
        "\u8be5\u9065\u611f\u56fe\u50cf\u5c55\u793a\u4e86\u4e00\u5904"
        "\u5177\u6709\u4ea4\u901a\u57fa\u7840\u8bbe\u65bd\u7279\u5f81"
        "\u7684\u573a\u666f\u3002\u753b\u9762\u4e2d\u53ef\u89c1\u8f83"
        "\u5927\u9762\u79ef\u7684\u7070\u8272\u94fa\u88c5\u5730\u9762"
        "\u548c\u6761\u5e26\u72b6\u9053\u8def\u3002\u4e2d\u592e\u533a"
        "\u57df\u6709\u6d45\u8272\u5efa\u7b51\u6216\u98de\u673a\u72b6"
        "\u76ee\u6807\uff0c\u4e0e\u6df1\u8272\u5730\u9762\u5f62\u6210"
        "\u660e\u663e\u5bf9\u6bd4\u3002\u56fe\u50cf\u8fb9\u7f18\u548c"
        "\u4e0b\u65b9\u5206\u5e03\u7eff\u8272\u690d\u88ab\uff0c\u8868"
        "\u660e\u573a\u666f\u5468\u56f4\u5177\u6709\u4e00\u5b9a\u7a7a"
        "\u5730\u548c\u81ea\u7136\u8986\u76d6\u3002"
    )
