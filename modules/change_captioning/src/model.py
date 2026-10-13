"""Mock model handle for change captioning."""

from __future__ import annotations

from typing import Any, List


class DummyMLLMProcessor:
    """Small processor stand-in used for deterministic mock smoke tests."""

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
        """Decode dummy output values."""
        return str(output)


class DummyMLLMHandle:
    """Deterministic handle that mimics the shared MLLM interface."""

    is_dummy = True

    def __init__(self):
        self.processor = DummyMLLMProcessor()

    def generate(self, **kwargs: Any) -> list[str]:
        """Generate a deterministic caption from the requested language."""
        language = kwargs.get("language", "zh")
        detailed = bool(kwargs.get("detailed", True))
        if language == "en":
            if detailed:
                return [
                    "Buildings and nearby roads changed between the two dates."
                ]
            return ["A built-up area changed."]
        if detailed:
            return ["两期图像中建筑和道路区域发生了明显变化。"]
        return ["图像中出现了地表变化。"]
