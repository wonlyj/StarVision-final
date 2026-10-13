"""Mock model handle for visual question answering."""

from __future__ import annotations

from typing import Any, List
import re


class DummyVisualQAProcessor:
    """Small processor stand-in used for deterministic mock smoke tests."""

    def apply_chat_template(
        self,
        messages: List[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        """Return a Qwen2-VL-like rendered prompt for dummy tests."""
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
        """Decode dummy output values."""
        return str(output)


class DummyVisualQAHandle:
    """Deterministic handle that mimics the shared MLLM interface."""

    is_dummy = True

    def __init__(self):
        self.processor = DummyVisualQAProcessor()

    def generate(self, **kwargs: Any) -> list[str]:
        """Generate a deterministic answer from the question type."""
        question = str(kwargs.get("question", ""))
        question_type = str(kwargs.get("question_type", "scene"))
        language = str(kwargs.get("language", "zh"))
        normalized = question.lower()

        if _asks_absent_aircraft(normalized, question):
            return [_refusal(language)]
        if question_type == "presence":
            if language == "en":
                return ["yes"]
            return ["是"]
        if question_type == "quantity":
            numbers = re.findall(r"\d+", normalized)
            if numbers:
                return [numbers[0]]
            return ["2"]
        if question_type == "color":
            return ["white" if language == "en" else "白色"]
        if question_type == "position":
            return ["center" if language == "en" else "图像中央"]
        if question_type == "direction":
            return ["north-south" if language == "en" else "南北方向"]
        if question_type == "object_category":
            return ["building" if language == "en" else "建筑物"]
        if question_type == "reasoning":
            if language == "en":
                return ["because the area has open space and road access"]
            return ["因为该区域开阔且道路通达"]
        if question_type == "shape":
            return ["rectangular" if language == "en" else "矩形"]
        if question_type == "size":
            return ["medium" if language == "en" else "中等"]
        return ["remote sensing scene" if language == "en" else "遥感场景"]


def _asks_absent_aircraft(normalized: str, question: str) -> bool:
    return (
        "aircraft" in normalized
        or "airplane" in normalized
        or "plane" in normalized
        or "\u98de\u673a" in question
    )


def _refusal(language: str) -> str:
    if language == "en":
        return "unable to answer from the image"
    return "无法根据图像回答"
