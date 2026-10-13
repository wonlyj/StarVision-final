"""Utility functions for visual question answering."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional
import re

from PIL import Image


QUESTION_TYPES = {
    "object_category",
    "presence",
    "quantity",
    "color",
    "shape",
    "size",
    "position",
    "direction",
    "scene",
    "reasoning",
}

QUESTION_TYPE_HINTS = (
    ("quantity", ("how many", "number of", "count", "\u591a\u5c11", "\u51e0")),
    ("presence", ("is there", "are there", "whether", "\u662f\u5426", "\u6709\u6ca1\u6709")),
    ("color", ("color", "colour", "\u989c\u8272", "\u4ec0\u4e48\u8272")),
    ("shape", ("shape", "\u5f62\u72b6", "\u4ec0\u4e48\u5f62")),
    ("direction", ("direction", "heading", "toward", "\u65b9\u5411", "\u671d\u54ea")),
    ("reasoning", ("why", "reason", "because", "\u4e3a\u4ec0\u4e48", "\u539f\u56e0")),
    ("position", ("where", "located", "position", "\u4f4d\u7f6e", "\u54ea\u91cc", "\u4f55\u5904")),
    ("size", ("size", "large", "small", "\u5927\u5c0f", "\u591a\u5927")),
    ("object_category", ("what object", "what type", "what is in", "category", "\u6709\u4ec0\u4e48", "\u4ec0\u4e48\u7c7b\u578b", "\u7c7b\u522b")),
)

REFUSAL_MARKERS = (
    "unable to answer",
    "cannot answer",
    "not enough information",
    "unknown",
    "\u65e0\u6cd5",
    "\u4e0d\u80fd",
    "\u4e0d\u786e\u5b9a",
)

EQUIVALENT_ANSWER_ALIASES = {
    "aircraft": "aircraft",
    "airplane": "aircraft",
    "plane": "aircraft",
}

NUMBER_WORDS = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}


def reject_unknown_inputs(inputs: Dict[str, Any], schema: Dict[str, Any]) -> None:
    """Reject undeclared input fields according to the module schema."""
    allowed = set(schema.get("properties", {}))
    unexpected = sorted(set(inputs) - allowed)
    if unexpected:
        raise ValueError(
            "Unexpected input field(s): " + ", ".join(unexpected)
        )


def resolve_language(inputs: Dict[str, Any], default: str = "zh") -> str:
    """Return a validated answer language."""
    language = inputs.get("language", default)
    if language not in {"zh", "en"}:
        raise ValueError("language must be one of: zh, en")
    return str(language)


def resolve_question_type(inputs: Dict[str, Any], question: str) -> str:
    """Return a validated or heuristically inferred VQA question type."""
    value = inputs.get("question_type")
    if value is None:
        return classify_question_type(question)
    if value not in QUESTION_TYPES:
        raise ValueError(
            "question_type must be one of: " + ", ".join(sorted(QUESTION_TYPES))
        )
    return str(value)


def classify_question_type(question: str) -> str:
    """Classify a question into the canonical ten VQA categories."""
    text = question.lower()
    for question_type, hints in QUESTION_TYPE_HINTS:
        if any(hint in text or hint in question for hint in hints):
            return question_type
    return "scene"


def load_rgb_image(path_value: Any, field_name: str) -> Image.Image:
    """Load one image from a schema-declared path."""
    if not isinstance(path_value, str) or not path_value:
        raise ValueError(f"{field_name} must be a non-empty string path")
    path = Path(path_value).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"{field_name} image not found: {path}")
    with Image.open(path) as image:
        return image.convert("RGB").copy()


def build_prompt(
    *,
    question: str,
    question_type: str,
    language: str,
    refusal_enabled: bool = True,
    include_question_type: bool = True,
) -> str:
    """Build the text-only VQA instruction for chat-template rendering."""
    if language == "en":
        prompt = "Answer the remote-sensing visual question with a short phrase."
        if include_question_type:
            prompt += f"\nQuestion type: {question_type}."
        prompt += f"\nQuestion: {question}"
        if refusal_enabled:
            prompt += (
                "\nIf the image does not contain enough evidence, answer: "
                "unable to answer from the image."
            )
        return prompt

    prompt = (
        "\u8bf7\u6839\u636e\u9065\u611f\u56fe\u50cf\u7528\u7b80\u77ed"
        + "\u8bcd\u8bed\u56de\u7b54\u95ee\u9898\u3002"
    )
    if include_question_type:
        prompt += f"\n\u95ee\u9898\u7c7b\u578b\uff1a{question_type}\u3002"
    prompt += f"\n\u95ee\u9898\uff1a{question}"
    if refusal_enabled:
        prompt += (
            "\n\u5982\u679c\u56fe\u50cf\u8bc1\u636e\u4e0d\u8db3\uff0c"
            + "\u8bf7\u56de\u7b54\uff1a\u65e0\u6cd5\u6839\u636e"
            + "\u56fe\u50cf\u56de\u7b54\u3002"
    )
    return prompt


def build_chat_messages(
    *,
    prompt: str,
    image: Any,
    answer: Optional[str] = None,
) -> list[dict[str, Any]]:
    """Build Qwen2-VL chat messages with an explicit image content item."""
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    if answer is not None:
        messages.append({"role": "assistant", "content": str(answer)})
    return messages


def render_chat_text(
    processor: Any,
    *,
    prompt: str,
    image: Any,
    answer: Optional[str] = None,
    add_generation_prompt: bool = True,
) -> str:
    """Render a Qwen2-VL chat-template text, falling back for simple fakes."""
    apply_chat_template = getattr(processor, "apply_chat_template", None)
    if callable(apply_chat_template):
        return str(apply_chat_template(
            build_chat_messages(prompt=prompt, image=image, answer=answer),
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        ))
    if answer is not None:
        return f"{prompt}\n{answer}"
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


def extract_answer(
    raw_outputs: Any,
    processor: Any = None,
    input_token_count: int = 0,
) -> str:
    """Decode model outputs into a compact, non-empty answer string."""
    if isinstance(raw_outputs, str):
        answer = raw_outputs
    elif (
        isinstance(raw_outputs, list)
        and raw_outputs
        and isinstance(raw_outputs[0], str)
    ):
        answer = raw_outputs[0]
    elif processor is not None and hasattr(processor, "decode"):
        token_ids = first_token_sequence(raw_outputs)
        if input_token_count:
            token_ids = token_ids[input_token_count:]
        answer = processor.decode(token_ids, skip_special_tokens=True)
    else:
        answer = str(raw_outputs)

    answer = " ".join(str(answer).split())
    answer = _strip_answer_prefix(answer)
    if not answer:
        raise ValueError("Generated answer is empty")
    return answer


def should_refuse(answer: str) -> bool:
    """Return whether the answer is an explicit refusal."""
    normalized = answer.lower()
    return any(marker in normalized or marker in answer for marker in REFUSAL_MARKERS)


def normalize_answer(answer: Any) -> str:
    """Normalize an answer for exact-match VQA metrics."""
    text = str(answer or "").strip().lower()
    text = _strip_answer_prefix(text)
    text = re.sub(r"[\s\u3000]+", " ", text)
    text = re.sub(r"^[\.,;:!?，。；：！？\s]+|[\.,;:!?，。；：！？\s]+$", "", text)
    yes_map = {"yes": "yes", "true": "yes", "\u662f": "yes", "\u6709": "yes"}
    no_map = {"no": "no", "false": "no", "\u5426": "no", "\u6ca1\u6709": "no"}
    if text in yes_map:
        return yes_map[text]
    if text in no_map:
        return no_map[text]
    return text


def normalize_equivalent_answer(answer: Any) -> str:
    """Normalize conservative formatting and known remote-sensing aliases."""
    text = normalize_answer(answer)
    if text in NUMBER_WORDS:
        return NUMBER_WORDS[text]
    compact = re.sub(r"[\s\-_]+", "", text)
    return EQUIVALENT_ANSWER_ALIASES.get(compact, compact)


def answers_equivalent(
    prediction: Any,
    reference: Any,
    acceptable_answers: Optional[list[Any]] = None,
) -> bool:
    """Return whether answers match under the conservative local audit rule."""
    predicted = normalize_equivalent_answer(prediction)
    candidates = [reference, *(acceptable_answers or [])]
    return any(
        predicted == normalize_equivalent_answer(candidate)
        for candidate in candidates
    )


def _strip_answer_prefix(text: str) -> str:
    prefixes = (
        "answer:",
        "a:",
        "\u7b54\u6848\uff1a",
        "\u7b54\u6848:",
    )
    stripped = text.strip()
    lowered = stripped.lower()
    for prefix in prefixes:
        if lowered.startswith(prefix):
            return stripped[len(prefix):].strip()
    return stripped
