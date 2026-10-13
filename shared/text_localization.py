"""Validate and localize generated text without loading another base model."""

from __future__ import annotations

import re
from typing import Any


def text_matches_language(text: str, language: str) -> bool:
    """Return whether generated text visibly matches ``zh`` or ``en``."""
    normalized = text.strip()
    cjk_count = len(re.findall(r"[\u4e00-\u9fff]", text))
    latin_count = len(re.findall(r"[A-Za-z]", text))
    if re.fullmatch(r"[A-Za-z]", normalized):
        return True
    if cjk_count == 0 and latin_count == 0 and re.search(r"\d", normalized):
        return True
    if language == "zh":
        return cjk_count >= 1 and cjk_count >= max(latin_count // 4, 1)
    if language == "en":
        return latin_count >= 2 and cjk_count == 0
    raise ValueError("language must be one of: zh, en")


def localize_generated_text(
    text: str,
    language: str,
    model_handle: Any,
    *,
    translation_guidance: str | None = None,
) -> str:
    """Translate a mismatched generation with the handle's shared base model."""
    normalized = " ".join(str(text).split())
    if not normalized:
        raise ValueError("Generated text is empty")
    if text_matches_language(normalized, language):
        return normalized

    translator = getattr(model_handle, "translate_text", None)
    translated = (
        translator(normalized, target_language=language)
        if callable(translator)
        else _translate_with_shared_base(
            model_handle,
            normalized,
            target_language=language,
            translation_guidance=translation_guidance,
        )
    )
    translated = " ".join(str(translated).split())
    if not text_matches_language(translated, language):
        raise ValueError(
            "Localized text does not match the requested language"
        )
    return translated


def _translate_with_shared_base(
    model_handle: Any,
    text: str,
    *,
    target_language: str,
    max_new_tokens: int = 256,
    translation_guidance: str | None = None,
) -> str:
    """Translate through an existing runtime without changing its locked API."""
    runtime = getattr(model_handle, "runtime", None)
    if runtime is None or not callable(getattr(runtime, "handle", None)):
        raise ValueError(
            "Generated text does not match the requested language and "
            "the active model handle cannot localize it"
        )
    target_name = (
        "Simplified Chinese" if target_language == "zh" else "English"
    )
    system_prompt = (
        "You are a faithful translator for remote-sensing results. "
        "Preserve every object, count, relation, and uncertainty. "
        "Do not add or remove facts. Output only the translation."
    )
    if translation_guidance:
        system_prompt = f"{system_prompt} {translation_guidance.strip()}"
    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": f"Translate into {target_name}:\n{text}",
        },
    ]
    base_handle = runtime.handle()
    processor = base_handle.processor
    template = getattr(processor, "apply_chat_template", None)
    rendered = (
        template(messages, tokenize=False, add_generation_prompt=True)
        if callable(template)
        else messages[-1]["content"]
    )
    model_inputs = dict(processor(
        text=[rendered],
        return_tensors="pt",
        padding=True,
    ))
    input_count = _sequence_length(model_inputs.get("input_ids"))
    outputs = base_handle.generate(
        **model_inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    translated = _decode_new_text(
        outputs,
        processor,
        input_token_count=input_count,
    )
    if not translated:
        raise ValueError("Base-model translation returned empty text")
    return translated


def _sequence_length(input_ids: Any) -> int:
    shape = getattr(input_ids, "shape", None)
    if shape is not None and len(shape) >= 2:
        return int(shape[-1])
    if isinstance(input_ids, (list, tuple)) and input_ids:
        first = input_ids[0]
        if isinstance(first, (list, tuple)):
            return len(first)
    return 0


def _decode_new_text(
    outputs: Any,
    processor: Any,
    *,
    input_token_count: int,
) -> str:
    if isinstance(outputs, str):
        return outputs.strip()
    first = outputs[0]
    if isinstance(first, str):
        return first.strip()
    generated = first[input_token_count:] if input_token_count else first
    detach = getattr(generated, "detach", None)
    if callable(detach):
        generated = detach().cpu()
    return str(processor.decode(
        generated,
        skip_special_tokens=True,
    )).strip()
