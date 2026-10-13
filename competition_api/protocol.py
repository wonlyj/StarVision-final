"""Validate evaluator requests and convert model outputs without guessing."""

from __future__ import annotations

import json
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictInt, StrictStr, model_validator


VERSION = "2.0"
MAX_BODY = 128 * 1024


class APIError(Exception):
    def __init__(self, status: int, code: str):
        self.status = status
        self.code = code
        super().__init__(code)


class ImageReference(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    asset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    mime_type: Literal["image/png", "image/jpeg", "image/webp"]


class Constraint(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    type: Literal["enum", "single_choice", "short_text", "integer", "bbox"]
    values: list[StrictStr] | None = Field(default=None, min_length=1, max_length=256)
    case_insensitive: bool = False
    question_form: str | None = None
    minimum: StrictInt | None = None
    min_length: StrictInt | None = Field(default=None, ge=0, le=4096)
    coordinate_format: Literal["pixel_xyxy"] | None = None
    length: Literal[4] | None = None


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    protocol_version: Literal["2.0"]
    request_id: str = Field(min_length=1, max_length=16384)
    item_id: str = Field(min_length=1, max_length=16384)
    question: str = Field(min_length=1, max_length=16384)
    images: list[ImageReference] = Field(min_length=1, max_length=2)
    response_constraint: Constraint
    # The protocol specifies bbox vs string, not an exhaustive enum of labels.
    answer_type: str = Field(min_length=1, max_length=128)
    choices: dict[StrictStr, StrictStr] | None = None
    image_width: StrictInt | None = Field(default=None, gt=0)
    image_height: StrictInt | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def check_constraint(self):
        kind = self.response_constraint.type
        values = self.response_constraint.values
        if not self.question.strip():
            raise ValueError("empty question")
        if kind in {"enum", "single_choice"}:
            if not values or any(not v.strip() or len(v) > 4096 for v in values) or len(set(values)) != len(values):
                raise ValueError("invalid allowed values")
        if kind == "single_choice":
            if not self.choices or set(self.choices) != set(values or []):
                raise ValueError("choices must match allowed values")
        if (kind == "bbox") != (self.answer_type == "bbox"):
            raise ValueError("bbox answer type mismatch")
        if kind == "bbox" and (len(self.images) != 1 or not self.image_width or not self.image_height):
            raise ValueError("bbox requires one image and original dimensions")
        return self


def prompt_for_request(request: PredictRequest) -> str:
    """Include every choice and constraint, preserving before/after order."""
    constraint = request.response_constraint
    prefix = ""
    if len(request.images) == 2:
        prefix = "Image 1 is before (A); image 2 is after (B). Preserve this order.\n"
    if constraint.type == "single_choice":
        options = "\n".join(f"{key}: {value}" for key, value in (request.choices or {}).items())
        instruction = f"Choices:\n{options}\nReturn only one option identifier from {json.dumps(constraint.values, ensure_ascii=False)}."
    elif constraint.type == "enum":
        instruction = f"Return only one exact value from {json.dumps(constraint.values, ensure_ascii=False)}."
        if constraint.question_form == "change_region":
            instruction += " Identify the region of change between the two images."
    elif constraint.type == "integer":
        instruction = "Return only an integer, with no explanation or units."
        if constraint.minimum is not None:
            instruction += f" Minimum allowed value: {constraint.minimum}."
    else:
        instruction = "Return only a concise answer, with no explanation."
        if constraint.min_length:
            instruction += f" Use at least {constraint.min_length} characters."
    return prefix + request.question + "\n\n" + instruction


def normalize_answer(raw, request: PredictRequest):
    """Only deterministic format conversion; never select a fallback option."""
    kind = request.response_constraint.type
    if kind == "bbox":
        if not isinstance(raw, list) or len(raw) != 4:
            raise APIError(502, "invalid_model_answer")
        if not all(type(v) in (int, float) and math.isfinite(v) for v in raw):
            raise APIError(502, "invalid_model_answer")
        w, h = request.image_width, request.image_height
        if not (0 <= raw[0] < raw[2] <= w and 0 <= raw[1] < raw[3] <= h):
            raise APIError(502, "invalid_model_answer")
        return raw
    if not isinstance(raw, str):
        raise APIError(502, "invalid_model_answer")
    answer = raw.strip()
    # A quoted literal can be unwrapped; prose and unfinished reasoning cannot.
    if answer.startswith('"'):
        try:
            parsed = json.loads(answer)
            if isinstance(parsed, str):
                answer = parsed.strip()
        except ValueError:
            pass
    if not answer or len(answer) > 4096 or "<think>" in answer or "</think>" in answer:
        raise APIError(502, "invalid_model_answer")
    if kind in {"enum", "single_choice"}:
        values = request.response_constraint.values or []
        if answer not in values:
            matches = [v for v in values if v.casefold() == answer.casefold()]
            if (kind == "single_choice" or request.response_constraint.case_insensitive) and len(matches) == 1:
                answer = matches[0]
            else:
                raise APIError(502, "invalid_model_answer")
    if kind == "integer":
        if not re.fullmatch(r"-?(0|[1-9][0-9]*)", answer) or len(answer) > 64:
            raise APIError(502, "invalid_model_answer")
        minimum = request.response_constraint.minimum
        if minimum is not None and int(answer) < minimum:
            raise APIError(502, "invalid_model_answer")
    if kind == "short_text" and len(answer) < (request.response_constraint.min_length or 0):
        raise APIError(502, "invalid_model_answer")
    return answer
