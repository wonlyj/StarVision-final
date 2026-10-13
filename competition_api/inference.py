"""Question adaptation at the API boundary; no extra expert/model calls."""

from __future__ import annotations

from dataclasses import dataclass
import re

from competition_api.protocol import PredictRequest, prompt_for_request
from shared.object_labels import OBJECT_TYPE_ALIASES
from shared.referring_expressions import normalize_referring_expression


_CJK = re.compile(r"[\u4e00-\u9fff]")
_POSITIONS = {
    "左上角": "at the top-left corner of the image", "左上方": "at the top-left of the image",
    "右上角": "at the top-right corner of the image", "右上方": "at the top-right of the image",
    "左下角": "at the bottom-left corner of the image", "左下方": "at the bottom-left of the image",
    "右下角": "at the bottom-right corner of the image", "右下方": "at the bottom-right of the image",
    "左侧": "on the left side of the image", "左边": "on the left side of the image",
    "右侧": "on the right side of the image", "右边": "on the right side of the image",
    "上方": "at the top of the image", "顶部": "at the top of the image",
    "下方": "at the bottom of the image", "底部": "at the bottom of the image",
    "中央": "in the center of the image", "中心": "in the center of the image",
    "中间": "in the center of the image",
}
_RELATIONS = {
    "左侧": "to the left of", "左边": "to the left of",
    "右侧": "to the right of", "右边": "to the right of",
    "上方": "above", "下方": "below", "旁边": "next to",
    "附近": "near", "相邻": "next to",
}
_WORDS = {
    "最大的": "largest", "最大": "largest", "最小的": "smallest", "最小": "smallest",
    "最靠左": "leftmost", "最靠右": "rightmost", "最左侧": "leftmost", "最右侧": "rightmost",
    "大型": "large", "大的": "large", "小型": "small", "小的": "small",
    "深红色": "dark red", "浅红色": "light red", "深色": "dark", "浅色": "light",
    "红色": "red", "蓝色": "blue", "绿色": "green", "黄色": "yellow",
    "白色": "white", "黑色": "black", "灰色": "gray", "棕色": "brown",
    "圆形": "circular", "矩形": "rectangular", "长方形": "rectangular",
    "道路": "road", "公路": "road", "跑道": "runway", "停车场": "parking lot",
    "厂房": "warehouse", "仓库": "warehouse", "树木": "trees", "树": "tree",
    "建筑群": "buildings", "住宅": "house",
    "一个": "", "一栋": "", "一辆": "", "一艘": "", "一架": "", "一座": "",
    "的": "",
}
for _aliases in OBJECT_TYPE_ALIASES.values():
    _english = next(alias for alias in _aliases if alias.isascii())
    for _alias in _aliases:
        if _CJK.search(_alias):
            _WORDS.setdefault(_alias, _english)
_WORD_PATTERN = re.compile("|".join(re.escape(word) for word in sorted(_WORDS, key=len, reverse=True)))
_RELATION_PATTERN = "|".join(re.escape(word) for word in sorted(_RELATIONS, key=len, reverse=True))


def _clean_target(question: str) -> str:
    """Remove only recognizable task/format wrappers, preserving descriptions."""
    text = question.strip()
    marker = re.search(r"(?:referring expression|target description|目标描述|指代表达|目标)\s*[:：]\s*", text, re.I)
    if marker:
        text = text[marker.end():]
    else:
        # Some grounding tasks put the target after a generic Description:
        # marker following a long coordinate-format instruction. That wrapper
        # must not consume the existing head's 32-token text window.
        description = re.search(r"\bdescription\s*[:：]\s*", text, re.I)
        if description:
            prefix = text[:description.start()]
            if not prefix.strip() or re.search(r"\b(?:bounding\s+box|bbox|coordinates?|xmin|xyxy)\b", prefix, re.I):
                text = text[description.end():]
    # A format instruction is not part of the referring expression. Require both
    # an instruction verb and coordinate/answer vocabulary before removing it.
    text = re.split(
        r"(?:[。；;，.\n]|,\s*)\s*(?:(?:and|please)\s+)*(?:return|output|respond with|provide|give)\b"
        r"(?=[^。；;]*\b(?:box|bbox|coordinates?|xyxy|array|answer)\b)", text, maxsplit=1, flags=re.I,
    )[0]
    text = re.split(
        r"[。；;，,\n]\s*(?:并|且|请)*(?:只|仅)?(?:返回|输出|给出)"
        r"(?=[^。；;]*(?:坐标|边界框|bbox|答案|数组))", text, maxsplit=1, flags=re.I,
    )[0]
    for _ in range(4):
        previous = text
        text = re.sub(r"^请(?:你|帮我)?(?=(?:在|给出|返回|输出|标注|画出|框出|定位|找出|找到|标记|标出|圈出))", "", text)
        text = re.sub(
            r"^(?:in|on)\s+(?:(?:the|this|provided)\s+)*(?:(?:satellite|aerial|remote.sensing)\s+)?"
            r"(?:image|picture|photograph)\s*[,，:]\s*", "", text, flags=re.I,
        )
        text = re.sub(
            r"^(?:please\s+)?(?:locate|find|identify|ground|mark|draw\s+(?:a|the)\s+bounding\s+box\s+around|"
            r"(?:give|return|provide)\s+(?:the\s+)?(?:bbox|bounding\s+box)\s+(?:of|for))\s+", "", text, flags=re.I,
        )
        text = re.sub(r"^(?:where\s+is|what\s+is\s+the\s+(?:bbox|bounding\s+box)\s+of)\s+", "", text, flags=re.I)
        text = re.sub(r"^(?:请(?:你|帮我)?|帮我)?\s*(?:框出|定位出?|找出|找到|标记出?|标出|圈出|给出|返回|输出|标注|画出)\s*", "", text)
        text = re.sub(r"^(?:在)?(?:这张|该|所给的?|下面的)?(?:遥感影像|遥感图像|图像|影像|图片|画面|图)(?:中|内)?(?:的)?", "", text)
        if text == previous:
            break
    text = re.sub(r"的(?:边界框|框坐标|边界框坐标)\s*[。？?]?\s*$", "", text)
    text = text.strip(" \t\r\n。？?;；.")
    if len(text) >= 2 and (text[0], text[-1]) in {('"', '"'), ("'", "'"), ("“", "”"), ("‘", "’")}:
        text = text[1:-1].strip()
    return " ".join((text or question.strip()).split())


def _noun_phrase(text: str) -> str | None:
    translated = _WORD_PATTERN.sub(lambda match: " " + _WORDS[match.group()] + " ", text)
    if _CJK.search(translated):
        return None  # Do not silently delete an unknown target or qualifier.
    translated = " ".join(translated.split()).strip(" ,，.")
    translated = re.sub(r"^(?:the|a|an)\s+", "", translated, flags=re.I)
    return translated or None


def _compact_grounding_target(text: str, max_tokens: int) -> str:
    """Keep a complete primary target when neighbor prose exceeds the head window."""
    from modules.visual_grounding.src.model import tokenize_text

    if len(tokenize_text(text)) <= max_tokens:
        return text
    primary = re.fullmatch(
        r"(?:the target is|the (?P<subject>area|object|building|vehicle|boat|ship) "
        r"to be (?:located|identified) is)\s+(?P<target>[^.!?]+)\.\s+(?P<neighbors>.+)",
        text, flags=re.I,
    )
    if not primary:
        comma = re.fullmatch(r"to locate\s+(.+?),\s*((?:above|below)\s+it\b.+)", text, flags=re.I)
        if not comma:
            return text
        target, neighbors = comma.groups()
    else:
        target, neighbors = primary["target"], primary["neighbors"]
        if re.match(r"(?:in|at|on|above|below|near|between)\b", target, flags=re.I):
            target = "the " + primary["subject"].lower() + " " + target if primary["subject"] else target
    # Only a self-contained absolute image location qualifies. Keep descriptions
    # needing reference objects, or additional target qualifiers, in full.
    if not re.search(
        r"\b(?:top[ -]+left|top[ -]+right|upper[ -]+left|upper[ -]+right|"
        r"bottom[ -]+left|bottom[ -]+right|lower[ -]+left|lower[ -]+right|"
        r"top|bottom|left|right|center|centre|middle)"
        r"(?:\s+(?:area|part|side|corner|portion|region|section|half))?\s+of\s+(?:the\s+)?(?:image|scene)\b",
        target, flags=re.I,
    ) or len(tokenize_text(target)) > max_tokens:
        return text
    if not re.match(
        r"(?:to\s+(?:its|the)\s+(?:left|right|lower|upper|north|south|east|west)|"
        r"(?:above|below)\s+(?:it|this|the)|adjacent\s+to|on\s+the\s+(?:left|right)|it\s+is\s+flanked)\b",
        neighbors, flags=re.I,
    ) or re.search(r"\b(?:target|located area|it(?:self)?\s+(?:has|features))\b", neighbors, flags=re.I):
        return text
    return target.strip()


def grounding_expression(question: str, max_tokens: int = 32) -> str:
    """Use the existing normalizer, then conservative bilingual grammar rules."""
    text = _clean_target(question)
    normalized = normalize_referring_expression(text)
    if not _CJK.search(normalized):
        return _compact_grounding_target(normalized, max_tokens)
    # In Chinese, the reference precedes the target. Keep their roles rather
    # than replacing words in-place (which would invert the intended relation).
    relation = re.fullmatch(
        rf"(?:位于|在)?(.+?)(?:的)?({_RELATION_PATTERN})的(.+)", text,
    )
    if relation:
        reference, position, target = relation.groups()
    else:
        relation = re.fullmatch(rf"(.+?)(?:位于|在)(.+?)(?:的)?({_RELATION_PATTERN})", text)
        if relation:
            target, reference, position = relation.groups()
    if relation:
        target_en, reference_en = _noun_phrase(target), _noun_phrase(reference)
        if target_en and reference_en:
            return f"The {target_en} {_RELATIONS[position]} the {reference_en}."
        return text
    for position in sorted(_POSITIONS, key=len, reverse=True):
        match = re.fullmatch(rf"(?:位于|在)?{position}(?:的)?(.+)", text)
        if match:
            target_en = _noun_phrase(match[1])
            if target_en:
                return f"The {target_en} {_POSITIONS[position]}."
            return text
    target_en = _noun_phrase(text)
    return f"The {target_en}." if target_en else text


@dataclass(frozen=True)
class TextInferencePlan:
    prompt: str
    allowed_values: list[str] | None
    caption_prompt: str | None = None
    position_prompt: str | None = None


_REGION_NAMES = {
    "top left": "top_left", "upper left": "top_left",
    "top right": "top_right", "upper right": "top_right",
    "bottom left": "bottom_left", "lower left": "bottom_left",
    "bottom right": "bottom_right", "lower right": "bottom_right",
    "left": "left", "right": "right", "top": "top", "upper": "top",
    "bottom": "bottom", "lower": "bottom", "center": "center",
    "centre": "center", "middle": "center",
    "middle left": "left", "middle right": "right",
    "top center": "top", "upper center": "top", "bottom center": "bottom", "lower center": "bottom",
}
_REGION_LABELS = set(_REGION_NAMES.values()) | {"none"}
_CAPTION_POSITION = re.compile(
    r"\b(?:in|on|at|towards?)\s+(?:the\s+)?(?P<position>"
    + "|".join(re.escape(name).replace(r"\ ", r"[\s_-]+") for name in sorted(_REGION_NAMES, key=len, reverse=True))
    + r")\b", re.I,
)


def region_from_caption(caption: str, allowed_values: list[str]) -> str | None:
    """Convert one explicit absolute image location; do not guess from prose."""
    if not isinstance(caption, str) or re.search(r"\b(?:no(?:\s+\w+){0,2}\s+changes?|unchanged)\b", caption, re.I):
        return None
    locations = set()
    for match in _CAPTION_POSITION.finditer(caption):
        tail = caption[match.end():].lstrip()
        tail = re.sub(r"^(?:[-\s]*hand\s+)?(?:side|area|part|corner|portion|region|half)\b\s*", "", tail, flags=re.I)
        # 'to the right of a road' is a relative relation, not an image region.
        if tail and tail[0] not in ".,;!":
            if not re.match(r"of\s+(?:(?:the|this)\s+)?(?:image|scene|picture|frame|photograph)\b", tail, re.I):
                return None
        name = re.sub(r"[\s_-]+", " ", match["position"].lower())
        locations.add(_REGION_NAMES[name])
    if len(locations) != 1:
        return None
    canonical = next(iter(locations))
    matches = [value for value in allowed_values if value.casefold() == canonical]
    return matches[0] if len(matches) == 1 else None


def text_inference_plan(request: PredictRequest) -> TextInferencePlan:
    """Keep baseline decoding; use the same caption adapter for region evidence."""
    constraint = request.response_constraint
    allowed = constraint.values if constraint.type in {"enum", "single_choice"} else None
    caption_prompt = None
    position_prompt = None
    if (len(request.images) == 2 and constraint.type == "enum"
            and constraint.question_form == "change_region" and allowed
            and {value.casefold() for value in allowed} <= _REGION_LABELS):
        caption_prompt = (
            "Image 1 is before (A); image 2 is after (B). Preserve this order.\n"
            + "Question: " + request.question + "\n"
            + "Describe the land-cover changes between these two remote sensing images in one to three sentences."
        )
        position_prompt = (caption_prompt + " Include where the primary change is located in the image, "
                           "using an absolute direction such as top, bottom, left, right or center.")
    return TextInferencePlan(prompt_for_request(request), allowed, caption_prompt, position_prompt)
