"""Normalize simple Chinese referring expressions for VRSBench heads."""

from __future__ import annotations

import re

from shared.object_labels import OBJECT_TYPE_ALIASES, extract_object_type


_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
_COMPLEX_RELATIONS = (
    "旁边",
    "附近",
    "相邻",
    "之间",
    "内部",
    "外部",
    "围绕",
    "前面",
    "后面",
)
_CHINESE_FILLERS = (
    "遥感影像",
    "遥感图像",
    "图像",
    "影像",
    "图片",
    "画面",
    "位置在哪",
    "位置在哪里",
    "在哪里",
    "在哪儿",
    "哪里",
    "哪儿",
    "帮我",
    "请",
    "定位出",
    "标记出",
    "标出",
    "框出",
    "圈出",
    "找到",
    "找出",
    "定位",
    "位置",
    "位于",
    "处于",
    "目标",
    "这个",
    "那个",
    "一个",
    "一处",
    "的",
    "在",
    "中",
    "里",
    "内",
)
_QUALIFIERS = (
    (("大型", "大的", "大号"), "large"),
    (("小型", "小的", "小号"), "small"),
    (("深红色",), "dark red"),
    (("浅红色",), "light red"),
    (("深色",), "dark-colored"),
    (("浅色",), "light-colored"),
    (("红色", "红"), "red"),
    (("蓝色", "蓝"), "blue"),
    (("绿色", "绿"), "green"),
    (("黄色", "黄"), "yellow"),
    (("白色", "白"), "white"),
    (("黑色", "黑"), "black"),
    (("灰色", "灰"), "gray"),
)
_POSITIONS = (
    (("右下角", "右下方"), "at the bottom-right corner of the image"),
    (("左下角", "左下方"), "at the bottom-left corner of the image"),
    (("右上角", "右上方"), "at the top-right corner of the image"),
    (("左上角", "左上方"), "at the top-left corner of the image"),
    (("右侧", "右边"), "on the right-hand side of the image"),
    (("左侧", "左边"), "on the left-hand side of the image"),
    (("顶部", "上部", "上方"), "at the top of the image"),
    (("底部", "下部", "下方"), "at the bottom of the image"),
    (("中央", "中心", "中间"), "at the center of the image"),
)


def normalize_referring_expression(expression: str) -> str:
    """Map one simple Chinese object-and-region phrase to VRSBench English."""
    normalized = " ".join(str(expression).split())
    if not _CJK_PATTERN.search(normalized):
        return normalized
    if any(term in normalized for term in _COMPLEX_RELATIONS):
        return normalized

    object_types = _mentioned_object_types(normalized)
    if len(object_types) != 1:
        return normalized
    object_type = extract_object_type(normalized, default="")
    if not object_type:
        return normalized
    if _has_unconsumed_chinese(normalized, object_type):
        return normalized

    qualifiers = _english_qualifiers(normalized)
    object_name = _english_object_name(object_type)
    target = " ".join((*qualifiers, object_name))
    position = next(
        (
            english
            for aliases, english in _POSITIONS
            if any(alias in normalized for alias in aliases)
        ),
        "in the image",
    )
    return f"The {target} located {position}."


def _mentioned_object_types(expression: str) -> set[str]:
    """Return all known object types explicitly mentioned in Chinese text."""
    matches = sorted(
        (
            (alias, canonical)
            for canonical, aliases in OBJECT_TYPE_ALIASES.items()
            for alias in aliases
            if not alias.isascii() and alias in expression
        ),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    selected_aliases: list[str] = []
    selected_types: set[str] = set()
    for alias, canonical in matches:
        if any(alias in selected for selected in selected_aliases):
            continue
        selected_aliases.append(alias)
        selected_types.add(canonical)
    return selected_types


def _english_qualifiers(expression: str) -> list[str]:
    """Translate non-overlapping size and color qualifiers in model order."""
    selected_aliases: list[str] = []
    translated: list[str] = []
    for aliases, english in _QUALIFIERS:
        matched = next(
            (alias for alias in aliases if alias in expression),
            None,
        )
        if matched is None:
            continue
        if any(matched in selected for selected in selected_aliases):
            continue
        selected_aliases.append(matched)
        translated.append(english)
    return translated


def _english_object_name(object_type: str) -> str:
    """Use the canonical label's first English detector alias."""
    return next(
        (
            alias
            for alias in OBJECT_TYPE_ALIASES[object_type]
            if alias.isascii()
        ),
        object_type.replace("-", " "),
    )


def _has_unconsumed_chinese(
    expression: str,
    object_type: str,
) -> bool:
    """Reject rewrites that would silently drop unknown Chinese semantics."""
    remaining = expression
    consumable = [
        alias
        for alias in OBJECT_TYPE_ALIASES[object_type]
        if not alias.isascii()
    ]
    consumable.extend(
        alias
        for aliases, _english in _QUALIFIERS
        for alias in aliases
    )
    consumable.extend(
        alias
        for aliases, _english in _POSITIONS
        for alias in aliases
    )
    consumable.extend(_CHINESE_FILLERS)
    for token in sorted(set(consumable), key=len, reverse=True):
        remaining = remaining.replace(token, "")
    return _CJK_PATTERN.search(remaining) is not None
