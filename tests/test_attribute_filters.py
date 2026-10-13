"""Shared attribute-filter vocabulary behavior."""

from shared.attribute_filters import SUPPORTED_COLOR_FILTERS, extract_color


def test_extract_color_supports_bilingual_runtime_queries() -> None:
    assert extract_color("How many red cars are visible?") == "red"
    assert extract_color("统计银灰色车辆") == "silver"
    assert extract_color("统计所有车辆") is None
    assert extract_color("Count vehicles in this infrared image") is None


def test_supported_color_filters_are_stable() -> None:
    assert SUPPORTED_COLOR_FILTERS == (
        "red", "white", "blue", "black", "yellow", "green", "gray", "silver",
    )
