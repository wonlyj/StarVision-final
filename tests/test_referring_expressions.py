"""Shared referring-expression normalization tests."""

from shared.referring_expressions import normalize_referring_expression


def test_simple_chinese_region_maps_to_vrsbench_english() -> None:
    assert normalize_referring_expression("图像右侧的篮球场") == (
        "The basketball court located on the right-hand side of the image."
    )


def test_chinese_qualifiers_are_preserved() -> None:
    assert normalize_referring_expression("图像左上角的小型红色汽车") == (
        "The small red vehicle located at the top-left corner of the image."
    )


def test_english_expression_is_preserved() -> None:
    expression = "The basketball court on the right."

    assert normalize_referring_expression(expression) == expression


def test_multi_object_relation_is_not_simplified() -> None:
    expression = "桥旁边的红色汽车"

    assert normalize_referring_expression(expression) == expression


def test_longest_chinese_object_alias_wins() -> None:
    assert normalize_referring_expression("图像左侧的立交桥") == (
        "The overpass located on the left-hand side of the image."
    )


def test_longest_color_qualifier_wins() -> None:
    assert normalize_referring_expression("图像顶部的深红色船") == (
        "The dark red ship located at the top of the image."
    )


def test_unknown_chinese_modifier_prevents_lossy_rewrite() -> None:
    expression = "图像右侧没有围栏的篮球场"

    assert normalize_referring_expression(expression) == expression


def test_natural_chinese_location_question_is_fully_consumed() -> None:
    assert normalize_referring_expression("图像右侧的篮球场位置在哪？") == (
        "The basketball court located on the right-hand side of the image."
    )


def test_chinese_ui_action_phrase_is_fully_consumed() -> None:
    assert normalize_referring_expression("定位出图像右侧的篮球场") == (
        "The basketball court located on the right-hand side of the image."
    )
