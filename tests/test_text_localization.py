from shared.text_localization import text_matches_language


def test_single_chinese_character_is_a_valid_chinese_answer() -> None:
    assert text_matches_language("是", "zh") is True


def test_single_choice_letter_is_language_neutral() -> None:
    assert text_matches_language("A", "zh") is True
    assert text_matches_language("A", "en") is True
