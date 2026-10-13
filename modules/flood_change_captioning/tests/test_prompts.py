from modules.flood_change_captioning.src.prompts import build_generation_messages, prompt_text


def test_prompt_contains_all_required_discrimination_rules():
    text = prompt_text()

    for required in (
        "candidate changed regions",
        "Construction, removal",
        "cloud cover",
        "water-specific evidence",
        "obscured or not clearly visible",
    ):
        assert required in text


def test_prompt_allows_authorized_damage_severity_loss_and_causality_claims():
    text = prompt_text()

    assert "You may describe supported disaster level, economic loss, causality, and permanent destruction." in text
    assert "Do not infer casualties or exact inundated area." in text


def test_generation_messages_have_exactly_two_image_items_and_no_construction_fact():
    messages = build_generation_messages(
        {"water_changes": ["expanded_water"], "affected_objects": ["roads"]},
        detailed=True,
    )

    content = messages[0]["content"]
    assert [item["type"] for item in content] == ["image", "image", "text"]
    assert "construction" not in content[-1]["text"].lower()
