from modules.flood_change_captioning.src.caption_audit import audit_caption


def test_safe_natural_caption_is_retained_verbatim():
    caption = "Floodwater has expanded across the southern fields and covers sections of the road."

    result = audit_caption(caption)

    assert result.accepted is True
    assert result.original_caption == caption
    assert result.reasons == ()
    assert result.hard_negative_kind is None


def test_null_caption_is_rejected_without_template_replacement():
    result = audit_caption(None)

    assert result.accepted is False
    assert result.original_caption is None
    assert result.reasons == ("null_or_empty_caption",)


def test_construction_caption_is_isolated_as_a_hard_negative():
    result = audit_caption("Several new buildings were constructed beside the road.")

    assert result.accepted is False
    assert result.hard_negative_kind == "construction_or_removal"
    assert "construction_or_removal" in result.reasons


def test_cloud_shadow_remains_quarantined_when_destruction_is_allowed():
    result = audit_caption(
        "Cloud shadows show that the houses were completely destroyed by the flood."
    )

    assert result.accepted is False
    assert "possible_cloud_or_shadow_change" in result.reasons
    assert "unobservable_destruction" not in result.reasons


def test_disaster_levels_losses_causal_claims_and_permanent_destruction_are_accepted():
    result = audit_caption(
        "The level 3 flood caused $2 million in losses and permanently destroyed buildings."
    )

    assert result.accepted is True
    assert result.reasons == ()


def test_casualties_remain_quarantined_when_other_claims_are_allowed():
    result = audit_caption("The level 3 flood caused $2 million in losses and killed ten people.")

    assert result.accepted is False
    assert result.reasons == ("casualties",)
