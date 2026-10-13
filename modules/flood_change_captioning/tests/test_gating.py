from modules.flood_change_captioning.src.gating import apply_flood_gate


def _scores(**overrides):
    baseline = {
        "new_water": 0.0,
        "expanded_water": 0.0,
        "water_color_or_turbidity_change": 0.0,
        "cloud_or_shadow": 0.0,
        "seasonal_or_illumination": 0.0,
        "misalignment": 0.0,
        "construction_or_removal": 0.0,
    }
    baseline.update(overrides)
    return baseline


def test_construction_only_change_returns_conservative_public_evidence():
    result = apply_flood_gate(_scores(construction_or_removal=0.99), threshold=0.6)

    assert result.flood_specific is False
    assert result.evidence["water_changes"] == ["no_visible_water_change"]
    assert "change_evidence_not_flood_specific" in result.quality_warnings
    assert "construction_or_removal" not in str(result.evidence)


def test_water_evidence_stays_positive_despite_cloud_warning():
    result = apply_flood_gate(_scores(expanded_water=0.95, cloud_or_shadow=0.9), threshold=0.6)

    assert result.flood_specific is True
    assert result.evidence["water_changes"] == ["expanded_water"]
    assert "possible_cloud_or_shadow_change" in result.quality_warnings


def test_binary_change_without_water_signal_cannot_open_flood_gate():
    result = apply_flood_gate(_scores(), threshold=0.6, candidate_change=True)

    assert result.flood_specific is False
    assert "change_evidence_not_flood_specific" in result.quality_warnings
