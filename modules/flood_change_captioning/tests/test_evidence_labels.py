from modules.flood_change_captioning.src.evidence_labels import (
    UNKNOWN,
    extract_evidence_targets,
)


def test_caption_silence_is_unknown_and_masked_not_negative():
    targets = extract_evidence_targets("Floodwater has expanded across the road.")

    assert targets.labels["water_changes"]["expanded_water"] == 1
    assert targets.labels["water_changes"]["new_water"] == UNKNOWN
    assert targets.loss_mask["water_changes"]["new_water"] == 0


def test_disappearing_object_maps_to_obscuration_not_visible_damage():
    targets = extract_evidence_targets(
        "The buildings are no longer clearly visible after being surrounded by water."
    )

    assert targets.labels["obscured_or_missing_objects"]["buildings"] == 1
    assert targets.labels["visible_structural_damage_objects"]["buildings"] == UNKNOWN


def test_direct_visible_damage_is_distinguished_from_obscuration():
    targets = extract_evidence_targets(
        "Floodwater surrounds the road, and the bridge deck is visibly broken."
    )

    assert targets.labels["visible_structural_damage_objects"]["roads"] == 1
    assert targets.loss_mask["visible_structural_damage_objects"]["roads"] == 1


def test_mechanically_auditable_quarantine_can_make_gate_hard_negative():
    targets = extract_evidence_targets(
        "New buildings were constructed beside the road.",
        quarantine_kind="construction_or_removal",
    )

    assert targets.gate_hard_negative is True
    assert targets.labels["water_changes"]["new_water"] == 0
    assert targets.loss_mask["water_changes"]["new_water"] == 1
