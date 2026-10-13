"""Versioned weak-label extraction for flood evidence training."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final

from modules.flood_change_captioning.src.contracts import (
    OBJECT_TYPES,
    VISIBLE_DAMAGE_OBJECT_TYPES,
    WATER_CHANGES,
)


POSITIVE: Final = 1
NEGATIVE: Final = 0
UNKNOWN: Final = -1
EVIDENCE_EXTRACTOR_VERSION: Final = "flood-evidence-labels-v1"


@dataclass(frozen=True)
class EvidenceTargets:
    """Tri-state weak labels and an explicit loss mask for one caption."""

    labels: dict[str, dict[str, int]]
    loss_mask: dict[str, dict[str, int]]
    gate_hard_negative: bool


def extract_evidence_targets(
    caption: str | None,
    *,
    quarantine_kind: str | None = None,
) -> EvidenceTargets:
    """Extract only text-supported labels; silence remains unknown."""
    labels = {
        "water_changes": {label: UNKNOWN for label in WATER_CHANGES},
        "affected_objects": {label: UNKNOWN for label in OBJECT_TYPES},
        "obscured_or_missing_objects": {label: UNKNOWN for label in OBJECT_TYPES},
        "visible_structural_damage_objects": {
            label: UNKNOWN for label in VISIBLE_DAMAGE_OBJECT_TYPES
        },
    }
    if quarantine_kind in {"construction_or_removal", "nuisance_change"}:
        for label in labels["water_changes"]:
            labels["water_changes"][label] = NEGATIVE
        return _targets(labels, gate_hard_negative=True)

    text = (caption or "").lower()
    if re.search(r"\b(?:expand(?:ed|s|ing)?|larger)\b", text):
        labels["water_changes"]["expanded_water"] = POSITIVE
    if re.search(r"\b(?:new(?:ly)?\s+(?:visible\s+)?water|water\s+(?:appears|appeared))\b", text):
        labels["water_changes"]["new_water"] = POSITIVE
    if re.search(r"\b(?:turbid|turbidity|muddy\s+water|water\s+color)\b", text):
        labels["water_changes"]["water_color_or_turbidity_change"] = POSITIVE

    objects = _objects_in_text(text)
    if re.search(r"\b(?:covered|inundated|surrounded|submerged)\b", text):
        for label in objects:
            labels["affected_objects"][label] = POSITIVE
    if re.search(r"\b(?:obscured|not\s+(?:clearly\s+)?visible|no\s+longer\s+(?:clearly\s+)?visible|hidden)\b", text):
        for label in objects:
            labels["obscured_or_missing_objects"][label] = POSITIVE
    if re.search(r"\b(?:visibly\s+broken|visible\s+structural\s+damage|collapsed)\b", text):
        if "bridge" in text or "road" in text:
            labels["visible_structural_damage_objects"]["roads"] = POSITIVE
        if re.search(r"\b(?:building|house|structure)\b", text):
            labels["visible_structural_damage_objects"]["buildings"] = POSITIVE

    return _targets(labels, gate_hard_negative=False)


def _targets(labels: dict[str, dict[str, int]], *, gate_hard_negative: bool) -> EvidenceTargets:
    loss_mask = {
        group: {label: int(value != UNKNOWN) for label, value in values.items()}
        for group, values in labels.items()
    }
    return EvidenceTargets(labels, loss_mask, gate_hard_negative)


def _objects_in_text(text: str) -> set[str]:
    matched: set[str] = set()
    if re.search(r"\b(?:building|buildings|house|houses)\b", text):
        matched.add("buildings")
    if re.search(r"\b(?:road|roads|bridge|bridge\s+deck)\b", text):
        matched.add("roads")
    if re.search(r"\b(?:field|fields|farmland|crop|crops)\b", text):
        matched.add("farmland")
    if re.search(r"\b(?:vegetation|trees|tree|forest)\b", text):
        matched.add("vegetation")
    return matched or {"other"}
