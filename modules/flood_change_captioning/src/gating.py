"""Water-specific gate and public evidence filtering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping


@dataclass(frozen=True)
class FloodGateResult:
    flood_specific: bool
    evidence: dict[str, object]
    quality_warnings: tuple[str, ...]


def apply_flood_gate(
    scores: Mapping[str, float],
    *,
    threshold: float,
    candidate_change: bool = False,
) -> FloodGateResult:
    """Expose flood facts only when a water-specific score clears the frozen threshold."""
    if not 0 <= threshold <= 1:
        raise ValueError("threshold must be within [0, 1]")
    water_labels = ("new_water", "expanded_water", "water_color_or_turbidity_change")
    active_water = [label for label in water_labels if float(scores.get(label, 0.0)) >= threshold]
    warnings = _warnings(scores, threshold)
    if active_water:
        return FloodGateResult(
            True,
            {
                "flood_specific": True,
                "water_changes": active_water,
                "affected_objects": [],
                "spatial_directions": [],
                "spatial_extent": "uncertain",
                "obscured_or_missing_objects": [],
                "visible_structural_damage_objects": [],
                "confidence": max(float(scores[label]) for label in active_water),
            },
            tuple(warnings),
        )
    warnings.extend(["no_visible_flood_change"])
    if candidate_change or any(float(value) >= threshold for value in scores.values()):
        warnings.append("change_evidence_not_flood_specific")
    return FloodGateResult(
        False,
        {
            "flood_specific": False,
            "water_changes": ["no_visible_water_change"],
            "affected_objects": [],
            "spatial_directions": [],
            "spatial_extent": "not_visible",
            "obscured_or_missing_objects": [],
            "visible_structural_damage_objects": [],
            "confidence": max((float(value) for value in scores.values()), default=0.0),
        },
        tuple(dict.fromkeys(warnings)),
    )


def _warnings(scores: Mapping[str, float], threshold: float) -> list[str]:
    warnings: list[str] = []
    if float(scores.get("cloud_or_shadow", 0.0)) >= threshold:
        warnings.append("possible_cloud_or_shadow_change")
    if float(scores.get("seasonal_or_illumination", 0.0)) >= threshold:
        warnings.append("possible_seasonal_or_illumination_change")
    if float(scores.get("misalignment", 0.0)) >= threshold:
        warnings.append("suspected_pair_misalignment")
    return warnings
