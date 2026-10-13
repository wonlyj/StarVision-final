"""Caption safety audit that quarantines unsafe source text without rewriting it."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Final


AUDIT_VERSION: Final = "flood-caption-audit-v2"


@dataclass(frozen=True)
class CaptionAuditResult:
    """The immutable decision for one source caption."""

    accepted: bool
    original_caption: str | None
    reasons: tuple[str, ...]
    hard_negative_kind: str | None


_RULES: Final[tuple[tuple[str, str], ...]] = (
    ("casualties", r"\b(?:killed|death|deaths|dead|casualties)\b"),
    ("construction_or_removal", r"\b(?:constructed|construction|demolished|demolition|removed|new\s+buildings?)\b"),
    ("possible_cloud_or_shadow_change", r"\b(?:cloud|clouds|cloud\s+shadow|shadow|shadows)\b"),
    ("possible_seasonal_or_illumination_change", r"\b(?:seasonal|season|illumination|lighting|global\s+color)\b"),
    ("suspected_pair_misalignment", r"\b(?:misalign(?:ed|ment)?|registration\s+offset|parallax)\b"),
)


def audit_caption(value: object) -> CaptionAuditResult:
    """Return a deterministic quarantine decision without modifying source text."""
    if not isinstance(value, str) or not value.strip():
        return CaptionAuditResult(False, None, ("null_or_empty_caption",), None)

    caption = value.strip()
    normalized = caption.lower()
    reasons = tuple(
        name for name, pattern in _RULES if re.search(pattern, normalized, flags=re.IGNORECASE)
    )
    if reasons:
        hard_negative = (
            "construction_or_removal"
            if "construction_or_removal" in reasons
            else _hard_negative_for_nuisance(reasons)
        )
        return CaptionAuditResult(False, caption, reasons, hard_negative)

    if not re.search(r"[a-z]", normalized):
        return CaptionAuditResult(False, caption, ("non_english_caption",), None)
    if not re.search(r"\b(?:water|flood|inundat|submerg)\w*\b", normalized):
        return CaptionAuditResult(False, caption, ("change_evidence_not_flood_specific",), None)
    return CaptionAuditResult(True, caption, (), None)


def _hard_negative_for_nuisance(reasons: tuple[str, ...]) -> str | None:
    auditable = {
        "possible_cloud_or_shadow_change",
        "possible_seasonal_or_illumination_change",
        "suspected_pair_misalignment",
    }
    return "nuisance_change" if set(reasons).issubset(auditable) else None
