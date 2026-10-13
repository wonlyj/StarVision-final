"""Natural-language contracts for flood caption generation."""

from __future__ import annotations

import json
from typing import Any, Mapping


def prompt_text() -> str:
    """Return the versioned safety rules used by the positive generation path."""
    return """Binary change evidence only identifies candidate changed regions. It does not prove flooding or disaster damage.

Distinguish objects submerged or obscured by water from structural damage that is directly visible after the flood.
Construction, removal, or other non-flood changes must never be described. If they are the only visible changes, report that no clear flood-related change is visible.

Do not describe shadows, cloud cover, cloud shadows, seasonal vegetation differences, illumination or global color differences, parallax, or registration offsets as flood change or flood damage.

Only describe flooding when the images contain water-specific evidence, such as newly visible continuous water surfaces, expansion from existing water boundaries, inundated roads or farmland, or objects partially covered or surrounded by water.

If an object is visible before but not after, describe it as obscured or not clearly visible unless structural destruction is directly observable. You may describe supported disaster level, economic loss, causality, and permanent destruction. Do not infer casualties or exact inundated area."""


def build_generation_messages(evidence: Mapping[str, Any], *, detailed: bool) -> list[dict[str, Any]]:
    """Build a two-image user message without leaking private nuisance facts."""
    public_evidence = {key: value for key, value in evidence.items() if key != "construction_or_removal"}
    detail = "Include supported coarse location and affected-object detail." if detailed else "Keep the description concise."
    return [{"role": "user", "content": [
        {"type": "image"},
        {"type": "image"},
        {"type": "text", "text": f"Describe only supported flood changes. {detail}\nEvidence: {json.dumps(public_evidence, sort_keys=True)}"},
    ]}]
