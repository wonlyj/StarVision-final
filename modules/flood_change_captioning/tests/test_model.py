import torch

from modules.flood_change_captioning.src.model import FloodEvidenceHead, FloodTemporalAdapter


def test_temporal_adapter_and_evidence_head_emit_public_and_internal_logits():
    adapter = FloodTemporalAdapter(feature_dim=8, hidden_dim=8, num_heads=2)
    head = FloodEvidenceHead(hidden_dim=8)

    output = head(adapter(torch.ones(2, 4, 8), torch.zeros(2, 4, 8), grid_size=(2, 2)))

    assert output["spatial_tokens"].shape == (2, 4, 8)
    assert set(output["public_logits"]) >= {
        "water_changes",
        "affected_objects",
        "obscured_or_missing_objects",
        "visible_structural_damage_objects",
    }
    assert set(output["internal_logits"]) >= {"nuisance", "non_flood_change"}


def test_temporal_adapter_stays_within_parameter_budget():
    adapter = FloodTemporalAdapter(feature_dim=32, hidden_dim=128, num_heads=4)

    assert sum(parameter.numel() for parameter in adapter.parameters()) <= 10_000_000
