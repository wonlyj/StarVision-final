import json
import hashlib
from pathlib import Path

import pytest

from modules.flood_change_captioning.src.run_state import is_reusable, mark_complete
from modules.flood_change_captioning.src.feature_store import FeatureCacheStore, FeatureCacheWriter
from modules.flood_change_captioning.src.training import (
    load_selected_head,
    masked_binary_cross_entropy,
    train_evidence_candidate,
)
from modules.flood_change_captioning.scripts.train import main


def test_feature_cache_writer_shards_float16_records_and_reader_loads_one_shard(tmp_path: Path):
    import torch

    cache_root = tmp_path / "features"
    writer = FeatureCacheWriter(
        cache_root,
        manifest_sha256="manifest-hash",
        base_model_id="local-qwen",
        shard_size=1,
    )
    assert writer.add("EBD:one", {"t1": torch.zeros(4, 4), "t2": torch.ones(4, 4), "grid_size": [2, 2]}) is True
    assert writer.add("xBD:two", {"t1": torch.ones(4, 4), "t2": torch.zeros(4, 4), "grid_size": [2, 2]}) is True
    writer.finalize()

    store = FeatureCacheStore.open(cache_root)

    assert store.record_ids == {"EBD:one", "xBD:two"}
    assert store.loaded_shard_count == 0
    record = store.get("EBD:one")
    assert record["t1"].dtype == torch.float16
    assert store.loaded_shard_count == 1
    assert len(list((cache_root / "shards").glob("*.pt"))) == 2


def test_feature_cache_writer_reuses_completed_shards_after_restart(tmp_path: Path):
    import torch

    cache_root = tmp_path / "features"
    first = FeatureCacheWriter(cache_root, manifest_sha256="manifest-hash", base_model_id="local-qwen", shard_size=1)
    assert first.add("EBD:one", {"t1": torch.zeros(4, 4), "t2": torch.ones(4, 4), "grid_size": [2, 2]}) is True
    first.finalize()

    resumed = FeatureCacheWriter(cache_root, manifest_sha256="manifest-hash", base_model_id="local-qwen", shard_size=1)
    assert resumed.add("EBD:one", {"t1": torch.full((4, 4), 99), "t2": torch.full((4, 4), 99), "grid_size": [2, 2]}) is False
    assert resumed.add("xBD:two", {"t1": torch.ones(4, 4), "t2": torch.zeros(4, 4), "grid_size": [2, 2]}) is True
    resumed.finalize()

    assert FeatureCacheStore.open(cache_root).record_ids == {"EBD:one", "xBD:two"}


def test_completed_stage_is_reusable_only_when_identity_matches(tmp_path: Path):
    output = tmp_path / "candidate"
    identity = {"config_hash": "a", "candidate_id": "seed-17"}
    mark_complete(output, identity, {"training_summary.json": b"summary"})

    assert is_reusable(output, identity, ("training_summary.json",)) is True
    assert is_reusable(output, {"config_hash": "changed", "candidate_id": "seed-17"}, ("training_summary.json",)) is False


def test_lora_cli_refuses_a_second_seed_and_all_training_stages_dry_run(capsys):
    for stage in ("capacity", "learning_rate", "final_head"):
        assert main(["--stage", stage, "--dry-run"]) == 0
    assert main(["--stage", "lora", "--seed", "42", "--dry-run"]) == 2
    assert "selected seed" in capsys.readouterr().out


def test_evidence_cli_requires_frozen_inputs_instead_of_an_approval_stub(capsys):
    assert main(["--stage", "capacity"]) == 2
    assert "--manifest" in capsys.readouterr().out


def test_masked_loss_ignores_unknown_labels():
    import torch

    logits = torch.tensor([[0.0, 0.0]])
    targets = torch.tensor([[1.0, -1.0]])
    mask = torch.tensor([[1.0, 0.0]])

    loss = masked_binary_cross_entropy(logits, targets, mask)

    assert torch.isclose(loss, torch.tensor(0.69314718), atol=1e-6)


def test_evidence_candidate_training_writes_reusable_candidate_artifacts(tmp_path: Path):
    import torch

    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"sample_id": "EBD:train", "source_dataset": "EBD", "split": "train", "caption": "Floodwater expanded across roads."},
        {"sample_id": "xBD:dev", "source_dataset": "xBD", "split": "dev", "caption": "Floodwater expanded across farmland."},
    ]
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    identity = tmp_path / "dataset-identity.json"
    identity.write_text(json.dumps({"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}), encoding="utf-8")
    cache = tmp_path / "features"
    writer = FeatureCacheWriter(cache, manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(), base_model_id="local-qwen", shard_size=1)
    for row in rows:
        writer.add(row["sample_id"], {"t1": torch.zeros(4, 4), "t2": torch.ones(4, 4), "grid_size": [2, 2]})
    writer.finalize()

    result = train_evidence_candidate(
        manifest_path=manifest, r0_identity_path=identity, feature_cache_path=cache,
        output_dir=tmp_path / "candidate", hidden_dim=128, learning_rate=1e-3, seed=42, epochs=1,
    )

    assert result["reused"] is False
    assert (tmp_path / "candidate" / "evidence_head.safetensors").is_file()
    assert (tmp_path / "candidate" / "COMPLETE.json").is_file()


def test_evidence_candidate_rejects_legacy_monolithic_feature_cache(tmp_path: Path):
    import torch

    manifest = tmp_path / "manifest.jsonl"
    row = {"sample_id": "EBD:train", "source_dataset": "EBD", "split": "train", "caption": "Floodwater expanded across roads."}
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    identity = tmp_path / "dataset-identity.json"
    identity.write_text(json.dumps({"manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}), encoding="utf-8")
    legacy_cache = tmp_path / "features.pt"
    torch.save({"format_version": "flood-qwen-visual-cache-v1", "base_model_id": "local-qwen", "records": {}}, legacy_cache)

    with pytest.raises(ValueError, match="legacy.*v1"):
        train_evidence_candidate(
            manifest_path=manifest, r0_identity_path=identity, feature_cache_path=legacy_cache,
            output_dir=tmp_path / "candidate", hidden_dim=128, learning_rate=1e-3, seed=42, epochs=1,
        )


def test_selected_head_requires_matching_seed_and_checkpoint_hash(tmp_path: Path):
    checkpoint = tmp_path / "evidence_head.safetensors"
    checkpoint.write_bytes(b"head")
    selection = tmp_path / "selected_head.json"
    selection.write_text(json.dumps({
        "model_seed": 17, "checkpoint_path": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }), encoding="utf-8")

    assert load_selected_head(selection, seed=17)["model_seed"] == 17
    with pytest.raises(ValueError, match="selected seed"):
        load_selected_head(selection, seed=42)
