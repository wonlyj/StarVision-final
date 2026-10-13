import json
from pathlib import Path

from modules.flood_change_captioning.scripts.select_candidate import select_final_head


def _candidate(root: Path, seed: int, score: float, spatial: float) -> Path:
    path = root / f"seed-{seed}"
    path.mkdir()
    (path / "evidence_head.safetensors").write_bytes(b"head")
    (path / "training_summary.json").write_text(json.dumps({"trainable_parameters": 100}), encoding="utf-8")
    (path / "dev_metrics.json").write_text(json.dumps({
        "source_balanced_evidence_macro_f1": score,
        "spatial_macro_f1": spatial,
        "forbidden_conflict_rate": 0.0,
    }), encoding="utf-8")
    return path


def test_final_head_selection_uses_metrics_then_lowest_seed(tmp_path: Path):
    first = _candidate(tmp_path, 42, 0.8, 0.6)
    second = _candidate(tmp_path, 17, 0.8, 0.6)

    selected = select_final_head([first, second])

    assert selected["model_seed"] == 17
    assert len(selected["checkpoint_sha256"]) == 64
