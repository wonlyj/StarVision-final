"""Generate frozen R6 test predictions from the R4 evidence head and R5 LoRA.

This is a frozen-test tool: it consumes only content-addressed R0/R4/R5 artifacts
and the frozen gating thresholds, and writes exactly one non-empty caption per
frozen test sample_id. It never modifies the manifest, split, prompt, or threshold
files. Every caption passes the flood safety filter (forbidden content falls back
to the conservative no-clear-flood caption, mirroring production safety behavior).
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

import torch

from modules.flood_change_captioning.src.contracts import MODULE_NAME, NO_CLEAR_FLOOD_CAPTIONS
from modules.flood_change_captioning.src.feature_store import FeatureCacheStore
from modules.flood_change_captioning.src.gating import apply_flood_gate
from modules.flood_change_captioning.src.model import FloodEvidenceHead, FloodTemporalAdapter
from modules.flood_change_captioning.src.prompts import build_generation_messages, prompt_text
from modules.flood_change_captioning.src.runtime import (
    forbidden_caption_reason,
    generate_with_shared_handle,
    read_rgb_pair,
)

# WATER_CHANGES = (new_water, expanded_water, water_color_or_turbidity_change, no_visible_water_change)
_WATER_LABEL_INDICES = {"new_water": 0, "expanded_water": 1, "water_color_or_turbidity_change": 2}
_OUTPUT_LANGUAGE = "en"  # frozen test references and LoRA captions are English


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate frozen R6 flood test predictions")
    parser.add_argument("--manifest", help="frozen R0 manifest.jsonl")
    parser.add_argument("--r0-identity", help="matching R0 dataset-identity.json")
    parser.add_argument("--feature-cache", help="identity-bound R0.5 feature cache directory")
    parser.add_argument("--selected-head", help="R4 selected_head.json")
    parser.add_argument("--thresholds", help="frozen gating_thresholds.json")
    parser.add_argument("--lora-adapter", help="R5 final LoRA adapter directory")
    parser.add_argument("--base-model", help="local Qwen2-VL base model directory")
    parser.add_argument("--data-root", help="RSCC data root for EBD logical paths")
    parser.add_argument("--derived-xbd-root", help="validated derived xBD parts root")
    parser.add_argument("--output", help="predictions.jsonl destination")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.dry_run:
        print(json.dumps({"stage": "R6", "action": "generate_test_predictions", "writes": False, "selection": False}))
        return 0
    required = ("manifest", "r0_identity", "feature_cache", "selected_head", "thresholds",
                "lora_adapter", "base_model", "data_root", "derived_xbd_root", "output")
    missing = [f"--{name.replace('_', '-')}" for name in required if not getattr(args, name)]
    if missing:
        print(f"[generate_test_predictions] required: {', '.join(missing)}")
        return 2
    try:
        _generate(
            manifest_path=Path(args.manifest), identity_path=Path(args.r0_identity),
            feature_cache_path=Path(args.feature_cache), selected_head_path=Path(args.selected_head),
            thresholds_path=Path(args.thresholds), lora_adapter_path=Path(args.lora_adapter),
            base_model_path=Path(args.base_model), data_root=Path(args.data_root),
            derived_xbd_root=Path(args.derived_xbd_root), output_path=Path(args.output),
            device=args.device, max_new_tokens=args.max_new_tokens,
        )
        return 0
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"[generate_test_predictions] {error}")
        return 2


def _generate(*, manifest_path: Path, identity_path: Path, feature_cache_path: Path,
              selected_head_path: Path, thresholds_path: Path, lora_adapter_path: Path,
              base_model_path: Path, data_root: Path, derived_xbd_root: Path,
              output_path: Path, device: str, max_new_tokens: int) -> None:
    manifest_bytes = manifest_path.read_bytes()
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if identity.get("manifest_sha256") != manifest_hash:
        raise ValueError("R0 identity does not match manifest bytes")

    cache = FeatureCacheStore.open(feature_cache_path)
    if cache.manifest_sha256 != manifest_hash:
        raise ValueError("feature cache does not match frozen manifest bytes")

    threshold = _load_threshold(thresholds_path)
    selection = json.loads(selected_head_path.read_text(encoding="utf-8"))
    checkpoint = Path(str(selection.get("checkpoint_path", "")))
    if not checkpoint.is_file():
        raise ValueError("selected evidence checkpoint is missing")
    actual_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if actual_hash != selection.get("checkpoint_sha256"):
        raise ValueError("selected evidence checkpoint hash mismatch")
    if int(selection.get("model_seed", -1)) != 17:
        raise ValueError("R6 must be generated from the R4-selected seed-17 head")

    rows = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    test_rows = [row for row in rows if row.get("split") == "test"]
    if not test_rows:
        raise ValueError("frozen manifest contains no test rows")
    missing_cache = [row["sample_id"] for row in test_rows if row["sample_id"] not in cache.record_ids]
    if missing_cache:
        raise ValueError(f"feature cache does not cover test records: {len(missing_cache)}")

    checkpoint_payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    hidden_dim = int(checkpoint_payload["identity"]["hidden_dim"])
    adapter = FloodTemporalAdapter(feature_dim=cache.feature_dim, hidden_dim=hidden_dim).to(device)
    head = FloodEvidenceHead(hidden_dim=hidden_dim).to(device)
    adapter.load_state_dict(checkpoint_payload["adapter"])
    head.load_state_dict(checkpoint_payload["head"])
    adapter.eval()
    head.eval()

    from shared.mllm_runtime import get_shared_mllm_handle
    handle = get_shared_mllm_handle(
        {"shared_mllm": {"model_path": str(base_model_path), "device": device,
                         "precision": "int4", "local_files_only": True}},
        adapter_name=MODULE_NAME,
        adapter_path=str(lora_adapter_path),
    )

    predictions: list[dict[str, str]] = []
    flood_specific_count = 0
    safety_fallback_count = 0
    with torch.no_grad():
        for index, row in enumerate(test_rows, start=1):
            if index % 25 == 0 or index == len(test_rows):
                print(f"[generate_test_predictions] {index}/{len(test_rows)}", flush=True)
            sample_id = str(row["sample_id"])
            scores = _evidence_scores(cache, adapter, head, sample_id)
            gate = apply_flood_gate(scores, threshold=threshold, candidate_change=False)
            if gate.flood_specific:
                flood_specific_count += 1
                first_path, second_path = _resolve_image(row["image_t1"], data_root, derived_xbd_root), _resolve_image(
                    row["image_t2"], data_root, derived_xbd_root
                )
                images = read_rgb_pair(str(first_path), str(second_path))
                messages = build_generation_messages(gate.evidence, detailed=True)
                caption = generate_with_shared_handle(
                    handle, processor=handle.processor, messages=messages,
                    system_prompt=prompt_text(), images=images, max_new_tokens=max_new_tokens,
                )
                if not caption.strip() or forbidden_caption_reason(caption):
                    caption = NO_CLEAR_FLOOD_CAPTIONS[_OUTPUT_LANGUAGE]
                    safety_fallback_count += 1
            else:
                caption = NO_CLEAR_FLOOD_CAPTIONS[_OUTPUT_LANGUAGE]
            predictions.append({"sample_id": sample_id, "caption": caption})

    if len(predictions) != len({row["sample_id"] for row in test_rows}):
        raise ValueError("generated predictions do not cover exactly the frozen test sample set")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8")
    summary = {"predicted": len(predictions), "flood_specific": flood_specific_count,
               "safety_fallback": safety_fallback_count, "threshold": threshold,
               "selected_head": str(checkpoint), "output": str(output_path)}
    print(json.dumps(summary, sort_keys=True))


def _evidence_scores(cache: FeatureCacheStore, adapter: FloodTemporalAdapter,
                     head: FloodEvidenceHead, sample_id: str) -> dict[str, float]:
    device = next(adapter.parameters()).device
    cached = cache.get(sample_id)
    first = torch.as_tensor(cached["t1"]).float().to(device)
    second = torch.as_tensor(cached["t2"]).float().to(device)
    grid_size = tuple(int(value) for value in cached["grid_size"])
    temporal = adapter(first.unsqueeze(0), second.unsqueeze(0), grid_size=grid_size)
    water_logits = head(temporal)["public_logits"]["water_changes"].squeeze(0)
    probabilities = torch.sigmoid(water_logits)
    return {label: float(probabilities[_WATER_LABEL_INDICES[label]].item())
            for label in _WATER_LABEL_INDICES}


def _load_threshold(path: Path) -> float:
    document = json.loads(path.read_text(encoding="utf-8"))
    threshold = float(document.get("water_specific_threshold", -1))
    if not 0 <= threshold <= 1:
        raise ValueError("gating threshold must be within [0, 1]")
    return threshold


def _resolve_image(logical: str, data_root: Path, derived_xbd_root: Path) -> Path:
    path = Path(logical)
    if path.parts[0] == "EBD":
        return data_root / path
    if len(path.parts) >= 3 and path.parts[0] == "xBD":
        return derived_xbd_root / path.parts[1] / Path(*path.parts[2:])
    raise ValueError(f"unsupported logical image path: {logical}")


if __name__ == "__main__":
    raise SystemExit(main())
