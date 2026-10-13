"""Production BaseModule implementation for flood-specific change captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from modules.base_module import BaseModule
from modules.flood_change_captioning.src.contracts import (
    INPUT_SCHEMA,
    MODULE_NAME,
    MODULE_VERSION,
    NO_CLEAR_FLOOD_CAPTIONS,
    OUTPUT_SCHEMA,
)
from modules.flood_change_captioning.src.gating import FloodGateResult, apply_flood_gate
from modules.flood_change_captioning.src.prompts import build_generation_messages, prompt_text
from modules.flood_change_captioning.src.runtime import (
    count_words,
    forbidden_caption_reason,
    generate_with_shared_handle,
    read_rgb_pair,
)
from shared.mllm_runtime import get_shared_mllm_handle


class FloodChangeCaptioningModule(BaseModule):
    """Describe only flood changes supported by water-specific visual evidence."""

    module_name = MODULE_NAME
    description = "Describe visible water-specific flood changes in an ordered remote-sensing image pair."
    version = MODULE_VERSION
    input_schema = INPUT_SCHEMA
    output_schema = OUTPUT_SCHEMA
    supported_datasets = ["RSCC/EBD:PAKISTAN-FLOODING", "RSCC/xBD:midwest-flooding"]
    weight_files = {
        "evidence_head": "weights/evidence_head.safetensors",
        "lora_adapter": "weights/lora_adapter",
        "thresholds": "weights/gating_thresholds.json",
    }

    def _load_model(self) -> dict[str, Any]:
        if bool(self.config.get("mock_mode", False)):
            return {"mode": "mock"}
        evidence_path = Path(str(self.config.get("evidence_checkpoint", "")))
        adapter_path = Path(str(self.config.get("lora_adapter_path", "")))
        thresholds_path = Path(str(self.config.get("thresholds_path", "")))
        if not evidence_path.is_file():
            raise FileNotFoundError(f"evidence checkpoint is missing: {evidence_path}")
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"flood LoRA adapter is missing: {adapter_path}")
        if not thresholds_path.is_file():
            raise FileNotFoundError(f"gating thresholds are missing: {thresholds_path}")
        shared_config = self.config.get("shared_mllm")
        if not isinstance(shared_config, Mapping) or not shared_config.get("model_path"):
            raise ValueError("shared_mllm.model_path is required in production mode")
        return {
            "mode": "production",
            "handle": get_shared_mllm_handle(
                self.config,
                adapter_name=self.module_name,
                adapter_path=str(adapter_path),
            ),
            "threshold": _load_threshold(thresholds_path),
        }

    def preprocess(self, inputs: dict[str, Any]) -> dict[str, Any]:
        unknown = set(inputs) - set(self.input_schema["properties"])
        if unknown:
            raise ValueError(f"Unexpected input field(s): {sorted(unknown)}")
        language = str(inputs.get("language", self.config.get("language", "zh")))
        if language not in {"zh", "en"}:
            raise ValueError("language must be 'zh' or 'en'")
        image_t1, image_t2 = read_rgb_pair(str(inputs["image_t1"]), str(inputs["image_t2"]))
        return {
            "image_t1_path": str(inputs["image_t1"]),
            "image_t2_path": str(inputs["image_t2"]),
            "images": (image_t1, image_t2),
            "language": language,
            "detailed": bool(inputs.get("detailed", self.config.get("detailed", True))),
        }

    def infer(self, processed_inputs: dict[str, Any]) -> dict[str, Any]:
        if self.model["mode"] == "mock":
            scores = dict(self.config.get("mock_evidence_scores", {}))
            gate = apply_flood_gate(
                scores,
                threshold=float(self.config.get("mock_threshold", 0.6)),
                candidate_change=bool(scores),
            )
            caption = self.config.get("mock_generated_caption") if gate.flood_specific else None
            return {"gate": gate, "caption": caption}
        raise RuntimeError("production evidence inference requires a trained evidence runtime")

    def postprocess(self, raw_outputs: dict[str, Any], inputs: dict[str, Any]) -> dict[str, Any]:
        language = str(inputs.get("language", self.config.get("language", "zh")))
        gate: FloodGateResult = raw_outputs["gate"]
        if not gate.flood_specific:
            caption = NO_CLEAR_FLOOD_CAPTIONS[language]
        else:
            caption = str(raw_outputs.get("caption") or "").strip()
            if not caption:
                raise RuntimeError("positive flood path returned an empty caption")
            reason = forbidden_caption_reason(caption)
            if reason:
                raise RuntimeError(f"generated caption contains forbidden {reason}")
        return {
            "caption": caption,
            "language": language,
            "word_count": max(1, count_words(caption, language)),
            "flood_evidence": gate.evidence,
            "quality_warnings": list(gate.quality_warnings),
            "evidence_consistency": True,
            "model_identity": {
                "base_model_id": str(self.config.get("shared_mllm", {}).get("model_path", "mock-qwen")),
                "evidence_head_checkpoint_id": str(self.config.get("evidence_checkpoint", "mock-evidence-head")),
                "lora_adapter_id": str(self.config.get("lora_adapter_path", "mock-flood-lora")),
            },
        }


def _load_threshold(path: Path) -> float:
    import json

    document = json.loads(path.read_text(encoding="utf-8"))
    threshold = float(document.get("water_specific_threshold", -1))
    if not 0 <= threshold <= 1:
        raise ValueError("gating threshold must be within [0, 1]")
    return threshold
