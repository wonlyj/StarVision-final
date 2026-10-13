"""Change captioning task module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import logging

from modules.base_module import BaseModule
from modules.change_captioning.src.model import DummyMLLMHandle
from modules.change_captioning.src.utils import (
    build_prompt,
    count_words,
    extract_caption,
    input_token_count,
    load_rgb_images,
    reject_unknown_inputs,
    render_chat_text,
    resolve_detailed,
    resolve_language,
)
from shared.mllm_runtime import get_shared_mllm_handle
from shared.generation import generate_with_model
from shared.text_localization import localize_generated_text


logger = logging.getLogger(__name__)
MODULE_ROOT = Path(__file__).resolve().parents[1]
_CHINESE_CHANGE_TRANSLATION_GUIDANCE = (
    "For Simplified Chinese change captions, translate woods, woodland, and "
    "forest as 林地 or 树林, never as 木头. Preserve change direction exactly: "
    "in 'X replaces Y', X is the new state and Y is the previous state. "
    "Render 'houses built' as 新建房屋 and 'on both sides' explicitly. Use "
    "concise, natural Chinese word order; render 'a road with houses built "
    "on both sides' as '一条两侧新建房屋的道路'."
)


class ChangeCaptioningModule(BaseModule):
    """Generate a natural-language description of dual-temporal changes."""

    module_name = "change_captioning"
    description = "Generates Chinese or English captions describing remote-sensing changes."
    version = "0.1.0"
    input_schema = {
        "type": "object",
        "required": ["image_t1", "image_t2"],
        "properties": {
            "image_t1": {"type": "string", "description": "时相1图像路径"},
            "image_t2": {"type": "string", "description": "时相2图像路径"},
            "language": {
                "type": "string",
                "enum": ["zh", "en"],
                "default": "zh",
            },
            "detailed": {
                "type": "boolean",
                "default": True,
                "description": "是否生成详细描述",
            },
        },
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "required": [
            "status",
            "module",
            "module_version",
            "inference_time_ms",
            "caption",
        ],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "caption": {
                "type": "string",
                "description": "变化描述文本",
                "minLength": 1,
            },
            "language": {"type": "string", "enum": ["zh", "en"]},
            "word_count": {"type": "integer"},
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
    }
    supported_datasets = ["LEVIR-MCI"]
    weight_files = {"adapter": "weights/lora_adapter"}

    def _load_model(self):
        """Return a dummy mock handle or a shared MLLM + LoRA handle."""
        if self.config.get("mock_mode", False):
            logger.info("[change_captioning] Using deterministic dummy MLLM handle")
            return DummyMLLMHandle()

        adapter_name = str(
            self.config.get("adapter_name", self.module_name)
        )
        adapter_path = self._adapter_path()
        return get_shared_mllm_handle(
            self.config,
            adapter_name=adapter_name,
            adapter_path=str(adapter_path),
        )

    def preprocess(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate inputs and build processor-ready dual-image payload."""
        reject_unknown_inputs(inputs, self.input_schema)
        language = resolve_language(
            inputs,
            str(self.config.get("language", "zh")),
        )
        detailed = resolve_detailed(
            inputs,
            bool(self.config.get("detailed", True)),
        )
        images = load_rgb_images(inputs)
        generation_language = (
            language if self.config.get("mock_mode", False) else "en"
        )
        prompt = build_prompt(generation_language, detailed)
        processor = getattr(self.model, "processor", None)
        if callable(processor):
            chat_text = render_chat_text(
                processor,
                prompt=prompt,
                images=images,
                add_generation_prompt=True,
            )
            model_inputs = processor(
                text=[chat_text],
                images=images,
                return_tensors="pt",
            )
        else:
            model_inputs = {
                "prompt": prompt,
                "image_count": len(images),
            }
        return {
            "model_inputs": dict(model_inputs),
            "input_token_count": input_token_count(dict(model_inputs)),
            "prompt": prompt,
            "language": language,
            "generation_language": generation_language,
            "detailed": detailed,
        }

    def infer(self, processed_inputs: Dict[str, Any]) -> Any:
        """Generate caption tokens or text with the active adapter."""
        model_inputs = dict(processed_inputs["model_inputs"])
        model_inputs.setdefault(
            "max_new_tokens",
            int(self.config.get("max_caption_length", 150)),
        )
        if getattr(self.model, "is_dummy", False):
            model_inputs.update({
                "language": processed_inputs["generation_language"],
                "detailed": processed_inputs["detailed"],
            })
            outputs = self.model.generate(**model_inputs)
        else:
            outputs = generate_with_model(
                self.model,
                model_inputs,
                fallback_device=self.device,
            )
        return {
            "outputs": outputs,
            "input_token_count": processed_inputs.get("input_token_count", 0),
        }

    def postprocess(
        self,
        raw_outputs: Any,
        inputs: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Decode generation outputs into the canonical caption schema."""
        language = inputs.get("language", self.config.get("language", "zh"))
        input_count = 0
        if isinstance(raw_outputs, dict) and "outputs" in raw_outputs:
            input_count = int(raw_outputs.get("input_token_count", 0) or 0)
            raw_outputs = raw_outputs["outputs"]
        caption = extract_caption(
            raw_outputs,
            getattr(self.model, "processor", None),
            input_token_count=input_count,
        )
        caption = localize_generated_text(
            caption,
            str(language),
            self.model,
            translation_guidance=(
                _CHINESE_CHANGE_TRANSLATION_GUIDANCE
                if str(language) == "zh"
                else None
            ),
        )
        return {
            "caption": caption,
            "language": language,
            "word_count": count_words(caption, str(language)),
        }

    def _adapter_path(self) -> Path:
        """Resolve the configured adapter path."""
        value = self.config.get("adapter_path", self.weight_files["adapter"])
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = MODULE_ROOT / path
        return path.resolve()
