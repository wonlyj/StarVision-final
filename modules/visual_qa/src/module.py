"""Visual question answering task module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import logging

from modules.base_module import BaseModule
from modules.visual_qa.src.model import DummyVisualQAHandle
from modules.visual_qa.src.utils import (
    build_prompt,
    classify_question_type,
    extract_answer,
    input_token_count,
    load_rgb_image,
    reject_unknown_inputs,
    render_chat_text,
    resolve_language,
    resolve_question_type,
    should_refuse,
)
from shared.mllm_runtime import get_shared_mllm_handle
from shared.generation import generate_with_model
from shared.text_localization import localize_generated_text


logger = logging.getLogger(__name__)
MODULE_ROOT = Path(__file__).resolve().parents[1]


class VisualQAModule(BaseModule):
    """Answer natural-language questions about one remote-sensing image."""

    module_name = "visual_qa"
    description = (
        "Answers remote-sensing visual questions with short answers and "
        "explicit refusal support."
    )
    version = "0.1.0"
    input_schema = {
        "type": "object",
        "required": ["image", "question"],
        "properties": {
            "image": {"type": "string", "description": "遥感图像路径"},
            "question": {"type": "string", "description": "自然语言问题"},
            "question_type": {
                "type": "string",
                "enum": [
                    "object_category",
                    "presence",
                    "quantity",
                    "color",
                    "shape",
                    "size",
                    "position",
                    "direction",
                    "scene",
                    "reasoning",
                ],
                "description": "问题类型（可选，帮助模型选择推理策略）",
            },
            "language": {
                "type": "string",
                "enum": ["zh", "en"],
                "default": "zh",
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
            "answer",
        ],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "answer": {
                "type": "string",
                "description": "答案文本（单词或短语）",
            },
            "question_type": {
                "type": "string",
                "enum": [
                    "object_category",
                    "presence",
                    "quantity",
                    "color",
                    "shape",
                    "size",
                    "position",
                    "direction",
                    "scene",
                    "reasoning",
                ],
            },
            "confidence": {
                "type": "number",
                "minimum": 0.0,
                "maximum": 1.0,
            },
            "refusal": {
                "type": "boolean",
                "description": "模型是否无法回答（对应E选项机制）",
            },
            "error": {"type": "string"},
            "error_type": {"type": "string"},
        },
    }
    supported_datasets = ["VRSBench", "MME-RealWorld"]
    weight_files = {"adapter": "weights/lora_adapter"}

    def _load_model(self):
        """Return a deterministic mock handle or the shared MLLM adapter."""
        if self.config.get("mock_mode", False):
            logger.info("[visual_qa] Using deterministic dummy MLLM handle")
            return DummyVisualQAHandle()

        adapter_name = str(self.config.get("adapter_name", self.module_name))
        adapter_path = self._adapter_path()
        if not adapter_path.exists():
            raise FileNotFoundError(
                "LoRA adapter not found for visual_qa: "
                f"{adapter_path}. Set mock_mode=true for smoke tests or "
                "train/download the adapter before production inference."
            )
        return get_shared_mllm_handle(
            self.config,
            adapter_name=adapter_name,
            adapter_path=str(adapter_path),
        )

    def preprocess(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate VQA inputs and build processor-ready model payload."""
        reject_unknown_inputs(inputs, self.input_schema)
        question = str(inputs.get("question", "")).strip()
        if not question:
            raise ValueError("question must be a non-empty string")
        language = resolve_language(inputs, str(self.config.get("language", "zh")))
        question_type = resolve_question_type(inputs, question)
        image = load_rgb_image(inputs["image"], "image")
        prompt = build_prompt(
            question=question,
            question_type=question_type,
            language=language,
            refusal_enabled=bool(self.config.get("refusal_enabled", True)),
            include_question_type=bool(inputs.get("question_type")),
        )
        processor = getattr(self.model, "processor", None)
        if callable(processor):
            chat_text = render_chat_text(
                processor,
                prompt=prompt,
                image=image,
                add_generation_prompt=True,
            )
            model_inputs = processor(
                text=[chat_text],
                images=[image],
                return_tensors="pt",
            )
            model_inputs = dict(model_inputs)
            prompt_text = chat_text
        else:
            model_inputs = {
                "prompt": prompt,
                "image_count": 1,
            }
            prompt_text = prompt
        return {
            "model_inputs": model_inputs,
            "input_token_count": input_token_count(model_inputs),
            "question": question,
            "question_type": question_type,
            "language": language,
            "prompt": prompt_text,
        }

    def infer(self, processed_inputs: Dict[str, Any]) -> Any:
        """Generate a short answer with the active VQA adapter."""
        model_inputs = dict(processed_inputs["model_inputs"])
        max_new_tokens = int(self.config.get("max_answer_length", 50))
        model_inputs.setdefault("max_new_tokens", max_new_tokens)
        if getattr(self.model, "is_dummy", False):
            model_inputs.update({
                "question": processed_inputs["question"],
                "question_type": processed_inputs["question_type"],
                "language": processed_inputs["language"],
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
        """Decode generation outputs into the canonical VQA schema."""
        question = str(inputs.get("question", ""))
        question_type = str(
            inputs.get("question_type")
            or classify_question_type(question)
        )
        input_count = 0
        if isinstance(raw_outputs, dict) and "outputs" in raw_outputs:
            input_count = int(raw_outputs.get("input_token_count", 0) or 0)
            raw_outputs = raw_outputs["outputs"]

        answer = extract_answer(
            raw_outputs,
            getattr(self.model, "processor", None),
            input_token_count=input_count,
        )
        language = str(
            inputs.get("language") or self.config.get("language", "zh")
        )
        answer = localize_generated_text(
            answer,
            language,
            self.model,
        )
        refusal = should_refuse(answer)
        confidence = 0.35 if refusal else 0.80
        return {
            "answer": answer,
            "question_type": question_type,
            "confidence": confidence,
            "refusal": refusal,
        }

    def _adapter_path(self) -> Path:
        """Resolve the configured LoRA adapter path."""
        value = self.config.get("adapter_path", self.weight_files["adapter"])
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = MODULE_ROOT / path
        return path.resolve()
