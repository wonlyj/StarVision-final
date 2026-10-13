"""Image captioning task module."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import logging

from modules.base_module import BaseModule
from modules.image_captioning.src.model import DummyImageCaptioningHandle
from modules.image_captioning.src.utils import (
    build_prompt,
    count_words,
    extract_caption,
    input_token_count,
    load_canonical_schemas,
    load_rgb_image,
    reject_unknown_inputs,
    render_chat_text,
    resolve_language,
    resolve_style,
)
from shared.mllm_runtime import get_shared_mllm_handle
from shared.generation import generate_with_model
from shared.text_localization import localize_generated_text


logger = logging.getLogger(__name__)
MODULE_ROOT = Path(__file__).resolve().parents[1]
INPUT_SCHEMA, OUTPUT_SCHEMA = load_canonical_schemas()


class ImageCaptioningModule(BaseModule):
    """Generate natural-language captions for one remote-sensing image."""

    module_name = "image_captioning"
    description = (
        "Generates Chinese or English captions for a single remote-sensing "
        "image."
    )
    version = "0.1.0"
    input_schema = INPUT_SCHEMA
    output_schema = OUTPUT_SCHEMA
    supported_datasets = ["VRSBench"]
    weight_files = {"adapter": "weights/lora_adapter"}

    def _load_model(self):
        """Return a deterministic mock handle or the shared MLLM adapter."""
        if self.config.get("mock_mode", False):
            logger.info("[image_captioning] Using deterministic dummy MLLM handle")
            return DummyImageCaptioningHandle()

        adapter_name = str(self.config.get("adapter_name", self.module_name))
        adapter_path = self._adapter_path()
        if not adapter_path.exists():
            raise FileNotFoundError(
                "LoRA adapter not found for image_captioning: "
                f"{adapter_path}. Set mock_mode=true for smoke tests or "
                "train/download the adapter before production inference."
            )
        return get_shared_mllm_handle(
            self.config,
            adapter_name=adapter_name,
            adapter_path=str(adapter_path),
        )

    def preprocess(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Validate inputs and build processor-ready single-image payload."""
        reject_unknown_inputs(inputs, self.input_schema)
        language = resolve_language(
            inputs,
            str(self.config.get("language", "zh")),
        )
        style = resolve_style(
            inputs,
            str(self.config.get("style", "detailed")),
        )
        image = load_rgb_image(inputs["image"], "image")
        prompt = build_prompt(language=language, style=style)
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
            model_inputs.setdefault("prompt", chat_text)
        else:
            model_inputs = {
                "prompt": prompt,
                "image_count": 1,
            }
        return {
            "model_inputs": model_inputs,
            "input_token_count": input_token_count(model_inputs),
            "language": language,
            "style": style,
        }

    def infer(self, processed_inputs: Dict[str, Any]) -> Any:
        """Generate a caption with the active image-captioning adapter."""
        model_inputs = dict(processed_inputs["model_inputs"])
        max_new_tokens = int(self.config.get("max_caption_length", 300))
        model_inputs.setdefault("max_new_tokens", max_new_tokens)
        if getattr(self.model, "is_dummy", False):
            model_inputs.update({
                "language": processed_inputs["language"],
                "style": processed_inputs["style"],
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
        language = str(inputs.get("language") or self.config.get("language", "zh"))
        style = str(inputs.get("style") or self.config.get("style", "detailed"))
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
            language,
            self.model,
        )
        return {
            "caption": caption,
            "language": language,
            "word_count": count_words(caption, language),
            "style": style,
        }

    def _adapter_path(self) -> Path:
        """Resolve the configured LoRA adapter path."""
        value = self.config.get("adapter_path", self.weight_files["adapter"])
        path = Path(str(value)).expanduser()
        if not path.is_absolute():
            path = MODULE_ROOT / path
        return path.resolve()
