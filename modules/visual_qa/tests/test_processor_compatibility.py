from pathlib import Path

import pytest

from modules.visual_qa.scripts.train import VQATrainingCollator
from modules.visual_qa.src.utils import build_prompt, render_chat_text


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_PATH = PROJECT_ROOT / "models" / "Qwen2-VL-2B-Instruct"
SCENE = Path(__file__).parent / "fixtures" / "scene.png"


def test_local_qwen2_vl_processor_inserts_image_tokens():
    if not MODEL_PATH.is_dir():
        pytest.skip("local Qwen2-VL processor is not available")
    transformers = pytest.importorskip("transformers")
    pillow = pytest.importorskip("PIL.Image")

    processor = transformers.AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )
    with pillow.open(SCENE) as image:
        rgb_image = image.convert("RGB").copy()

    prompt = build_prompt(
        question="What scene is this?",
        question_type="scene",
        language="en",
    )
    rendered = render_chat_text(
        processor,
        prompt=prompt,
        image=rgb_image,
        add_generation_prompt=True,
    )
    encoded = processor(
        text=[rendered],
        images=[rgb_image],
        return_tensors="pt",
    )
    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    token_count = encoded["input_ids"][0].tolist().count(image_pad_id)

    assert token_count > 0
    assert "pixel_values" in encoded


def test_training_collator_uses_qwen_chat_template_for_image_tokens():
    if not MODEL_PATH.is_dir():
        pytest.skip("local Qwen2-VL processor is not available")
    transformers = pytest.importorskip("transformers")

    processor = transformers.AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )
    collator = VQATrainingCollator(processor)
    prompt = build_prompt(
        question="How many ships are visible?",
        question_type="quantity",
        language="en",
    )
    batch = collator([{
        "messages": [{"role": "user", "content": prompt}],
        "images": [str(SCENE)],
        "answer": "2",
    }])
    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    token_count = batch["input_ids"][0].tolist().count(image_pad_id)

    assert token_count > 0
    assert "labels" in batch
    assert "pixel_values" in batch


def test_training_collator_masks_the_full_prompt_with_left_padding():
    """Only assistant targets remain trainable for variable-length prompts."""
    if not MODEL_PATH.is_dir():
        pytest.skip("local Qwen2-VL processor is not available")
    transformers = pytest.importorskip("transformers")

    processor = transformers.AutoProcessor.from_pretrained(
        MODEL_PATH,
        local_files_only=True,
        trust_remote_code=True,
    )
    processor.tokenizer.padding_side = "left"
    collator = VQATrainingCollator(processor)
    features = []
    for question, question_type, answer in (
        ("Is there a station?", "presence", "Yes"),
        (
            "What is the shape of the chimney opening near the large building?",
            "shape",
            "Circular",
        ),
    ):
        features.append({
            "messages": [{
                "role": "user",
                "content": build_prompt(
                    question=question,
                    question_type=question_type,
                    language="en",
                ),
            }],
            "images": [str(SCENE)],
            "answer": answer,
        })

    batch = collator(features)

    for row, expected_answer in enumerate(("Yes", "Circular")):
        active_ids = batch["labels"][row][batch["labels"][row] != -100]
        decoded = processor.tokenizer.decode(
            active_ids.tolist(),
            skip_special_tokens=False,
        )
        assert expected_answer in decoded
        assert "Question type" not in decoded
        assert "<|im_start|>assistant" not in decoded
