from pathlib import Path

import pytest

from modules.visual_qa.src import module as module_file
from modules.visual_qa.src.module import VisualQAModule
from modules.visual_qa.src.utils import (
    build_prompt,
    classify_question_type,
    extract_answer,
    normalize_answer,
    render_chat_text,
    should_refuse,
)


FIXTURES = Path(__file__).parent / "fixtures"
SCENE = str(FIXTURES / "scene.png")


class FakeTensor:
    def __init__(self, values, moved_to=None):
        self.values = values
        self.moved_to = moved_to

    def to(self, device):
        return FakeTensor(self.values, moved_to=str(device))

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeParameter:
    device = "cuda:9"


class FakeSession:
    def __init__(self, model):
        self.model = model

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        return False


class FakeTokenProcessor:
    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ):
        parts = []
        for message in messages:
            content = message["content"]
            if isinstance(content, list):
                for item in content:
                    if item["type"] == "image":
                        parts.append("<|vision_start|><|image_pad|><|vision_end|>")
                    elif item["type"] == "text":
                        parts.append(item["text"])
            else:
                parts.append(content)
        return "\n".join(parts)

    def __call__(self, *, text, images, return_tensors="pt"):
        return {
            "prompt": text[0],
            "input_ids": FakeTensor([[10, 11, 12]]),
            "pixel_values": FakeTensor([[1, 2, 3]]),
            "image_count": len(images),
            "return_tensors": return_tensors,
        }

    def decode(self, token_ids, skip_special_tokens=True):
        assert list(token_ids) == [21, 22]
        return "answer: airport"


class FakeSessionModel:
    def __init__(self, outputs):
        self.outputs = outputs
        self.generated_kwargs = None

    def parameters(self):
        return iter([FakeParameter()])

    def generate(self, **processed_inputs):
        assert "prompt" not in processed_inputs
        assert "return_tensors" not in processed_inputs
        assert "image_count" not in processed_inputs
        assert processed_inputs["input_ids"].moved_to == "cuda:9"
        assert processed_inputs["pixel_values"].moved_to == "cuda:9"
        self.generated_kwargs = processed_inputs
        return self.outputs


class FakeSharedHandle:
    def __init__(self, outputs):
        self.processor = FakeTokenProcessor()
        self.session_model = FakeSessionModel(outputs)
        self.translation_requests = []

    def session(self):
        return FakeSession(self.session_model)

    def translate_text(self, text, *, target_language, max_new_tokens=256):
        self.translation_requests.append((text, target_language))
        return "两艘船"


class FakeTokenHandle(FakeSharedHandle):
    def __init__(self):
        super().__init__([[10, 11, 12, 21, 22]])


def build_mock_module() -> VisualQAModule:
    return VisualQAModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "language": "zh",
    })


def test_mock_vqa_outputs_deterministic_answer():
    module = build_mock_module()

    first = module({"image": SCENE, "question": "图中有什么？"})
    second = module({"image": SCENE, "question": "图中有什么？"})

    assert first["status"] == "success"
    assert first["module"] == "visual_qa"
    assert first["answer"] == second["answer"]
    assert first["question_type"] == "object_category"
    assert first["confidence"] == second["confidence"]
    assert first["refusal"] is False


def test_quantity_question_type_can_be_inferred():
    module = build_mock_module()

    result = module({"image": SCENE, "question": "图中有几艘船？"})

    assert result["status"] == "success"
    assert result["question_type"] == "quantity"
    assert result["answer"] == "2"


def test_refusal_question_sets_refusal_flag():
    module = build_mock_module()

    result = module({"image": SCENE, "question": "图中有飞机吗？"})

    assert result["status"] == "success"
    assert result["refusal"] is True
    assert should_refuse(result["answer"])


def test_schema_extra_fields_are_rejected():
    module = build_mock_module()

    result = module({
        "image": SCENE,
        "question": "图中有什么？",
        "_object_counting_result": {},
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "Unexpected input field" in result["error"]


def test_production_mode_requires_adapter_path():
    missing = FIXTURES / "missing_adapter"

    with pytest.raises(FileNotFoundError, match="LoRA adapter not found"):
        VisualQAModule({
            "mock_mode": False,
            "device": "cpu",
            "precision": "fp32",
            "adapter_path": str(missing),
            "shared_mllm": {
                "model_path": "fake-base",
                "device": "cpu",
                "precision": "fp32",
            },
        })


def test_production_mode_uses_shared_mllm_handle(monkeypatch, tmp_path):
    calls = []
    adapter_path = tmp_path / "lora_adapter"
    adapter_path.mkdir()

    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        calls.append({
            "config": config,
            "adapter_name": adapter_name,
            "adapter_path": adapter_path,
        })
        return FakeSharedHandle(["two ships"])

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    module = VisualQAModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_name": "visual_qa",
        "adapter_path": str(adapter_path),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({
        "image": SCENE,
        "question": "How many ships are visible?",
        "language": "en",
    })

    assert calls == [{
        "config": module.config,
        "adapter_name": "visual_qa",
        "adapter_path": str(adapter_path.resolve()),
    }]
    assert result["status"] == "success"
    assert result["answer"] == "two ships"


def test_production_chinese_answer_is_localized(monkeypatch, tmp_path):
    adapter_path = tmp_path / "lora_adapter"
    adapter_path.mkdir()
    handle = FakeSharedHandle(["two ships"])

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        lambda config, *, adapter_name, adapter_path: handle,
    )
    module = VisualQAModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_path": str(adapter_path),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({
        "image": SCENE,
        "question": "图中有多少艘船？",
        "language": "zh",
    })

    assert result["status"] == "success"
    assert result["answer"] == "两艘船"
    assert handle.translation_requests == [("two ships", "zh")]


def test_production_generation_decodes_only_new_tokens(monkeypatch, tmp_path):
    adapter_path = tmp_path / "lora_adapter"
    adapter_path.mkdir()

    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        return FakeTokenHandle()

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    module = VisualQAModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_path": str(adapter_path),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({"image": SCENE, "question": "What scene is this?", "language": "en"})

    assert result["status"] == "success"
    assert result["answer"] == "airport"


def test_prompt_contains_one_image_token():
    prompt = build_prompt(
        question="What scene is this?",
        question_type="scene",
        language="en",
    )
    rendered = render_chat_text(
        FakeTokenProcessor(),
        prompt=prompt,
        image=object(),
        add_generation_prompt=True,
    )

    assert "<image>" not in prompt
    assert rendered.count("<|image_pad|>") == 1


def test_extract_answer_strips_prompt_tokens_and_prefix():
    processor = FakeTokenProcessor()

    answer = extract_answer(
        [[10, 11, 12, 21, 22]],
        processor,
        input_token_count=3,
    )

    assert answer == "airport"


def test_question_type_and_answer_normalization_helpers():
    assert classify_question_type("How many ships are visible?") == "quantity"
    assert normalize_answer(" Answer: YES ") == "yes"


def test_inferred_question_type_is_not_injected_as_a_prompt_hint():
    module = build_mock_module()

    inferred = module.preprocess({
        "image": SCENE,
        "question": "What is visible in this image?",
        "language": "en",
    })
    explicit = module.preprocess({
        "image": SCENE,
        "question": "What is visible in this image?",
        "question_type": "object_category",
        "language": "en",
    })

    assert "Question type:" not in inferred["prompt"]
    assert "Question type: object_category." in explicit["prompt"]


def test_direction_hint_takes_precedence_over_size_adjectives():
    assert (
        classify_question_type("Which direction is the small ship heading?")
        == "direction"
    )
