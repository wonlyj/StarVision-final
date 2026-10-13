from pathlib import Path

import pytest

from modules.image_captioning.src import module as module_file
from modules.image_captioning.src.module import ImageCaptioningModule
from modules.image_captioning.src.utils import (
    build_prompt,
    count_words,
    extract_caption,
    render_chat_text,
)


FIXTURES = Path(__file__).parent / "fixtures"
SCENE = str(FIXTURES / "scene.ppm")


class FakeSharedHandle:
    def __init__(self):
        self.processor = object()
        self.translation_requests = []

    def generate(self, **processed_inputs):
        assert "prompt" not in processed_inputs
        return ["An airport apron contains two aircraft and service roads."]

    def translate_text(self, text, *, target_language, max_new_tokens=256):
        self.translation_requests.append((text, target_language))
        return "机场停机坪上有两架飞机和若干条服务道路。"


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
            "input_ids": [[10, 11, 12]],
            "image_count": len(images),
            "return_tensors": return_tensors,
        }

    def decode(self, token_ids, skip_special_tokens=True):
        assert list(token_ids) == [21, 22]
        return "caption: airport with roads"


class FakeTensor:
    def __init__(self, values, device="cpu"):
        self.values = values
        self.device = device

    def to(self, device):
        return FakeTensor(self.values, device=device)

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeTokenHandle:
    def __init__(self):
        self.processor = FakeTokenProcessor()

    def generate(self, **processed_inputs):
        assert "prompt" not in processed_inputs
        assert "image_count" not in processed_inputs
        assert "return_tensors" not in processed_inputs
        return [[10, 11, 12, 21, 22]]


class FakeRealProcessor(FakeTokenProcessor):
    def __call__(self, *, text, images, return_tensors="pt"):
        return {
            "prompt": text[0],
            "input_ids": FakeTensor([[10, 11, 12]], device="cpu"),
            "attention_mask": FakeTensor([[1, 1, 1]], device="cpu"),
            "image_count": len(images),
            "return_tensors": return_tensors,
        }


class FakeStrictRealHandle:
    def __init__(self, expected_device):
        self.processor = FakeRealProcessor()
        self.expected_device = expected_device
        self.seen_kwargs = None

    def generate(self, **processed_inputs):
        self.seen_kwargs = processed_inputs
        assert "prompt" not in processed_inputs
        assert processed_inputs["input_ids"].device == self.expected_device
        assert processed_inputs["attention_mask"].device == self.expected_device
        return [[10, 11, 12, 21, 22]]


def build_mock_module() -> ImageCaptioningModule:
    return ImageCaptioningModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "language": "zh",
        "style": "detailed",
    })


def test_mock_captioning_outputs_deterministic_caption():
    module = build_mock_module()

    first = module({"image": SCENE})
    second = module({"image": SCENE})

    assert first["status"] == "success"
    assert first["module"] == "image_captioning"
    assert first["language"] == "zh"
    assert first["style"] == "detailed"
    assert first["caption"] == second["caption"]
    assert first["word_count"] == second["word_count"]
    assert first["word_count"] > 0


def test_english_bullet_mock_caption_respects_options():
    module = ImageCaptioningModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
    })

    result = module({
        "image": SCENE,
        "language": "en",
        "style": "bullet_points",
    })

    assert result["status"] == "success"
    assert result["language"] == "en"
    assert result["style"] == "bullet_points"
    assert "airport" in result["caption"].lower()
    assert result["caption"].startswith("- ")


def test_schema_extra_fields_are_rejected():
    module = build_mock_module()

    result = module({
        "image": SCENE,
        "_visual_qa_result": {},
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "Unexpected input field" in result["error"]


def test_production_mode_requires_adapter_path():
    missing = FIXTURES / "missing_adapter"

    with pytest.raises(FileNotFoundError, match="LoRA adapter not found"):
        ImageCaptioningModule({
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
        return FakeSharedHandle()

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    module = ImageCaptioningModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_name": "image_captioning",
        "adapter_path": str(adapter_path),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({
        "image": SCENE,
        "language": "zh",
        "style": "concise",
    })

    assert calls == [{
        "config": module.config,
        "adapter_name": "image_captioning",
        "adapter_path": str(adapter_path.resolve()),
    }]
    assert result["status"] == "success"
    assert result["caption"] == "机场停机坪上有两架飞机和若干条服务道路。"
    assert result["language"] == "zh"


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
    module = ImageCaptioningModule({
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

    result = module({"image": SCENE, "language": "en"})

    assert result["status"] == "success"
    assert result["caption"] == "airport with roads"


def test_real_generation_strips_prompt_and_moves_tensors(monkeypatch, tmp_path):
    adapter_path = tmp_path / "lora_adapter"
    adapter_path.mkdir()
    handle = FakeStrictRealHandle(expected_device="cuda:7")

    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        return handle

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    module = ImageCaptioningModule({
        "mock_mode": False,
        "device": "cuda:7",
        "precision": "fp32",
        "adapter_path": str(adapter_path),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cuda:7",
            "precision": "fp32",
        },
    })

    result = module({"image": SCENE, "language": "en"})

    assert result["status"] == "success"
    assert result["caption"] == "airport with roads"
    assert handle.seen_kwargs["max_new_tokens"] == 300


def test_prompt_contains_one_image_token_after_chat_rendering():
    prompt = build_prompt(language="en", style="detailed")
    rendered = render_chat_text(
        FakeTokenProcessor(),
        prompt=prompt,
        image=object(),
        add_generation_prompt=True,
    )

    assert "<image>" not in prompt
    assert rendered.count("<|image_pad|>") == 1


def test_extract_caption_strips_prompt_tokens_and_prefix():
    processor = FakeTokenProcessor()

    caption = extract_caption(
        [[10, 11, 12, 21, 22]],
        processor,
        input_token_count=3,
    )

    assert caption == "airport with roads"


def test_word_count_helpers():
    assert count_words("airport with service roads", "en") == 4
    assert count_words("\u9053\u8def\u673a\u573a", "zh") == 4
