from pathlib import Path
from typing import Any

from modules.change_captioning.src import module as module_file
from modules.change_captioning.src.module import ChangeCaptioningModule
from modules.change_captioning.src.utils import (
    build_prompt,
    count_words,
    extract_caption,
    render_chat_text,
)


class FakeSharedHandle:
    def __init__(self):
        self.processor = object()
        self.translation_requests = []

    def generate(self, **processed_inputs):
        assert "prompt" not in processed_inputs
        return ["A new building appears beside the road."]

    def translate_text(self, text, *, target_language, max_new_tokens=256):
        self.translation_requests.append((text, target_language))
        return "道路旁出现了一栋新建筑。"


class PromptSensitiveHandle:
    """Expose whether production inference used the trained English prompt."""

    is_dummy = True

    def __init__(self) -> None:
        self.processor = object()
        self.runtime = FakeTranslationRuntime()

    def generate(self, **processed_inputs: object) -> list[str]:
        """Return output selected by the prompt language."""
        prompt = processed_inputs["prompt"]
        if "描述" in prompt:
            return ["有一条有房子的路，两侧都是木头。"]
        return ["a road with houses built on both sides replaces the woods."]


class FakeTranslationProcessor:
    """Capture the shared-base translation prompt and decode its output."""

    def __init__(self) -> None:
        self.messages: list[dict[str, str]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        tokenize: bool = False,
        add_generation_prompt: bool = True,
    ) -> str:
        """Record messages and return a deterministic rendered prompt."""
        self.messages = messages
        return "<rendered-translation-chat>"

    def __call__(
        self,
        *,
        text: list[str],
        return_tensors: str,
        padding: bool,
    ) -> dict[str, object]:
        """Return minimal processor inputs for the translation helper."""
        assert text == ["<rendered-translation-chat>"]
        assert return_tensors == "pt"
        assert padding is True
        return {"input_ids": [[10, 11]]}

    def decode(
        self,
        token_ids: Any,
        skip_special_tokens: bool = True,
    ) -> str:
        """Decode a deterministic translated sentence."""
        assert list(token_ids) == [12]
        assert skip_special_tokens is True
        return "林地被一条两侧新建房屋的道路取代。"


class FakeTranslationBaseHandle:
    """Minimal base handle used by localization regression tests."""

    def __init__(self) -> None:
        self.processor = FakeTranslationProcessor()

    def generate(self, **model_inputs: object) -> list[list[int]]:
        """Return prompt tokens followed by one generated token."""
        assert model_inputs["input_ids"] == [[10, 11]]
        return [[10, 11, 12]]


class FakeTranslationRuntime:
    """Expose a stable base handle through the runtime contract."""

    def __init__(self) -> None:
        self.base_handle = FakeTranslationBaseHandle()

    def handle(self) -> FakeTranslationBaseHandle:
        """Return the deterministic base handle."""
        return self.base_handle


class FakeTokenProcessor:
    def __call__(self, *, text, images, return_tensors="pt"):
        return {
            "prompt": text[0],
            "input_ids": [[10, 11, 12]],
            "image_count": len(images),
            "return_tensors": return_tensors,
        }

    def decode(self, token_ids, skip_special_tokens=True):
        assert list(token_ids) == [21, 22]
        return "new caption tokens"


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


class FakeStrictRealProcessor(FakeTokenProcessor):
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
        self.processor = FakeStrictRealProcessor()
        self.expected_device = expected_device
        self.seen_kwargs = None

    def generate(self, **processed_inputs):
        self.seen_kwargs = processed_inputs
        assert "prompt" not in processed_inputs
        assert processed_inputs["input_ids"].device == self.expected_device
        assert processed_inputs["attention_mask"].device == self.expected_device
        return [[10, 11, 12, 21, 22]]


class FakeChatTemplateProcessor(FakeTokenProcessor):
    def __init__(self):
        self.messages = None

    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ):
        self.messages = messages
        return "<rendered-change-chat>"

    def __call__(self, *, text, images, return_tensors="pt"):
        assert text == ["<rendered-change-chat>"]
        return super().__call__(text=text, images=images, return_tensors=return_tensors)


class FakeChatTemplateHandle(FakeTokenHandle):
    def __init__(self):
        self.processor = FakeChatTemplateProcessor()


FIXTURES = Path(__file__).parent / "fixtures"


def changed_pair() -> tuple[str, str]:
    return str(FIXTURES / "before.ppm"), str(FIXTURES / "after.ppm")


def build_mock_module() -> ChangeCaptioningModule:
    return ChangeCaptioningModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "language": "zh",
        "detailed": True,
    })


def test_mock_captioning_outputs_deterministic_caption():
    image_t1, image_t2 = changed_pair()
    module = build_mock_module()

    first = module({"image_t1": image_t1, "image_t2": image_t2})
    second = module({"image_t1": image_t1, "image_t2": image_t2})

    assert first["status"] == "success"
    assert first["module"] == "change_captioning"
    assert first["language"] == "zh"
    assert first["caption"] == second["caption"]
    assert first["word_count"] == second["word_count"]
    assert first["word_count"] > 0


def test_english_mock_caption_respects_language():
    image_t1, image_t2 = changed_pair()
    module = ChangeCaptioningModule({
        "mock_mode": True,
        "device": "cpu",
        "precision": "fp32",
        "language": "en",
    })

    result = module({"image_t1": image_t1, "image_t2": image_t2})

    assert result["status"] == "success"
    assert result["language"] == "en"
    assert "changed" in result["caption"].lower()


def test_schema_extra_fields_are_rejected():
    image_t1, image_t2 = changed_pair()
    module = build_mock_module()

    result = module({
        "image_t1": image_t1,
        "image_t2": image_t2,
        "_change_detection_result": {},
    })

    assert result["status"] == "error"
    assert result["error_type"] == "ValueError"
    assert "Unexpected input field" in result["error"]


def test_production_mode_uses_shared_mllm_handle(monkeypatch):
    calls = []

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
    image_t1, image_t2 = changed_pair()
    adapter_path = FIXTURES / "lora_adapter"
    module = ChangeCaptioningModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_name": "change_captioning",
        "adapter_path": str(adapter_path),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({"image_t1": image_t1, "image_t2": image_t2})

    assert calls == [{
        "config": module.config,
        "adapter_name": "change_captioning",
        "adapter_path": str(adapter_path),
    }]
    assert result["status"] == "success"
    assert result["caption"] == "道路旁出现了一栋新建筑。"
    assert result["language"] == "zh"


def test_chinese_request_generates_canonical_english_then_localizes(
    monkeypatch,
):
    """Chinese output must preserve the English-trained change semantics."""
    handle = PromptSensitiveHandle()

    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        return handle

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    image_t1, image_t2 = changed_pair()
    module = ChangeCaptioningModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_path": str(FIXTURES / "lora_adapter"),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({
        "image_t1": image_t1,
        "image_t2": image_t2,
        "language": "zh",
    })

    assert result["status"] == "success"
    assert result["caption"] == "林地被一条两侧新建房屋的道路取代。"
    system_prompt = handle.runtime.base_handle.processor.messages[0]["content"]
    assert "woods, woodland, and forest" in system_prompt
    assert "一条两侧新建房屋的道路" in system_prompt


def test_dual_image_prompt_contains_two_image_tokens():
    assert build_prompt("en", True).count("<image>") == 2
    assert build_prompt("zh", False).count("<image>") == 2


def test_extract_caption_decodes_only_new_tokens():
    processor = FakeTokenProcessor()

    caption = extract_caption(
        [[10, 11, 12, 21, 22]],
        processor,
        input_token_count=3,
    )

    assert caption == "new caption tokens"


def test_chinese_word_count_counts_characters_not_whole_sentence():
    assert count_words("道路旁新增两栋建筑。", "zh") == 10


def test_production_generation_decodes_only_new_tokens(monkeypatch):
    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        return FakeTokenHandle()

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    image_t1, image_t2 = changed_pair()
    module = ChangeCaptioningModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_path": str(FIXTURES / "lora_adapter"),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({
        "image_t1": image_t1,
        "image_t2": image_t2,
        "language": "en",
    })

    assert result["status"] == "success"
    assert result["caption"] == "new caption tokens"


def test_real_generation_moves_tensors_to_model_device(monkeypatch):
    handle = FakeStrictRealHandle(expected_device="cuda:3")

    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        return handle

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    image_t1, image_t2 = changed_pair()
    module = ChangeCaptioningModule({
        "mock_mode": False,
        "device": "cuda:3",
        "precision": "fp32",
        "adapter_path": str(FIXTURES / "lora_adapter"),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cuda:3",
            "precision": "fp32",
        },
    })

    result = module({
        "image_t1": image_t1,
        "image_t2": image_t2,
        "language": "en",
    })

    assert result["status"] == "success"
    assert result["caption"] == "new caption tokens"


def test_preprocess_uses_chat_template_for_dual_image_prompt(monkeypatch):
    handle = FakeChatTemplateHandle()

    def fake_get_shared_mllm_handle(config, *, adapter_name, adapter_path):
        return handle

    monkeypatch.setattr(
        module_file,
        "get_shared_mllm_handle",
        fake_get_shared_mllm_handle,
    )
    image_t1, image_t2 = changed_pair()
    module = ChangeCaptioningModule({
        "mock_mode": False,
        "device": "cpu",
        "precision": "fp32",
        "adapter_path": str(FIXTURES / "lora_adapter"),
        "shared_mllm": {
            "model_path": "fake-base",
            "device": "cpu",
            "precision": "fp32",
        },
    })

    result = module({"image_t1": image_t1, "image_t2": image_t2, "language": "en"})

    assert result["status"] == "success"
    content = handle.processor.messages[0]["content"]
    assert [item["type"] for item in content] == ["image", "image", "text"]
    assert "<image>" not in content[-1]["text"]


def test_render_chat_text_falls_back_to_prompt_without_template():
    prompt = build_prompt("en", True)

    rendered = render_chat_text(object(), prompt=prompt, images=[object(), object()])

    assert rendered == prompt
