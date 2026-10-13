from contextlib import contextmanager

import pytest

from shared.mllm_runtime import (
    MLLMRuntimeBusyError,
    MLLMRuntimeSpec,
    SharedMLLMRuntime,
    TransformersMLLMBackend,
    clear_shared_mllm_runtimes,
    get_shared_mllm_runtime,
)
from shared.text_localization import localize_generated_text
from shared.generation import generate_with_model, prepare_generation_inputs


class FakeModel:
    def __init__(self):
        self.active_adapter = None
        self.generate_calls = []

    def generate(self, *args, **kwargs):
        self.generate_calls.append(
            (self.active_adapter, args, kwargs)
        )
        return self.active_adapter or "base"


class FakeTensor:
    def __init__(self, device="cpu"):
        self.device = device

    def to(self, device):
        return FakeTensor(device=str(device))


class FakeParameter:
    device = "cuda:4"


class FakeDeviceModel:
    def __init__(self):
        self.kwargs = None

    def parameters(self):
        return iter([FakeParameter()])

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return "ok"


class FakeBackend:
    def __init__(self, fail_precisions=None):
        self.fail_precisions = set(fail_precisions or [])
        self.events = []

    def load_base(self, spec, precision):
        self.events.append(("load_base", precision))
        if precision in self.fail_precisions:
            raise RuntimeError(f"{precision} unavailable")
        return FakeModel(), object()

    def load_adapter(self, model, adapter_name, adapter_path):
        self.events.append(("load_adapter", adapter_name, adapter_path))
        return model

    @contextmanager
    def activation(self, model, adapter_name):
        previous = model.active_adapter
        model.active_adapter = adapter_name
        self.events.append(("activate", adapter_name))
        try:
            yield
        finally:
            model.active_adapter = previous

    def unload_adapter(self, model, adapter_name):
        self.events.append(("unload_adapter", adapter_name))

    def unload_base(self, model, processor):
        self.events.append(("unload_base",))


class TranslationModel(FakeModel):
    def generate(self, *args, **kwargs):
        self.generate_calls.append((self.active_adapter, args, kwargs))
        return [[10, 11, 21, 22]]


class TranslationProcessor:
    def apply_chat_template(
        self,
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ):
        assert "Do not add or remove facts" in messages[0]["content"]
        assert "Translate into Simplified Chinese" in messages[1]["content"]
        return "<translation-prompt>"

    def __call__(self, *, text, return_tensors, padding):
        assert text == ["<translation-prompt>"]
        assert return_tensors == "pt"
        assert padding is True
        return {"input_ids": [[10, 11]]}

    def decode(self, token_ids, skip_special_tokens=True):
        assert list(token_ids) == [21, 22]
        return "道路旁出现了一栋新建筑。"


class TranslationBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.model = TranslationModel()

    def load_base(self, spec, precision):
        self.events.append(("load_base", precision))
        return self.model, TranslationProcessor()


@pytest.fixture(autouse=True)
def clear_runtime_cache():
    clear_shared_mllm_runtimes()
    yield
    clear_shared_mllm_runtimes()


def runtime_config():
    return {
        "shared_mllm": {
            "model_path": "fake-model",
            "device": "cuda:0",
            "precision": "int4",
            "fallback_precisions": ["int8", "fp16"],
            "local_files_only": True,
            "max_loaded_adapters": 1,
        }
    }


def test_process_wide_runtime_is_reused_for_same_spec():
    first = get_shared_mllm_runtime(runtime_config())
    second = get_shared_mllm_runtime(runtime_config())

    assert first is second


def test_base_loads_once_and_uses_precision_fallback():
    backend = FakeBackend(fail_precisions={"int4"})
    runtime = SharedMLLMRuntime(
        MLLMRuntimeSpec.from_config(runtime_config()),
        backend=backend,
    )

    runtime.load()
    runtime.load()

    assert runtime.loaded_precision == "int8"
    assert runtime.snapshot()["load_count"] == 1
    assert backend.events[:2] == [
        ("load_base", "int4"),
        ("load_base", "int8"),
    ]


def test_adapter_handles_switch_with_single_adapter_cache(tmp_path):
    backend = FakeBackend()
    runtime = SharedMLLMRuntime(
        MLLMRuntimeSpec.from_config(runtime_config()),
        backend=backend,
    )
    first = runtime.handle("caption", str(tmp_path / "caption"))
    second = runtime.handle("vqa", str(tmp_path / "vqa"))

    assert runtime.snapshot()["loaded"] is False
    assert first.generate() == "caption"
    assert second.generate() == "vqa"
    assert first.generate() == "caption"

    snapshot = runtime.snapshot()
    assert snapshot["load_count"] == 1
    assert snapshot["adapters"]["caption"]["use_count"] == 2
    assert snapshot["adapters"]["vqa"]["use_count"] == 1
    assert sum(
        state["loaded"] for state in snapshot["adapters"].values()
    ) == 1
    assert ("unload_adapter", "caption") in backend.events
    assert ("unload_adapter", "vqa") in backend.events


def test_prepare_generation_inputs_strips_metadata_and_moves_tensors():
    model = FakeDeviceModel()

    prepared = prepare_generation_inputs(
        {
            "prompt": "internal prompt",
            "input_ids": FakeTensor(),
            "nested": {"pixel_values": FakeTensor()},
            "max_new_tokens": 20,
            "temperature": 0.1,
        },
        model=model,
        fallback_device="cuda:0",
    )

    assert "prompt" not in prepared
    assert prepared["input_ids"].device == "cuda:4"
    assert prepared["nested"]["pixel_values"].device == "cuda:4"
    assert prepared["max_new_tokens"] == 20
    assert prepared["temperature"] == 0.1


def test_generate_with_model_uses_cleaned_inputs():
    model = FakeDeviceModel()

    result = generate_with_model(
        model,
        {
            "prompt": "internal prompt",
            "input_ids": FakeTensor(),
            "question": "metadata",
            "do_sample": False,
        },
        fallback_device="cuda:0",
    )

    assert result == "ok"
    assert "prompt" not in model.kwargs
    assert "question" not in model.kwargs
    assert model.kwargs["input_ids"].device == "cuda:4"
    assert model.kwargs["do_sample"] is False


def test_base_session_temporarily_disables_adapter(tmp_path):
    backend = FakeBackend()
    runtime = SharedMLLMRuntime(
        MLLMRuntimeSpec.from_config(runtime_config()),
        backend=backend,
    )
    handle = runtime.handle("caption", str(tmp_path / "caption"))

    assert handle.generate() == "caption"
    with runtime.session() as session:
        assert session.adapter_name is None
        assert session.model.active_adapter is None


def test_handle_translates_with_base_model_and_no_task_adapter(tmp_path):
    backend = TranslationBackend()
    runtime = SharedMLLMRuntime(
        MLLMRuntimeSpec.from_config(runtime_config()),
        backend=backend,
    )
    handle = runtime.handle("caption", str(tmp_path / "caption"))

    translated = localize_generated_text(
        "A new building appears beside the road.",
        "zh",
        handle,
    )

    assert translated == "道路旁出现了一栋新建筑。"
    assert backend.model.generate_calls[0][0] is None


def test_unload_is_rejected_during_active_session():
    backend = FakeBackend()
    runtime = SharedMLLMRuntime(
        MLLMRuntimeSpec.from_config(runtime_config()),
        backend=backend,
    )

    with runtime.session():
        with pytest.raises(MLLMRuntimeBusyError):
            runtime.unload()

    runtime.unload()
    assert runtime.snapshot()["loaded"] is False


def test_real_peft_adapter_api_is_compatible(tmp_path):
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from torch import nn

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(4, 4)

        def forward(self, input_ids=None, **kwargs):
            return self.linear(input_ids)

    adapter_path = tmp_path / "adapter"
    trained = get_peft_model(
        TinyModel(),
        LoraConfig(
            task_type=TaskType.FEATURE_EXTRACTION,
            target_modules=["linear"],
            r=2,
            lora_alpha=4,
        ),
    )
    trained.save_pretrained(adapter_path)

    backend = TransformersMLLMBackend()
    model = backend.load_adapter(
        TinyModel(),
        "caption",
        str(adapter_path),
    )
    with backend.activation(model, "caption"):
        assert model.active_adapter == "caption"
        assert not any(
            parameter.requires_grad
            for name, parameter in model.named_parameters()
            if "lora_" in name
        )
    with backend.activation(model, None):
        output = model(input_ids=torch.ones(1, 4))
    assert output.shape == (1, 4)

    backend.unload_adapter(model, "caption")
    assert model.peft_config == {}
    model = backend.load_adapter(model, "vqa", str(adapter_path))
    assert set(model.peft_config) == {"vqa"}
