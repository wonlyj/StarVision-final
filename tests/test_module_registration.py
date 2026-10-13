from types import SimpleNamespace

from modules import register_all_modules
from modules.base_module import BaseModule
from orchestrator.src.tool_registry import ToolRegistry


class FakeModule(BaseModule):
    module_name = "change_detection"
    description = "fake"
    input_schema = {
        "type": "object",
        "required": [],
        "properties": {},
    }
    output_schema = {"type": "object"}

    def _load_model(self):
        return object()

    def preprocess(self, inputs):
        return inputs

    def infer(self, processed_inputs):
        return processed_inputs

    def postprocess(self, raw_outputs, inputs):
        return {}


def test_dynamic_registration_loads_available_enabled_module(monkeypatch):
    import modules

    real_import = modules.import_module

    def fake_import(name):
        if name == "modules.change_detection.src.module":
            return SimpleNamespace(ChangeDetectionModule=FakeModule)
        return real_import(name)

    monkeypatch.setattr(modules, "import_module", fake_import)
    registry = ToolRegistry()

    register_all_modules(
        {
            name: {"enabled": name == "change_detection", "device": "cpu"}
            for name in modules.MODULE_SPECS
        },
        registry=registry,
        strict=True,
    )

    assert list(registry.list_tools()) == ["change_detection"]


def test_nonempty_config_skips_modules_not_declared_in_deployment(monkeypatch):
    import modules

    monkeypatch.setattr(
        modules,
        "import_module",
        lambda name: SimpleNamespace(ChangeDetectionModule=FakeModule),
    )
    registry = ToolRegistry()

    register_all_modules(
        {"change_detection": {"enabled": True, "device": "cpu"}},
        registry=registry,
        strict=True,
    )

    assert list(registry.list_tools()) == ["change_detection"]
