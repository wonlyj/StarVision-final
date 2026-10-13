import json
from types import SimpleNamespace

from modules.base_module import BaseModule
from orchestrator.src.module_acceptance import ModuleAcceptanceRunner


class AcceptedModule(BaseModule):
    module_name = "accepted"
    description = "Acceptance test module"
    version = "1.2.3"
    input_schema = {
        "type": "object",
        "required": ["value"],
        "properties": {"value": {"type": "string"}},
        "additionalProperties": False,
    }
    output_schema = {
        "type": "object",
        "required": [
            "status",
            "module",
            "module_version",
            "inference_time_ms",
            "value",
        ],
        "properties": {
            "status": {"type": "string", "enum": ["success", "error"]},
            "module": {"type": "string"},
            "module_version": {"type": "string"},
            "inference_time_ms": {"type": "number"},
            "value": {"type": "string"},
        },
    }
    supported_datasets = ["fake"]
    weight_files = {}

    def _load_model(self):
        return object()

    def preprocess(self, inputs):
        return inputs

    def infer(self, processed_inputs):
        return processed_inputs["value"]

    def postprocess(self, raw_outputs, inputs):
        return {"value": raw_outputs}


class OverridesCallModule(AcceptedModule):
    def __call__(self, inputs):
        return {"status": "success"}


class ProductionOnlyModule(AcceptedModule):
    def _load_model(self):
        if self.config.get("mock_mode"):
            raise RuntimeError("real acceptance must disable mock mode")
        return object()


def script_main(argv=None):
    assert argv == ["--dry-run"]
    return 0


def build_importer(module_class):
    imports = {
        "fake.accepted.module": SimpleNamespace(
            AcceptedModule=module_class
        ),
        "modules.accepted.scripts.train": SimpleNamespace(
            main=script_main
        ),
        "modules.accepted.scripts.evaluate": SimpleNamespace(
            main=script_main
        ),
    }
    return imports.__getitem__


def test_acceptance_runner_passes_static_and_smoke_contracts():
    runner = ModuleAcceptanceRunner(
        module_specs={
            "accepted": ("fake.accepted.module", "AcceptedModule")
        },
        importer=build_importer(AcceptedModule),
    )

    report = runner.run(
        "accepted",
        {"device": "cpu", "precision": "fp32"},
        smoke_input={"value": "ok"},
    )

    assert report.passed
    assert report.status == "pass"
    assert all(check.status == "pass" for check in report.checks)


def test_acceptance_runner_real_call_disables_mock_mode():
    runner = ModuleAcceptanceRunner(
        module_specs={
            "accepted": ("fake.accepted.module", "AcceptedModule")
        },
        importer=build_importer(ProductionOnlyModule),
    )

    report = runner.run(
        "accepted",
        {"device": "cpu", "precision": "fp32", "mock_mode": True},
        run_script_dry_run=False,
        real_input={"value": "ok"},
    )

    assert report.passed
    assert any(
        check.name == "real_output_schema" and check.status == "pass"
        for check in report.checks
    )
    performance = next(
        check for check in report.checks if check.name == "real_performance"
    )
    assert performance.status == "pass"
    assert performance.details["inference_time_ms"] is not None


def test_acceptance_runner_rejects_call_override():
    runner = ModuleAcceptanceRunner(
        module_specs={
            "accepted": ("fake.accepted.module", "AcceptedModule")
        },
        importer=build_importer(OverridesCallModule),
    )

    report = runner.run(
        "accepted",
        run_script_dry_run=False,
    )

    base_call = next(
        check for check in report.checks if check.name == "base_call"
    )
    assert base_call.status == "fail"
    assert not report.passed


def test_acceptance_runner_reports_invalid_schema_without_crashing():
    class InvalidSchemaModule(AcceptedModule):
        input_schema = None

    runner = ModuleAcceptanceRunner(
        module_specs={
            "accepted": ("fake.accepted.module", "AcceptedModule")
        },
        importer=build_importer(InvalidSchemaModule),
    )

    report = runner.run(
        "accepted",
        run_script_dry_run=False,
        smoke_input={"value": "ok"},
    )

    assert not report.passed
    assert any(
        check.name == "input_schema" and check.status == "fail"
        for check in report.checks
    )
    assert any(
        check.name == "call_prerequisites"
        for check in report.checks
    )


def test_acceptance_runner_detects_canonical_schema_drift(tmp_path):
    canonical_input = dict(AcceptedModule.input_schema)
    canonical_input["required"] = ["different"]
    schema_text = (
        "# Accepted\n\n"
        "```json\n"
        + json.dumps(canonical_input)
        + "\n```\n\n```json\n"
        + json.dumps(AcceptedModule.output_schema)
        + "\n```\n"
    )
    (tmp_path / "accepted.md").write_text(
        schema_text,
        encoding="utf-8",
    )
    runner = ModuleAcceptanceRunner(
        module_specs={
            "accepted": ("fake.accepted.module", "AcceptedModule")
        },
        importer=build_importer(AcceptedModule),
        schema_root=tmp_path,
    )

    report = runner.run(
        "accepted",
        run_script_dry_run=False,
    )

    canonical_check = next(
        check
        for check in report.checks
        if check.name == "canonical_input_schema"
    )
    assert canonical_check.status == "fail"
