"""Static and smoke acceptance checks for team-owned task modules."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from importlib import import_module
from inspect import isabstract, isclass, signature
from io import StringIO
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional
import json
import re

from jsonschema import Draft7Validator, ValidationError

from modules import MODULE_SPECS
from modules.base_module import BaseModule
from orchestrator.src.tool_registry import ToolRegistry


COMMON_OUTPUT_FIELDS = {
    "status",
    "module",
    "module_version",
    "inference_time_ms",
}
SEMVER_PATTERN = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)


@dataclass(frozen=True)
class AcceptanceCheck:
    """One acceptance check result."""

    name: str
    status: str
    message: str
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable check."""
        return {
            "name": self.name,
            "status": self.status,
            "message": self.message,
            "details": self.details,
        }


@dataclass
class ModuleAcceptanceReport:
    """Acceptance results for one task module."""

    module_name: str
    checks: list[AcceptanceCheck] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """Return whether no check failed."""
        return all(check.status != "fail" for check in self.checks)

    @property
    def status(self) -> str:
        """Return pass, warn, or fail."""
        if not self.passed:
            return "fail"
        if any(check.status == "warn" for check in self.checks):
            return "warn"
        return "pass"

    def add(
        self,
        name: str,
        status: str,
        message: str,
        **details: Any,
    ) -> None:
        """Append one check result."""
        self.checks.append(
            AcceptanceCheck(name, status, message, details)
        )

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-serializable report."""
        return {
            "module": self.module_name,
            "status": self.status,
            "passed": self.passed,
            "checks": [check.to_dict() for check in self.checks],
        }


class ModuleAcceptanceRunner:
    """Run integration readiness checks without requiring real weights."""

    def __init__(
        self,
        *,
        module_specs: Mapping[str, tuple[str, str]] = MODULE_SPECS,
        importer: Callable[[str], Any] = import_module,
        schema_root: Optional[Path] = None,
    ):
        self.module_specs = dict(module_specs)
        self.importer = importer
        self.schema_root = (
            schema_root
            if schema_root is not None
            else Path(__file__).resolve().parents[2] / "docs" / "schemas"
        )

    def run(
        self,
        module_name: str,
        module_config: Optional[Mapping[str, Any]] = None,
        *,
        run_script_dry_run: bool = True,
        smoke_input: Optional[Mapping[str, Any]] = None,
        real_input: Optional[Mapping[str, Any]] = None,
    ) -> ModuleAcceptanceReport:
        """Run static checks and an optional instantiated smoke call."""
        report = ModuleAcceptanceReport(module_name)
        spec = self.module_specs.get(module_name)
        if spec is None:
            report.add(
                "module_spec",
                "fail",
                f"Unknown module '{module_name}'",
            )
            return report

        module_path, class_name = spec
        self._check_scripts(
            report,
            module_name,
            run_script_dry_run,
        )
        module_class = self._load_module_class(
            report,
            module_path,
            class_name,
        )
        if module_class is None:
            return report

        self._check_class_contract(
            report,
            module_name,
            class_name,
            module_class,
        )
        self._check_schema_contract(report, module_class)
        self._check_canonical_schemas(
            report,
            module_name,
            module_class,
        )

        if smoke_input is not None or real_input is not None:
            if (
                issubclass(module_class, BaseModule)
                and not isabstract(module_class)
                and isinstance(
                    getattr(module_class, "input_schema", None),
                    dict,
                )
                and isinstance(
                    getattr(module_class, "output_schema", None),
                    dict,
                )
            ):
                if smoke_input is not None:
                    self._run_module_call(
                        report,
                        module_name,
                        module_class,
                        dict(module_config or {}),
                        dict(smoke_input),
                        prefix="smoke",
                        label="Smoke",
                    )
                if real_input is not None:
                    real_config = dict(module_config or {})
                    real_config["mock_mode"] = False
                    self._run_module_call(
                        report,
                        module_name,
                        module_class,
                        real_config,
                        dict(real_input),
                        prefix="real",
                        label="Real",
                        require_production=True,
                    )
            else:
                report.add(
                    "call_prerequisites",
                    "fail",
                    "Module call skipped because static contract checks failed",
                )
        return report

    def _load_module_class(
        self,
        report: ModuleAcceptanceReport,
        module_path: str,
        class_name: str,
    ) -> Optional[type]:
        try:
            imported = self.importer(module_path)
        except Exception as error:
            report.add(
                "module_import",
                "fail",
                f"Cannot import {module_path}: {error}",
                error_type=type(error).__name__,
            )
            return None

        module_class = getattr(imported, class_name, None)
        if module_class is None:
            report.add(
                "module_class",
                "fail",
                f"Expected class {class_name} was not found",
                module_path=module_path,
            )
            return None
        if not isclass(module_class):
            report.add(
                "module_class",
                "fail",
                f"{class_name} exists but is not a class",
                module_path=module_path,
            )
            return None
        report.add(
            "module_import",
            "pass",
            f"Imported {module_path}.{class_name}",
        )
        return module_class

    @staticmethod
    def _check_class_contract(
        report: ModuleAcceptanceReport,
        module_name: str,
        class_name: str,
        module_class: type,
    ) -> None:
        if not issubclass(module_class, BaseModule):
            report.add(
                "base_module",
                "fail",
                f"{class_name} does not inherit BaseModule",
            )
            return
        report.add(
            "base_module",
            "pass",
            f"{class_name} inherits BaseModule",
        )

        if isabstract(module_class):
            report.add(
                "abstract_methods",
                "fail",
                "Module class still has abstract methods",
                methods=sorted(module_class.__abstractmethods__),
            )
        else:
            report.add(
                "abstract_methods",
                "pass",
                "All BaseModule abstract methods are implemented",
            )

        actual_name = getattr(module_class, "module_name", None)
        if actual_name != module_name:
            report.add(
                "module_name",
                "fail",
                f"module_name must be '{module_name}', got '{actual_name}'",
            )
        else:
            report.add(
                "module_name",
                "pass",
                f"module_name is '{module_name}'",
            )

        description = getattr(module_class, "description", "")
        if not isinstance(description, str) or not description.strip():
            report.add(
                "description",
                "fail",
                "description must be a non-empty string",
            )
        else:
            report.add(
                "description",
                "pass",
                "description is present",
            )

        version = getattr(module_class, "version", "")
        if not isinstance(version, str) or not SEMVER_PATTERN.match(version):
            report.add(
                "version",
                "fail",
                f"version must use SemVer, got '{version}'",
            )
        else:
            report.add("version", "pass", f"version is {version}")

        if "__call__" in module_class.__dict__:
            report.add(
                "base_call",
                "fail",
                "Module must not override BaseModule.__call__",
            )
        else:
            report.add(
                "base_call",
                "pass",
                "BaseModule.__call__ is preserved",
            )

    @staticmethod
    def _check_schema_contract(
        report: ModuleAcceptanceReport,
        module_class: type,
    ) -> None:
        for schema_name in ("input_schema", "output_schema"):
            schema = getattr(module_class, schema_name, None)
            if not isinstance(schema, dict):
                report.add(
                    schema_name,
                    "fail",
                    f"{schema_name} must be a dictionary",
                )
                continue
            try:
                Draft7Validator.check_schema(schema)
            except Exception as error:
                report.add(
                    schema_name,
                    "fail",
                    f"{schema_name} is not valid Draft-07: {error}",
                )
                continue

            if schema.get("type") != "object":
                report.add(
                    schema_name,
                    "fail",
                    f"{schema_name}.type must be 'object'",
                )
                continue
            report.add(
                schema_name,
                "pass",
                f"{schema_name} is valid JSON Schema Draft-07",
            )

        input_schema = getattr(module_class, "input_schema", {})
        if not isinstance(input_schema, dict):
            input_schema = {}
        if "additionalProperties" not in input_schema:
            report.add(
                "input_additional_properties",
                "warn",
                "input_schema should set additionalProperties=false",
            )
        elif input_schema["additionalProperties"] is not False:
            report.add(
                "input_additional_properties",
                "fail",
                "input_schema.additionalProperties must be false",
            )
        else:
            report.add(
                "input_additional_properties",
                "pass",
                "Schema rejects undeclared input fields",
            )

        input_properties = input_schema.get("properties", {})
        if not isinstance(input_properties, dict):
            input_properties = {}
        input_required = input_schema.get("required", [])
        if not isinstance(input_required, list):
            input_required = []
        unknown_required = sorted(
            set(input_required) - set(input_properties)
        )
        if unknown_required:
            report.add(
                "input_required_fields",
                "fail",
                "input_schema.required contains undeclared properties",
                fields=unknown_required,
            )
        else:
            report.add(
                "input_required_fields",
                "pass",
                "All required inputs are declared in properties",
            )

        output_schema = getattr(module_class, "output_schema", {})
        if not isinstance(output_schema, dict):
            output_schema = {}
        output_properties = output_schema.get("properties", {})
        if not isinstance(output_properties, dict):
            output_properties = {}
        missing = sorted(COMMON_OUTPUT_FIELDS - set(output_properties))
        if missing:
            report.add(
                "common_output_fields",
                "fail",
                "output_schema is missing common fields",
                missing=missing,
            )
        else:
            report.add(
                "common_output_fields",
                "pass",
                "output_schema contains all common fields",
            )

        output_required = output_schema.get("required", [])
        if not isinstance(output_required, list):
            output_required = []
        missing_required = sorted(
            COMMON_OUTPUT_FIELDS - set(output_required)
        )
        if missing_required:
            report.add(
                "common_output_required",
                "fail",
                "output_schema.required is missing common fields",
                missing=missing_required,
            )
        else:
            report.add(
                "common_output_required",
                "pass",
                "All common output fields are required",
            )

    def _check_canonical_schemas(
        self,
        report: ModuleAcceptanceReport,
        module_name: str,
        module_class: type,
    ) -> None:
        schema_path = self.schema_root / (
            module_name.replace("_", "-") + ".md"
        )
        if not schema_path.is_file():
            if module_name in MODULE_SPECS:
                report.add(
                    "canonical_schema",
                    "fail",
                    f"Canonical schema document not found: {schema_path}",
                )
            return

        try:
            text = schema_path.read_text(encoding="utf-8")
            blocks = re.findall(
                r"```json\s*(.*?)\s*```",
                text,
                flags=re.DOTALL | re.IGNORECASE,
            )
            if len(blocks) < 2:
                raise ValueError(
                    "Expected input and output JSON code blocks"
                )
            canonical_input = json.loads(blocks[0])
            canonical_output = json.loads(blocks[1])
        except (OSError, ValueError, json.JSONDecodeError) as error:
            report.add(
                "canonical_schema",
                "fail",
                f"Cannot parse canonical schema: {error}",
                path=str(schema_path),
            )
            return

        for schema_name, expected in (
            ("input_schema", canonical_input),
            ("output_schema", canonical_output),
        ):
            actual = getattr(module_class, schema_name, None)
            if actual != expected:
                report.add(
                    f"canonical_{schema_name}",
                    "fail",
                    f"{schema_name} differs from {schema_path.name}",
                )
            else:
                report.add(
                    f"canonical_{schema_name}",
                    "pass",
                    f"{schema_name} matches {schema_path.name}",
                )

    def _check_scripts(
        self,
        report: ModuleAcceptanceReport,
        module_name: str,
        run_dry_run: bool,
    ) -> None:
        for action in ("train", "evaluate"):
            import_path = f"modules.{module_name}.scripts.{action}"
            check_name = f"{action}_script"
            try:
                script = self.importer(import_path)
            except Exception as error:
                report.add(
                    check_name,
                    "fail",
                    f"Cannot import {import_path}: {error}",
                )
                continue

            main = getattr(script, "main", None)
            if not callable(main):
                report.add(
                    check_name,
                    "fail",
                    "Expected callable main(argv=None) -> int",
                )
                continue
            parameters = list(signature(main).parameters.values())
            if not parameters:
                report.add(
                    check_name,
                    "fail",
                    "main must accept an argv parameter",
                )
                continue

            if not run_dry_run:
                report.add(
                    check_name,
                    "pass",
                    "main(argv=None) is available",
                )
                continue

            stdout = StringIO()
            stderr = StringIO()
            try:
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    result = main(["--dry-run"])
                exit_code = int(result) if result is not None else 0
            except SystemExit as error:
                try:
                    exit_code = int(error.code or 0)
                except (TypeError, ValueError):
                    exit_code = 1
            except Exception as error:
                report.add(
                    check_name,
                    "fail",
                    f"--dry-run raised {type(error).__name__}: {error}",
                )
                continue

            if exit_code != 0:
                report.add(
                    check_name,
                    "fail",
                    f"--dry-run returned exit code {exit_code}",
                    stdout=stdout.getvalue().strip(),
                    stderr=stderr.getvalue().strip(),
                )
            else:
                report.add(
                    check_name,
                    "pass",
                    "main(['--dry-run']) completed successfully",
                )

    @staticmethod
    def _run_module_call(
        report: ModuleAcceptanceReport,
        module_name: str,
        module_class: type,
        module_config: Dict[str, Any],
        call_input: Dict[str, Any],
        *,
        prefix: str,
        label: str,
        require_production: bool = False,
    ) -> None:
        if require_production and module_config.get("mock_mode", False):
            report.add(
                f"{prefix}_mode",
                "fail",
                f"{label} acceptance must run with mock_mode=false",
            )
            return

        try:
            instance = module_class(module_config)
        except Exception as error:
            report.add(
                f"{prefix}_instantiation",
                "fail",
                f"Module instantiation failed: {error}",
                error_type=type(error).__name__,
            )
            return

        report.add(
            f"{prefix}_instantiation",
            "pass",
            "Module instantiated successfully",
        )

        registry = ToolRegistry()
        try:
            registry.register(instance)
        except Exception as error:
            report.add(
                f"{prefix}_registration",
                "fail",
                f"Dynamic registration failed: {error}",
            )
            return
        report.add(
            f"{prefix}_registration",
            "pass",
            "Module registered in ToolRegistry",
        )

        try:
            Draft7Validator(instance.input_schema).validate(call_input)
        except ValidationError as error:
            report.add(
                f"{prefix}_input",
                "fail",
                f"{label} input does not match input_schema: {error.message}",
            )
            return
        report.add(
            f"{prefix}_input",
            "pass",
            f"{label} input matches input_schema",
        )

        cuda_peak_mib = None
        if prefix == "real":
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        try:
            result = registry.call(module_name, call_input)
        except Exception as error:
            report.add(
                f"{prefix}_call",
                "fail",
                f"Module call raised {type(error).__name__}: {error}",
            )
            return

        if not isinstance(result, dict):
            report.add(
                f"{prefix}_call",
                "fail",
                "Module call must return a dictionary",
            )
            return

        missing = sorted(COMMON_OUTPUT_FIELDS - set(result))
        if missing:
            report.add(
                f"{prefix}_common_output",
                "fail",
                f"{label} output is missing common fields",
                missing=missing,
            )
        else:
            report.add(
                f"{prefix}_common_output",
                "pass",
                f"{label} output contains common fields",
            )

        if result.get("status") != "success":
            report.add(
                f"{prefix}_call",
                "fail",
                f"Module returned status={result.get('status')}",
                error=result.get("error"),
                error_type=result.get("error_type"),
            )
            return

        try:
            Draft7Validator(instance.output_schema).validate(result)
        except ValidationError as error:
            report.add(
                f"{prefix}_output_schema",
                "fail",
                f"{label} output violates output_schema: {error.message}",
            )
        else:
            report.add(
                f"{prefix}_output_schema",
                "pass",
                f"{label} output matches output_schema",
            )
            if prefix == "real":
                try:
                    import torch

                    if torch.cuda.is_available():
                        cuda_peak_mib = round(
                            torch.cuda.max_memory_allocated() / 1024 ** 2,
                            2,
                        )
                except Exception:
                    cuda_peak_mib = None
                report.add(
                    "real_performance",
                    "pass",
                    "Real module call completed",
                    inference_time_ms=result.get("inference_time_ms"),
                    cuda_peak_allocated_mib=cuda_peak_mib,
                    output_keys=sorted(result.keys()),
                )
