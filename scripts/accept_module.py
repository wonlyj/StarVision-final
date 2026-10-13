"""Unified module integration acceptance entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import (
    ConfigError,
    build_module_configs,
    load_config,
    load_module_config,
)
from modules import MODULE_SPECS
from orchestrator.src.module_acceptance import ModuleAcceptanceRunner


def build_parser() -> argparse.ArgumentParser:
    """Build the acceptance CLI parser."""
    parser = argparse.ArgumentParser(
        description="星瀚智算模块集成验收工具"
    )
    parser.add_argument(
        "--module",
        required=True,
        choices=["all", *sorted(MODULE_SPECS)],
    )
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--module-config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="实例化模块并执行样例输入",
    )
    parser.add_argument(
        "--real",
        action="store_true",
        help="使用非 mock 配置执行真实权重/adapter 推理验收",
    )
    parser.add_argument(
        "--mock",
        action="store_true",
        help="Smoke 验收时显式启用模块 mock_mode",
    )
    parser.add_argument(
        "--input",
        dest="input_json",
        help="Smoke 输入 JSON；--module all 时使用模块名到输入的映射",
    )
    parser.add_argument("--input-file")
    parser.add_argument(
        "--skip-script-dry-run",
        action="store_true",
        help="只检查脚本 main 签名，不执行 --dry-run",
    )
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--output", help="将 JSON 报告写入指定路径")
    return parser


def _load_inputs(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    if args.input_json and args.input_file:
        raise ConfigError("--input and --input-file cannot be used together")
    if args.input_file:
        path = Path(args.input_file)
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise ConfigError(
                f"Cannot read smoke input file '{path}': {error}"
            ) from error
    elif args.input_json:
        try:
            value = json.loads(args.input_json)
        except json.JSONDecodeError as error:
            raise ConfigError(f"Invalid --input JSON: {error}") from error
    else:
        return None

    if not isinstance(value, dict):
        raise ConfigError("Smoke input must be a JSON object")
    return value


def _human_report(reports: list[Dict[str, Any]]) -> str:
    lines = []
    for report in reports:
        lines.append(
            f"[{report['status'].upper()}] {report['module']}"
        )
        for check in report["checks"]:
            marker = {
                "pass": "PASS",
                "warn": "WARN",
                "fail": "FAIL",
            }[check["status"]]
            lines.append(
                f"  {marker:4} {check['name']}: {check['message']}"
            )
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run acceptance checks and return nonzero when any module fails."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config, args.overrides)
        module_configs = build_module_configs(config)
        module_names = (
            list(MODULE_SPECS)
            if args.module == "all"
            else [args.module]
        )
        if args.module_config:
            if len(module_names) != 1:
                raise ConfigError(
                    "--module-config cannot be used with --module all"
                )
            custom = load_module_config(
                module_names[0],
                config,
                args.module_config,
            )
            custom["shared_mllm"] = module_configs[
                module_names[0]
            ]["shared_mllm"]
            module_configs[module_names[0]] = custom

        inputs = _load_inputs(args)
        if (args.smoke or args.real) and inputs is None:
            raise ConfigError(
                "--smoke/--real requires --input or --input-file"
            )
        if args.mock and not args.smoke:
            raise ConfigError("--mock requires --smoke")

        runner = ModuleAcceptanceRunner()
        reports = []
        for module_name in module_names:
            if args.mock:
                module_configs[module_name]["mock_mode"] = True
            smoke_input = None
            real_input = None
            if (args.smoke or args.real) and inputs is not None:
                module_input = (
                    inputs.get(module_name)
                    if args.module == "all"
                    else inputs
                )
                if not isinstance(module_input, dict):
                    raise ConfigError(
                        f"Missing input object for '{module_name}'"
                    )
                if args.smoke:
                    smoke_input = module_input
                if args.real:
                    real_input = module_input
            report = runner.run(
                module_name,
                module_configs.get(module_name, {}),
                run_script_dry_run=not args.skip_script_dry_run,
                smoke_input=smoke_input,
                real_input=real_input,
            )
            reports.append(report.to_dict())

        payload = {
            "status": (
                "pass"
                if all(report["passed"] for report in reports)
                else "fail"
            ),
            "reports": reports,
        }
        rendered_json = json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(rendered_json + "\n", encoding="utf-8")
        print(rendered_json if args.json else _human_report(reports))
        return 0 if payload["status"] == "pass" else 1
    except ConfigError as error:
        print(f"[Accept] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
