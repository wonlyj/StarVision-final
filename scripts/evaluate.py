"""Unified evaluation entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import ConfigError, load_config
from modules import MODULE_SPECS
from scripts.module_dispatch import (
    DispatchError,
    module_script_path,
    run_module_script,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the evaluation CLI parser."""
    parser = argparse.ArgumentParser(description="星瀚智算统一评测入口")
    parser.add_argument(
        "--module",
        required=True,
        choices=["all", *sorted(MODULE_SPECS)],
    )
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--module-config")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Validate configuration and dispatch module evaluation scripts."""
    parser = build_parser()
    args, delegated = parser.parse_known_args(argv)

    try:
        config = load_config(args.config, args.overrides)
        module_names = (
            [
                name for name in MODULE_SPECS
                if name in config["modules"]
                and config["modules"][name].get("enabled", True)
            ]
            if args.module == "all"
            else [args.module]
        )
        plans = []
        for module_name in module_names:
            module_args = [*delegated, "--dataset", args.dataset]
            if args.module_config:
                if len(module_names) > 1:
                    raise ConfigError(
                        "--module-config cannot be used with --module all"
                    )
                module_args.extend(["--config", args.module_config])
            plans.append({
                "action": "evaluate",
                "module": module_name,
                "script": str(module_script_path(module_name, "evaluate")),
                "arguments": module_args,
            })

        if args.dry_run:
            print(json.dumps(plans, ensure_ascii=False, indent=2))
            return 0

        failures = []
        for plan in plans:
            try:
                code = run_module_script(
                    plan["module"],
                    "evaluate",
                    plan["arguments"],
                )
                if code:
                    failures.append(f"{plan['module']}: exit code {code}")
            except DispatchError as error:
                failures.append(str(error))
        if failures:
            raise DispatchError("; ".join(failures))
        return 0
    except (ConfigError, DispatchError) as error:
        print(f"[Evaluate] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
