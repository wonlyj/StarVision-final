"""Unified training entry point."""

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
    """Build the training CLI parser."""
    parser = argparse.ArgumentParser(description="星瀚智算统一训练入口")
    parser.add_argument("--module", required=True, choices=sorted(MODULE_SPECS))
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--module-config")
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16", "8bit", "4bit"],
    )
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
    """Validate configuration and dispatch to the selected module trainer."""
    parser = build_parser()
    args, delegated = parser.parse_known_args(argv)

    try:
        config = load_config(args.config, args.overrides)
        module_config = config["modules"][args.module]
        if not module_config.get("enabled", True):
            raise ConfigError(f"Module '{args.module}' is disabled")

        module_args = list(delegated)
        if args.module_config:
            module_args.extend(["--config", args.module_config])
        if args.precision:
            module_args.extend(["--precision", args.precision])

        if args.dry_run:
            print(json.dumps({
                "action": "train",
                "module": args.module,
                "script": str(module_script_path(args.module, "train")),
                "arguments": module_args,
            }, ensure_ascii=False, indent=2))
            return 0
        return run_module_script(args.module, "train", module_args)
    except (ConfigError, DispatchError) as error:
        print(f"[Train] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
