"""Unified inference entry point."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence
import argparse
import json
import logging
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.loader import ConfigError, build_module_configs, load_config
from modules import ModuleRegistrationError, register_all_modules
from orchestrator.src.agent import StarVisionAgent
from orchestrator.src.tool_registry import ToolRegistry


def build_parser() -> argparse.ArgumentParser:
    """Build the inference CLI parser."""
    parser = argparse.ArgumentParser(description="星瀚智算统一推理入口")
    parser.add_argument("--query", "-q")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument(
        "--image",
        action="append",
        default=[],
        metavar="[KEY=]PATH",
        help="单图可直接传路径；双时相使用 image_t1=... 和 image_t2=...",
    )
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
    )
    parser.add_argument("--no-mllm", action="store_true")
    parser.add_argument("--strict-modules", action="store_true")
    parser.add_argument("--list-tools", action="store_true")
    parser.add_argument("--json", action="store_true")
    return parser


def parse_images(values: Sequence[str]) -> Dict[str, str]:
    """Parse repeated ``--image`` arguments into the Agent image mapping."""
    images: Dict[str, str] = {}
    unnamed_index = 0
    for value in values:
        key, separator, path = value.partition("=")
        if separator:
            if not key or not path:
                raise ConfigError(f"Invalid image argument '{value}'")
            images[key] = path
            continue

        unnamed_index += 1
        if unnamed_index == 1:
            images["image"] = value
        else:
            images[f"image_{unnamed_index}"] = value
    return images


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Load modules and execute one natural-language query."""
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config, args.overrides)
        if args.no_mllm:
            config["orchestrator"]["mllm_model"] = ""

        logging.basicConfig(
            level=getattr(
                logging,
                str(config["system"].get("log_level", "INFO")).upper(),
                logging.INFO,
            ),
            format="%(levelname)s %(name)s: %(message)s",
        )

        registry = ToolRegistry()
        register_all_modules(
            build_module_configs(config),
            registry=registry,
            strict=args.strict_modules,
        )

        if args.list_tools:
            tools = registry.list_tools()
            if args.json:
                print(json.dumps(tools, ensure_ascii=False, indent=2))
            elif tools:
                for name, description in tools.items():
                    print(f"{name}: {description}")
            else:
                print("No implemented modules are currently available.")
            return 0

        if not args.query:
            parser.error("--query is required unless --list-tools is used")
        if not registry.list_tools():
            raise ModuleRegistrationError(
                "No implemented modules are available. "
                "Wait for module branches to be integrated or use --list-tools."
            )

        agent = StarVisionAgent(registry, config=config)
        result = agent.process_detailed(
            args.query,
            parse_images(args.image),
        )
        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(result.response)
        return 0
    except (ConfigError, ModuleRegistrationError) as error:
        print(f"[Run] {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
