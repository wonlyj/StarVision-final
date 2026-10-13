"""Non-training orchestration contract for the R0-R6 pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

from modules.flood_change_captioning.scripts.evaluate import main as evaluate_main
from modules.flood_change_captioning.scripts.select_candidate import main as select_main
from modules.flood_change_captioning.scripts.train import main as train_main


STAGES = ("R0", "R1", "R2", "R3", "R4", "R5", "R6")


def build_stage_plan() -> list[dict[str, object]]:
    """Return the fixed candidate cardinalities; R5 is intentionally singular."""
    return [
        *({"stage": "R1", "hidden_dim": hidden, "seed": 42} for hidden in (128, 192, 256)),
        *({"stage": "R2", "learning_rate": rate, "seed": 42} for rate in (5e-5, 1e-4, 2e-4)),
        *({"stage": "R3", "seed": seed} for seed in (17, 42, 73)),
        {"stage": "R4", "action": "select"},
        {"stage": "R5", "action": "single_final_lora"},
        {"stage": "R6", "action": "frozen_test"},
    ]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run resumable flood captioning pipeline")
    parser.add_argument("--from-stage", choices=STAGES, default="R0")
    parser.add_argument("--to-stage", choices=STAGES, default="R6")
    parser.add_argument("--manifest")
    parser.add_argument("--r0-identity")
    parser.add_argument("--feature-cache")
    parser.add_argument("--data-root")
    parser.add_argument("--derived-xbd-root")
    parser.add_argument("--base-model")
    parser.add_argument("--predictions")
    parser.add_argument("--device", default="cpu", help="device for evidence search stages (cpu or cuda)")
    parser.add_argument("--output-root", default="modules/flood_change_captioning/outputs")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if args.dry_run:
        start, end = STAGES.index(args.from_stage), STAGES.index(args.to_stage)
        if start > end:
            print("[run_pipeline] from-stage must precede to-stage")
            return 2
        selected = STAGES[start:end + 1]
        print(json.dumps({"stage_range": [selected[0], selected[-1]], "plan": [item for item in build_stage_plan() if item["stage"] in selected], "writes": False, "real_training": False}))
        return 0
    if STAGES.index(args.from_stage) > STAGES.index(args.to_stage):
        print("[run_pipeline] from-stage must precede to-stage")
        return 2
    if not args.execute:
        print("[run_pipeline] real execution requires explicit --execute")
        return 2
    required = ("manifest", "r0_identity", "feature_cache", "data_root", "derived_xbd_root", "base_model")
    missing = [f"--{name.replace('_', '-')}" for name in required if not getattr(args, name)]
    if missing:
        print(f"[run_pipeline] required: {', '.join(missing)}")
        return 2
    try:
        return _execute(args)
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        print(f"[run_pipeline] {error}")
        return 2


def _execute(args: argparse.Namespace) -> int:
    root = Path(args.output_root)
    selected_hidden = _run_search(args, root, "R1", "capacity", "hidden-dim", (128, 192, 256))
    if selected_hidden is None:
        return 2
    selected_lr = _run_search(args, root, "R2", "learning_rate", "learning-rate", (5e-5, 1e-4, 2e-4), hidden_dim=int(selected_hidden))
    if selected_lr is None:
        return 2
    candidates: list[Path] = []
    for seed in (17, 42, 73):
        output = root / "r3" / f"seed-{seed}"
        code = train_main(_evidence_args(args, "final_head", output, seed=seed, hidden_dim=int(selected_hidden), learning_rate=float(selected_lr)))
        if code:
            return code
        candidates.append(output)
    selected_head = root / "r4" / "selected_head.json"
    if select_main([*(value for path in candidates for value in ("--candidate", str(path))), "--output", str(selected_head)]):
        return 2
    selected = json.loads(selected_head.read_text(encoding="utf-8"))
    lora_output = root / "r5" / "final_lora"
    code = train_main([
        "--stage", "lora", "--seed", str(selected["model_seed"]), "--selected-seed", str(selected["model_seed"]),
        "--manifest", args.manifest, "--r0-identity", args.r0_identity, "--output", str(lora_output),
        "--selected-head", str(selected_head), "--base-model", args.base_model, "--data-root", args.data_root,
        "--derived-xbd-root", args.derived_xbd_root,
    ])
    if code:
        return code
    if not args.predictions:
        print("[run_pipeline] --predictions is required for R6 after model inference")
        return 2
    return evaluate_main(["--split", "test", "--manifest", args.manifest, "--r0-identity", args.r0_identity,
                          "--predictions", args.predictions, "--output", str(root / "r6")])


def _run_search(args: argparse.Namespace, root: Path, stage: str, train_stage: str, option: str,
                values: Sequence[float | int], *, hidden_dim: int | None = None) -> float | int | None:
    results: list[tuple[float, float | int]] = []
    for value in values:
        output = root / stage.lower() / f"{option}-{value}" / "seed-42"
        keywords = {"seed": 42, "hidden_dim": hidden_dim or (int(value) if option == "hidden-dim" else 128),
                    "learning_rate": float(value) if option == "learning-rate" else 1e-4}
        if train_main(_evidence_args(args, train_stage, output, **keywords)):
            return None
        metrics = json.loads((output / "dev_metrics.json").read_text(encoding="utf-8"))
        results.append((float(metrics["source_balanced_evidence_macro_f1"]), value))
    return min(results, key=lambda item: (-item[0], item[1]))[1]


def _evidence_args(args: argparse.Namespace, stage: str, output: Path, *, seed: int, hidden_dim: int, learning_rate: float) -> list[str]:
    return ["--stage", stage, "--seed", str(seed), "--manifest", args.manifest, "--r0-identity", args.r0_identity,
            "--feature-cache", args.feature_cache, "--output", str(output), "--hidden-dim", str(hidden_dim),
            "--learning-rate", str(learning_rate), "--device", args.device]


if __name__ == "__main__":
    raise SystemExit(main())
