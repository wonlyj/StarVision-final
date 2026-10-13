"""QLoRA training entry point for visual question answering."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import hashlib
import json
import random
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.visual_qa.src.data import (
    canonicalize_question_type,
    prepare_vqa_conversations,
    rebalance_records_by_type,
    split_records_by_image,
    write_jsonl,
)
from modules.visual_qa.src.utils import render_chat_text


def build_parser() -> argparse.ArgumentParser:
    """Build the visual-QA training parser."""
    parser = argparse.ArgumentParser(description="Train visual-QA LoRA")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--data-root")
    parser.add_argument("--annotation-file")
    parser.add_argument("--train-jsonl")
    parser.add_argument("--validation-jsonl")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--split-only", action="store_true")
    parser.add_argument("--prepared-output", default="outputs/visual_qa/train.jsonl")
    parser.add_argument("--manifest-dir", default="outputs/visual_qa/manifests")
    parser.add_argument("--base-model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--output", default="modules/visual_qa/weights/lora_adapter")
    parser.add_argument("--run-dir")
    parser.add_argument("--language", default="en", choices=["zh", "en"])
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--precision", default="8bit", choices=["8bit", "4bit"])
    parser.add_argument(
        "--compute-dtype",
        default="bf16",
        choices=["fp16", "bf16"],
    )
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--split-seed", type=int, default=20260713)
    parser.add_argument("--augmentation-seed", type=int, default=20260714)
    parser.add_argument("--dev-ratio", type=float, default=0.1)
    parser.add_argument("--type-weights", default="")
    parser.add_argument("--checkpoint-metric", default="eval_loss")
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--save-strategy",
        default="epoch",
        choices=["epoch", "steps"],
        help="Checkpoint cadence; controlled round two uses step checkpoints.",
    )
    parser.add_argument(
        "--save-steps",
        type=int,
        default=500,
        help="Checkpoint interval when --save-strategy=steps.",
    )
    parser.add_argument("--save-total-limit", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int)
    parser.add_argument("--max-dev-samples", type=int)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--resume-from-checkpoint")
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Load processor and base model, then exit before training.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the QLoRA training job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.save_strategy == "steps" and args.save_steps <= 0:
        parser.error("--save-steps must be positive when --save-strategy=steps")
    try:
        type_weights = parse_type_weights(args.type_weights)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    use_4bit = bool(args.use_4bit or args.precision == "4bit")
    training_method = "4-bit QLoRA" if use_4bit else "8-bit QLoRA"
    plan = {
        "action": "train",
        "module": "visual_qa",
        "dataset": args.dataset,
        "training_method": training_method,
        "base_model": args.base_model,
        "adapter_output": args.output,
        "run_dir": args.run_dir,
        "prepared_output": args.prepared_output,
        "lora_r": args.lora_r,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "precision": args.precision,
        "compute_dtype": args.compute_dtype,
        "init_only": bool(args.init_only),
        "split_only": bool(args.split_only),
        "validation_jsonl": args.validation_jsonl,
        "seed": args.seed,
        "split_seed": args.split_seed,
        "augmentation_seed": args.augmentation_seed,
        "dev_ratio": args.dev_ratio,
        "type_weights": type_weights,
        "checkpoint_metric": args.checkpoint_metric,
        "save_strategy": args.save_strategy,
        "save_steps": args.save_steps,
        "requires": [
            "VRSBench VQA or MME-RealWorld RS image-question-answer records",
            "Qwen2-VL-2B base model available on the AutoDL instance",
        ],
    }
    if args.data_root:
        plan["data_root"] = args.data_root

    if args.dry_run:
        print_json(plan)
        return 0

    try:
        train_jsonl = prepare_training_file(args)
        if args.prepare_only:
            print_json({
                "action": "prepare",
                "module": "visual_qa",
                "dataset": args.dataset,
                "prepared_samples": count_jsonl(train_jsonl),
                "output": str(train_jsonl),
            })
            return 0

        if args.split_only:
            print_json(write_split_manifests(args, train_jsonl))
            return 0

        result = run_qlora_training(
            args,
            train_jsonl,
            type_weights=type_weights,
        )
        print_json(result)
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def prepare_training_file(args: argparse.Namespace) -> Path:
    """Return an existing or newly prepared training JSONL path."""
    if args.train_jsonl:
        path = Path(args.train_jsonl).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"train jsonl not found: {path}")
        return path
    if not args.data_root:
        raise ValueError("--data-root is required unless --train-jsonl is provided")
    output = Path(args.prepared_output).expanduser().resolve()
    records = prepare_vqa_conversations(
        args.data_root,
        args.annotation_file,
        language=args.language,
        source_dataset=args.dataset,
    )
    write_jsonl(records, output)
    return output


def count_jsonl(path: Path) -> int:
    """Count non-empty JSONL rows."""
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load prepared training rows."""
    rows = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"empty training jsonl: {path}")
    return rows


def parse_type_weights(value: str) -> dict[str, float]:
    """Parse a canonical ``type=weight`` comma-separated specification."""
    weights: dict[str, float] = {}
    if not value.strip():
        return weights
    for item in value.split(","):
        if "=" not in item:
            raise ValueError(f"invalid type weight entry: {item}")
        raw_type, raw_weight = item.split("=", 1)
        question_type = canonicalize_question_type(raw_type)
        weight = float(raw_weight)
        if weight <= 0:
            raise ValueError(f"type weight must be positive: {item}")
        weights[question_type] = weight
    return dict(sorted(weights.items()))


def write_split_manifests(
    args: argparse.Namespace,
    source_path: Path,
) -> dict[str, Any]:
    """Write deterministic image-disjoint train/dev manifests and audit data."""
    records = load_jsonl(source_path)
    train_records, dev_records = split_records_by_image(
        records,
        dev_ratio=float(args.dev_ratio),
        seed=int(args.split_seed),
    )
    manifest_dir = Path(args.manifest_dir).expanduser().resolve()
    train_path = manifest_dir / "train.jsonl"
    dev_path = manifest_dir / "dev.jsonl"
    write_jsonl(train_records, train_path)
    write_jsonl(dev_records, dev_path)
    summary = {
        "action": "split",
        "module": "visual_qa",
        "source": str(source_path),
        "source_sha256": file_sha256(source_path),
        "split_seed": int(args.split_seed),
        "augmentation_seed": int(args.augmentation_seed),
        "augmentation_policy": "none",
        "dev_ratio": float(args.dev_ratio),
        "train_samples": len(train_records),
        "dev_samples": len(dev_records),
        "train_images": len({str(row["image"]) for row in train_records}),
        "dev_images": len({str(row["image"]) for row in dev_records}),
        "type_counts": {
            "train": question_type_counts(train_records),
            "dev": question_type_counts(dev_records),
        },
        "manifests": {"train": str(train_path), "dev": str(dev_path)},
        "manifest_sha256": {
            "train": file_sha256(train_path),
            "dev": file_sha256(dev_path),
        },
    }
    (manifest_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return summary


def question_type_counts(records: list[dict[str, Any]]) -> dict[str, int]:
    """Return sorted canonical question-type counts."""
    counts = Counter(
        canonicalize_question_type(str(record.get("question_type") or "scene"))
        for record in records
    )
    return dict(sorted(counts.items()))


def file_sha256(path: Path) -> str:
    """Return the SHA256 digest of one evidence file."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class VQAJsonlDataset:
    """Tiny torch Dataset wrapper around prepared VQA conversations."""

    def __init__(self, records: list[dict[str, Any]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


class VQATrainingCollator:
    """Build Qwen2-VL batches and mask prompt tokens from labels."""

    def __init__(self, processor: Any):
        self.processor = processor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        prompts = [feature["messages"][0]["content"] for feature in features]
        answers = [feature["answer"] for feature in features]
        image_batches = [load_images(feature["images"]) for feature in features]
        texts = [
            render_chat_text(
                self.processor,
                prompt=prompt,
                image=images[0],
                answer=answer,
                add_generation_prompt=False,
            )
            for prompt, images, answer in zip(prompts, image_batches, answers)
        ]
        prompt_texts = [
            render_chat_text(
                self.processor,
                prompt=prompt,
                image=images[0],
                add_generation_prompt=True,
            )
            for prompt, images in zip(prompts, image_batches)
        ]
        encoded = self.processor(
            text=texts,
            images=image_batches,
            return_tensors="pt",
            padding=True,
        )
        prompt_encoded = self.processor(
            text=prompt_texts,
            images=image_batches,
            return_tensors="pt",
            padding=True,
        )
        labels = encoded["input_ids"].clone()
        for row in range(labels.shape[0]):
            prompt_positions = prompt_encoded["attention_mask"][row].nonzero(
                as_tuple=False
            ).flatten()
            full_positions = encoded["attention_mask"][row].nonzero(
                as_tuple=False
            ).flatten()
            prompt_length = int(prompt_positions.numel())
            if prompt_length > int(full_positions.numel()):
                raise ValueError(
                    "Qwen chat-template prompt is longer than the full "
                    f"training sequence for batch row {row}"
                )
            prompt_ids = prompt_encoded["input_ids"][row, prompt_positions]
            full_prompt_positions = full_positions[:prompt_length]
            full_prompt_ids = encoded["input_ids"][row, full_prompt_positions]
            if not bool((prompt_ids == full_prompt_ids).all().item()):
                raise ValueError(
                    "Qwen chat-template prompt tokens are not a prefix of "
                    f"the full training sequence for batch row {row}"
                )
            labels[row, full_prompt_positions] = -100
        labels[encoded["attention_mask"] == 0] = -100
        encoded["labels"] = labels
        return dict(encoded)


def load_images(paths: list[str]) -> list[Any]:
    """Load a one-image sample for the processor."""
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    return images


def run_qlora_training(
    args: argparse.Namespace,
    train_jsonl: Path,
    *,
    type_weights: dict[str, float],
) -> dict[str, Any]:
    """Run a real PEFT QLoRA training job on prepared conversations."""
    try:
        import torch
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
        )
        try:
            from transformers import Qwen2VLForConditionalGeneration as ModelClass
        except ImportError:
            from transformers import AutoModelForImageTextToText as ModelClass
    except ImportError as exc:
        raise RuntimeError(
            "training dependencies are missing; install transformers, peft, "
            "bitsandbytes, torch, and pillow"
        ) from exc

    set_training_seed(int(args.seed), torch)
    source_records = load_jsonl(train_jsonl)
    if args.max_train_samples is not None:
        source_records = source_records[:args.max_train_samples]
    records = rebalance_records_by_type(
        source_records,
        type_weights=type_weights,
        seed=int(args.augmentation_seed),
    )
    validation_records: list[dict[str, Any]] = []
    validation_path: Path | None = None
    if args.validation_jsonl:
        validation_path = Path(args.validation_jsonl).expanduser().resolve()
        if not validation_path.is_file():
            raise FileNotFoundError(f"validation jsonl not found: {validation_path}")
        validation_records = load_jsonl(validation_path)
        if args.max_dev_samples is not None:
            validation_records = validation_records[:args.max_dev_samples]
    processor = AutoProcessor.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        local_files_only=bool(args.local_files_only),
    )
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is not None:
        tokenizer.padding_side = "right"
    use_4bit = bool(args.use_4bit or args.precision == "4bit")
    compute_dtype = (
        torch.bfloat16 if args.compute_dtype == "bf16" else torch.float16
    )
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=use_4bit,
        load_in_8bit=not use_4bit,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=use_4bit,
        bnb_4bit_quant_type="nf4",
    )
    model = ModelClass.from_pretrained(
        args.base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
        local_files_only=bool(args.local_files_only),
        dtype=compute_dtype,
    )
    if args.init_only:
        return {
            "action": "init",
            "module": "visual_qa",
            "dataset": args.dataset,
            "loaded_records": len(source_records),
            "weighted_records": len(records),
            "validation_records": len(validation_records),
            "base_model": args.base_model,
            "processor_class": type(processor).__name__,
            "model_class": type(model).__name__,
            "model_loader": ModelClass.__name__,
            "seed": int(args.seed),
            "split_seed": int(args.split_seed),
            "augmentation_seed": int(args.augmentation_seed),
            "type_weights": type_weights,
        }
    model = prepare_model_for_kbit_training(model)
    target_modules = [
        name.strip()
        for name in args.lora_target_modules.split(",")
        if name.strip()
    ]
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    adapter_output = Path(args.output).expanduser().resolve()
    run_dir = Path(
        args.run_dir
        or adapter_output.parent / f"{adapter_output.name}_training"
    ).expanduser().resolve()
    checkpoints_dir = run_dir / "checkpoints"
    has_validation = bool(validation_records)
    training_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "lr_scheduler_type": "cosine",
        "max_steps": args.max_steps,
        "fp16": args.compute_dtype == "fp16",
        "bf16": args.compute_dtype == "bf16",
        "gradient_checkpointing": True,
        "optim": "paged_adamw_8bit",
        "remove_unused_columns": False,
        "report_to": [],
        "save_strategy": args.save_strategy,
        "save_total_limit": args.save_total_limit,
        "logging_steps": 10,
        "seed": int(args.seed),
        "data_seed": int(args.seed),
    }
    if args.save_strategy == "steps":
        training_kwargs["save_steps"] = args.save_steps
    if has_validation:
        if args.save_strategy == "epoch":
            training_kwargs.update({
                "eval_strategy": "epoch",
                "load_best_model_at_end": True,
                "metric_for_best_model": args.checkpoint_metric,
                "greater_is_better": not args.checkpoint_metric.endswith("loss"),
            })
        else:
            # Transformers requires matching save/eval schedules when loading
            # the best checkpoint.  Re-evaluating all 8,527 dev samples every
            # 500 optimizer steps would make recovery more expensive than a
            # fresh run, so evaluate the final resumed model once instead.
            training_kwargs["eval_strategy"] = "no"
    training_args = TrainingArguments(**training_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=VQAJsonlDataset(records),
        eval_dataset=(
            VQAJsonlDataset(validation_records)
            if validation_records
            else None
        ),
        data_collator=VQATrainingCollator(processor),
    )
    train_result = trainer.train(
        resume_from_checkpoint=args.resume_from_checkpoint or None
    )
    final_eval_metrics = (
        dict(trainer.evaluate())
        if has_validation and args.save_strategy == "steps"
        else {}
    )
    adapter_output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(adapter_output)
    processor.save_pretrained(adapter_output)
    summary = {
        "action": "train",
        "module": "visual_qa",
        "dataset": args.dataset,
        "git_revision": git_value("rev-parse", "HEAD"),
        "git_status": git_value("status", "--short"),
        "source_train_samples": len(source_records),
        "weighted_train_samples": len(records),
        "validation_samples": len(validation_records),
        "source_type_counts": question_type_counts(source_records),
        "weighted_type_counts": question_type_counts(records),
        "validation_type_counts": question_type_counts(validation_records),
        "adapter_output": str(adapter_output),
        "adapter_files_sha256": artifact_hashes(adapter_output),
        "run_dir": str(run_dir),
        "train_jsonl": str(train_jsonl),
        "train_jsonl_sha256": file_sha256(train_jsonl),
        "validation_jsonl": str(validation_path) if validation_path else None,
        "validation_jsonl_sha256": (
            file_sha256(validation_path) if validation_path else None
        ),
        "seed": int(args.seed),
        "split_seed": int(args.split_seed),
        "augmentation_seed": int(args.augmentation_seed),
        "augmentation_policy": "none",
        "type_weights": type_weights,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_metric": trainer.state.best_metric,
        "checkpoint_metric": args.checkpoint_metric,
        "checkpoint_strategy": args.save_strategy,
        "checkpoint_steps": args.save_steps if args.save_strategy == "steps" else None,
        "checkpoint_selection": (
            "final_adapter_after_step_checkpointing"
            if args.save_strategy == "steps"
            else "best_eval_checkpoint"
        ),
        "final_eval_metrics": final_eval_metrics,
        "train_metrics": dict(train_result.metrics),
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "training_config.json").write_text(
        json.dumps(vars(args), ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    (run_dir / "training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    return summary


def set_training_seed(seed: int, torch_module: Any) -> None:
    """Seed Python and torch independently from split/augmentation seeds."""
    random.seed(seed)
    torch_module.manual_seed(seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)


def artifact_hashes(root: Path) -> dict[str, str]:
    """Hash all files in one adapter directory for handoff evidence."""
    return {
        str(path.relative_to(root)).replace("\\", "/"): file_sha256(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def git_value(*args: str) -> str:
    """Return a read-only Git identity value, or an explicit unavailable marker."""
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"
    return result.stdout.strip()


if __name__ == "__main__":
    raise SystemExit(main())
