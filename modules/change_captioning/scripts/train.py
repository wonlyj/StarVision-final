"""QLoRA training entry point for change captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import inspect
import json
import random
import sys

from modules.change_captioning.src.dataset import (
    prepare_caption_conversations,
    prepare_round2_split_files,
    write_jsonl,
)
from modules.change_captioning.src.utils import render_chat_text


def build_parser() -> argparse.ArgumentParser:
    """Build the change-captioning training parser."""
    parser = argparse.ArgumentParser(description="Train change-captioning LoRA")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="LEVIR-MCI")
    parser.add_argument("--data-root")
    parser.add_argument("--annotation-file")
    parser.add_argument("--train-jsonl")
    parser.add_argument("--eval-jsonl")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepare-round2", action="store_true")
    parser.add_argument("--prepared-output", default="outputs/change_captioning/train.jsonl")
    parser.add_argument("--fit-output")
    parser.add_argument("--dev-output")
    parser.add_argument("--dev-fraction", type=float, default=0.1)
    parser.add_argument("--language", default="zh", choices=["zh", "en"])
    parser.add_argument("--split-seed", type=int, default=20260710)
    parser.add_argument("--augmentation-seed", type=int, default=3407)
    parser.add_argument("--model-seed", type=int, default=42)
    parser.add_argument("--changed-pair-weight", type=float, default=1.0)
    parser.add_argument("--early-stopping-patience", type=int, default=1)
    parser.add_argument("--max-caption-tokens", type=int, default=150)
    parser.add_argument("--base-model", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--output", default="modules/change_captioning/weights/lora_adapter")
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
    parser.add_argument("--precision", default="8bit")
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument(
        "--checkpoint-save-steps",
        type=int,
        default=500,
        help="Save a complete Trainer checkpoint at this optimizer-step interval.",
    )
    parser.add_argument(
        "--checkpoint-save-total-limit",
        type=int,
        default=3,
        help="Maximum number of periodic/best Trainer checkpoints to retain.",
    )
    parser.add_argument("--resume-from-checkpoint")
    return parser


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the QLoRA training job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.checkpoint_save_steps <= 0:
        parser.error("--checkpoint-save-steps must be positive")
    if args.checkpoint_save_total_limit <= 0:
        parser.error("--checkpoint-save-total-limit must be positive")
    training_method = "4-bit QLoRA" if args.use_4bit else "8-bit QLoRA"
    plan = {
        "action": "train",
        "module": "change_captioning",
        "dataset": args.dataset,
        "training_method": training_method,
        "base_model": args.base_model,
        "adapter_output": args.output,
        "prepared_output": args.prepared_output,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": 0.05,
        "lora_target_modules": [
            name.strip()
            for name in args.lora_target_modules.split(",")
            if name.strip()
        ],
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "early_stopping_patience": args.early_stopping_patience,
        "precision": args.precision,
        "language": args.language,
        "changed_pair_weight": args.changed_pair_weight,
        "max_caption_tokens": args.max_caption_tokens,
        "checkpoint_save_steps": args.checkpoint_save_steps,
        "checkpoint_save_total_limit": args.checkpoint_save_total_limit,
        "resume_from_checkpoint": args.resume_from_checkpoint,
        "quantization": {
            "load_in_4bit": bool(args.use_4bit),
            "compute_dtype": args.precision,
            "quant_type": "nf4" if args.use_4bit else None,
            "double_quant": bool(args.use_4bit),
        },
        "optimizer": "paged_adamw_8bit",
        "scheduler": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.0,
        "seeds": {
            "split": args.split_seed,
            "augmentation": args.augmentation_seed,
            "model": args.model_seed,
        },
        "requires": [
            "LEVIR-MCI image pairs with five reference captions per pair",
            "Qwen2-VL-2B base model available on the AutoDL instance",
        ],
    }
    if args.data_root:
        plan["data_root"] = args.data_root
    if args.eval_jsonl:
        plan["eval_jsonl"] = args.eval_jsonl

    if args.dry_run:
        print_json(plan)
        return 0

    try:
        if args.prepare_round2:
            if not args.data_root:
                raise ValueError("--data-root is required with --prepare-round2")
            if not args.annotation_file:
                raise ValueError("--annotation-file is required with --prepare-round2")
            if not args.fit_output or not args.dev_output:
                raise ValueError(
                    "--fit-output and --dev-output are required with --prepare-round2"
                )
            summary = prepare_round2_split_files(
                args.data_root,
                args.annotation_file,
                args.fit_output,
                args.dev_output,
                split_seed=args.split_seed,
                dev_fraction=args.dev_fraction,
                language=args.language,
            )
            print_json({
                "action": "prepare-round2",
                "module": "change_captioning",
                **summary,
                "fit_output": str(Path(args.fit_output).expanduser().resolve()),
                "dev_output": str(Path(args.dev_output).expanduser().resolve()),
                "seeds": {
                    "split": args.split_seed,
                    "augmentation": args.augmentation_seed,
                },
            })
            return 0
        train_jsonl = prepare_training_file(args)
        if args.prepare_only:
            print_json({
                "action": "prepare",
                "module": "change_captioning",
                "dataset": args.dataset,
                "prepared_samples": count_jsonl(train_jsonl),
                "output": str(train_jsonl),
            })
            return 0

        result = run_qlora_training(args, train_jsonl)
        print_json(result)
        return 0
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        return 2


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
    records = prepare_caption_conversations(
        args.data_root,
        args.annotation_file,
        language=args.language,
        detailed=True,
    )
    write_jsonl(records, output)
    return output


def count_jsonl(path: Path) -> int:
    """Count non-empty JSONL rows."""
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load prepared training rows."""
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    if not rows:
        raise ValueError(f"empty training jsonl: {path}")
    return rows


class CaptionJsonlDataset:
    """Tiny torch Dataset wrapper around prepared caption conversations."""

    def __init__(self, records: list[dict[str, Any]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


def apply_changed_pair_weight(
    records: list[dict[str, Any]],
    changed_pair_weight: float,
    *,
    model_seed: int,
) -> list[dict[str, Any]]:
    """Deterministically oversample complete changed pairs for one epoch."""
    if not 1.0 <= changed_pair_weight <= 2.0:
        raise ValueError("changed_pair_weight must be in [1.0, 2.0]")
    if changed_pair_weight == 1.0:
        return list(records)
    changed_by_id: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        if record.get("changeflag") == 1:
            changed_by_id.setdefault(str(record.get("id", "")), []).append(record)
    pair_ids = sorted(pair_id for pair_id in changed_by_id if pair_id)
    if not pair_ids:
        raise ValueError("changed_pair_weight requires records with changeflag=1")
    extra_pair_count = round(len(pair_ids) * (changed_pair_weight - 1.0))
    selected_ids = set(random.Random(model_seed).sample(pair_ids, extra_pair_count))
    weighted = list(records)
    for pair_id in pair_ids:
        if pair_id in selected_ids:
            weighted.extend(changed_by_id[pair_id])
    return weighted


def build_training_argument_kwargs(
    args: argparse.Namespace,
    output_dir: Path,
    *,
    has_eval: bool,
) -> dict[str, Any]:
    """Build the deterministic TrainingArguments values for round two."""
    return {
        "output_dir": str(output_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "max_steps": args.max_steps,
        "fp16": args.precision == "fp16",
        "bf16": args.precision == "bf16",
        "remove_unused_columns": False,
        "report_to": [],
        "save_strategy": "epoch",
        "eval_strategy": "epoch" if has_eval else "no",
        "load_best_model_at_end": has_eval,
        "metric_for_best_model": "eval_loss" if has_eval else None,
        "greater_is_better": False if has_eval else None,
        "save_total_limit": args.checkpoint_save_total_limit,
        "logging_steps": 10,
        "seed": args.model_seed,
        "data_seed": args.model_seed,
        "optim": "paged_adamw_8bit",
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.03,
        "weight_decay": 0.0,
    }


class PeriodicCheckpointCallback:
    """Request complete Trainer checkpoints without changing epoch evaluation."""

    def __init__(self, save_steps: int) -> None:
        if save_steps <= 0:
            raise ValueError("save_steps must be positive")
        self.save_steps = save_steps

    def on_step_end(
        self,
        args: Any,
        state: Any,
        control: Any,
        **kwargs: Any,
    ) -> Any:
        """Ask Trainer to save at the configured optimizer-step boundary."""
        del args, kwargs
        if state.global_step > 0 and state.global_step % self.save_steps == 0:
            control.should_save = True
        return control

    def __getattr__(self, name: str) -> Any:
        """Provide no-op handlers for other Trainer callback events."""
        if not name.startswith("on_"):
            raise AttributeError(name)

        def passthrough(
            args: Any,
            state: Any,
            control: Any,
            **kwargs: Any,
        ) -> Any:
            del args, state, kwargs
            return control

        return passthrough


def validate_resume_checkpoint(
    checkpoint: str | Path,
    adapter_output: str | Path,
) -> Path:
    """Validate a complete Trainer checkpoint within the same adapter output."""
    output_dir = Path(adapter_output).expanduser().resolve()
    checkpoint_dir = Path(checkpoint).expanduser().resolve()
    try:
        checkpoint_dir.relative_to(output_dir)
    except ValueError as exc:
        raise ValueError(
            f"resume checkpoint is outside adapter output: {checkpoint_dir}"
        ) from exc
    if not checkpoint_dir.is_dir():
        raise ValueError(f"resume checkpoint directory is missing: {checkpoint_dir}")
    suffix = checkpoint_dir.name.removeprefix("checkpoint-")
    if not suffix.isdigit() or checkpoint_dir.name == suffix:
        raise ValueError(
            f"resume checkpoint is not a Trainer checkpoint: {checkpoint_dir}"
        )
    required = (
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
    )
    missing = [name for name in required if not (checkpoint_dir / name).is_file()]
    model_files = (
        "adapter_model.safetensors",
        "adapter_model.bin",
        "model.safetensors",
        "pytorch_model.bin",
    )
    if not any((checkpoint_dir / name).is_file() for name in model_files):
        missing.append("adapter/model weights")
    if missing:
        raise ValueError(
            "resume checkpoint lacks required state: " + ", ".join(missing)
        )
    return checkpoint_dir


def truncate_caption(tokenizer: Any, caption: str, max_tokens: int) -> str:
    """Truncate one target caption without truncating the visual prompt."""
    if max_tokens <= 0:
        raise ValueError("max_caption_tokens must be positive")
    token_ids = tokenizer.encode(caption, add_special_tokens=False)
    if len(token_ids) <= max_tokens:
        return caption
    return tokenizer.decode(
        token_ids[:max_tokens],
        skip_special_tokens=True,
    ).strip()


class CaptionTrainingCollator:
    """Build Qwen2-VL batches and mask prompt tokens from labels."""

    def __init__(self, processor: Any, max_caption_tokens: int = 150):
        self.processor = processor
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise ValueError("processor must expose a tokenizer for controlled padding")
        tokenizer.padding_side = "right"
        self.tokenizer = tokenizer
        self.max_caption_tokens = max_caption_tokens

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        import torch

        prompts = [feature["messages"][0]["content"] for feature in features]
        captions = [
            truncate_caption(
                self.tokenizer,
                feature["caption"],
                self.max_caption_tokens,
            )
            for feature in features
        ]
        image_batches = [load_images(feature["images"]) for feature in features]
        texts = [
            render_chat_text(
                self.processor,
                prompt=prompt,
                images=images,
                caption=caption,
                add_generation_prompt=False,
            )
            for prompt, images, caption in zip(prompts, image_batches, captions)
        ]
        prompt_texts = [
            render_chat_text(
                self.processor,
                prompt=prompt,
                images=images,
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
        prompt_lengths = prompt_encoded["attention_mask"].sum(dim=1).tolist()
        for row, prompt_length in enumerate(prompt_lengths):
            labels[row, : int(prompt_length)] = -100
        labels[encoded["attention_mask"] == 0] = -100
        encoded["labels"] = labels
        return dict(encoded)


def load_images(paths: list[str]) -> list[Any]:
    """Load a two-image sample for the processor."""
    from PIL import Image

    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB").copy())
    return images


def resolve_vision_text_model_class() -> Any:
    """Return the Qwen2-VL model class with transformers 5.x fallback."""
    try:
        from transformers import Qwen2VLForConditionalGeneration as model_class
    except ImportError:
        from transformers import AutoModelForImageTextToText as model_class
    return model_class


def build_quantization_config(
    args: argparse.Namespace,
    config_class: Any,
    torch_module: Any,
) -> Any:
    """Build k-bit loading config with an explicit compute dtype."""
    compute_dtype = {
        "bf16": torch_module.bfloat16,
        "fp16": torch_module.float16,
    }.get(args.precision, torch_module.float32)
    return config_class(
        load_in_4bit=bool(args.use_4bit),
        load_in_8bit=not bool(args.use_4bit),
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )


def run_qlora_training(args: argparse.Namespace, train_jsonl: Path) -> dict[str, Any]:
    """Run a real PEFT QLoRA training job on prepared conversations."""
    try:
        import torch

        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "training dependencies are missing; install transformers, peft, "
            "bitsandbytes, torch, and pillow"
        ) from exc

    records = load_jsonl(train_jsonl)
    eval_records = None
    if args.eval_jsonl:
        eval_path = Path(args.eval_jsonl).expanduser().resolve()
        if not eval_path.is_file():
            raise FileNotFoundError(f"eval jsonl not found: {eval_path}")
        eval_records = load_jsonl(eval_path)
    set_seed(args.model_seed)
    weighted_records = apply_changed_pair_weight(
        records,
        args.changed_pair_weight,
        model_seed=args.model_seed,
    )
    model_class = resolve_vision_text_model_class()
    processor = AutoProcessor.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )
    quantization_config = build_quantization_config(
        args,
        BitsAndBytesConfig,
        torch,
    )
    model = model_class.from_pretrained(
        args.base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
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
    output_dir = Path(args.output).expanduser().resolve()
    training_kwargs = build_training_argument_kwargs(
        args,
        output_dir,
        has_eval=eval_records is not None,
    )
    if "eval_strategy" not in inspect.signature(TrainingArguments).parameters:
        training_kwargs["evaluation_strategy"] = training_kwargs.pop("eval_strategy")
    training_args = TrainingArguments(**training_kwargs)
    callbacks = [PeriodicCheckpointCallback(args.checkpoint_save_steps)]
    if eval_records is not None and args.early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(
            early_stopping_patience=args.early_stopping_patience
        ))
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=CaptionJsonlDataset(weighted_records),
        eval_dataset=(
            CaptionJsonlDataset(eval_records)
            if eval_records is not None
            else None
        ),
        data_collator=CaptionTrainingCollator(
            processor,
            max_caption_tokens=args.max_caption_tokens,
        ),
        callbacks=callbacks,
    )
    resume_checkpoint = (
        validate_resume_checkpoint(args.resume_from_checkpoint, output_dir)
        if args.resume_from_checkpoint
        else None
    )
    trainer.train(
        resume_from_checkpoint=(
            str(resume_checkpoint) if resume_checkpoint is not None else None
        )
    )
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    return {
        "action": "train",
        "module": "change_captioning",
        "dataset": args.dataset,
        "trained_samples": len(records),
        "weighted_train_samples": len(weighted_records),
        "eval_samples": len(eval_records) if eval_records is not None else 0,
        "adapter_output": str(output_dir),
        "train_jsonl": str(train_jsonl),
        "best_model_checkpoint": trainer.state.best_model_checkpoint,
        "resumed_from_checkpoint": (
            str(resume_checkpoint) if resume_checkpoint is not None else None
        ),
        "seeds": {
            "split": args.split_seed,
            "augmentation": args.augmentation_seed,
            "model": args.model_seed,
        },
    }


if __name__ == "__main__":
    raise SystemExit(main())
