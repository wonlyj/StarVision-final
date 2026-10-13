"""QLoRA training entry point for image captioning."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence
import argparse
import json
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.image_captioning.src.data import (
    prepare_caption_conversations,
    write_jsonl,
)
from modules.image_captioning.src.utils import render_chat_text


def build_parser() -> argparse.ArgumentParser:
    """Build the image-captioning training parser."""
    parser = argparse.ArgumentParser(description="Train image-captioning LoRA")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", default="VRSBench")
    parser.add_argument("--data-root", default="datasets/VRSBench")
    parser.add_argument("--annotation-file")
    parser.add_argument("--train-jsonl")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--prepared-output", default="outputs/image_captioning/train.jsonl")
    parser.add_argument("--base-model", default="models/Qwen2-VL-2B-Instruct")
    parser.add_argument("--output", default="modules/image_captioning/weights/lora_adapter")
    parser.add_argument("--language", default="en", choices=["zh", "en"])
    parser.add_argument(
        "--style",
        default="detailed",
        choices=["detailed", "concise", "bullet_points"],
    )
    parser.add_argument("--lora-r", type=int, default=64)
    parser.add_argument("--lora-alpha", type=int, default=128)
    parser.add_argument(
        "--lora-target-modules",
        default="q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj",
    )
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--precision", default="8bit")
    parser.add_argument("--use-4bit", action="store_true")
    parser.add_argument(
        "--init-only",
        action="store_true",
        help="Load processor and base model, then exit before training.",
    )
    return parser


def print_json(payload: dict[str, Any]) -> None:
    """Print terminal-safe JSON for GBK Windows shells."""
    print(json.dumps(payload, ensure_ascii=True, indent=2))


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run or describe the image-captioning training job."""
    parser = build_parser()
    args = parser.parse_args(argv)
    training_method = "4-bit QLoRA" if args.use_4bit else "8-bit QLoRA"
    plan = {
        "action": "train",
        "module": "image_captioning",
        "dataset": args.dataset,
        "training_method": training_method,
        "base_model": args.base_model,
        "data_root": args.data_root,
        "adapter_output": args.output,
        "prepared_output": args.prepared_output,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "precision": args.precision,
        "init_only": bool(args.init_only),
        "requires": [
            "VRSBench caption records with local image files",
            "Qwen2-VL-2B base model available on the AutoDL instance",
            "transformers, peft, bitsandbytes, torch, and pillow",
        ],
    }
    if args.dry_run:
        print_json(plan)
        return 0

    try:
        train_jsonl = prepare_training_file(args)
        if args.prepare_only:
            print_json({
                "action": "prepare",
                "module": "image_captioning",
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
        style=args.style,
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


class CaptionJsonlDataset:
    """Tiny torch Dataset wrapper around prepared caption conversations."""

    def __init__(self, records: list[dict[str, Any]]):
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        return self.records[index]


class CaptionTrainingCollator:
    """Build Qwen2-VL batches and mask prompt tokens from labels."""

    def __init__(self, processor: Any):
        self.processor = processor

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, Any]:
        prompts = [feature["messages"][0]["content"] for feature in features]
        captions = [feature["caption"] for feature in features]
        image_batches = [load_images(feature["images"]) for feature in features]
        texts = [
            render_chat_text(
                self.processor,
                prompt=prompt,
                image=images[0],
                caption=caption,
                add_generation_prompt=False,
            )
            for prompt, images, caption in zip(prompts, image_batches, captions)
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
        prompt_lengths = prompt_encoded["attention_mask"].sum(dim=1).tolist()
        for row, prompt_length in enumerate(prompt_lengths):
            labels[row, : int(prompt_length)] = -100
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


def run_qlora_training(args: argparse.Namespace, train_jsonl: Path) -> dict[str, Any]:
    """Run a real PEFT QLoRA training job on prepared conversations."""
    try:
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

    records = load_jsonl(train_jsonl)
    processor = AutoProcessor.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=bool(args.use_4bit),
        load_in_8bit=not bool(args.use_4bit),
    )
    model = ModelClass.from_pretrained(
        args.base_model,
        quantization_config=quantization_config,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.init_only:
        return {
            "action": "init",
            "module": "image_captioning",
            "dataset": args.dataset,
            "loaded_records": len(records),
            "base_model": args.base_model,
            "processor_class": type(processor).__name__,
            "model_class": type(model).__name__,
            "model_loader": ModelClass.__name__,
            "train_jsonl": str(train_jsonl),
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
    output_dir = Path(args.output).expanduser().resolve()
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        fp16=args.precision == "fp16",
        bf16=args.precision == "bf16",
        remove_unused_columns=False,
        report_to=[],
        save_strategy="epoch",
        logging_steps=10,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=CaptionJsonlDataset(records),
        data_collator=CaptionTrainingCollator(processor),
    )
    trainer.train()
    model.save_pretrained(output_dir)
    processor.save_pretrained(output_dir)
    return {
        "action": "train",
        "module": "image_captioning",
        "dataset": args.dataset,
        "trained_samples": len(records),
        "adapter_output": str(output_dir),
        "train_jsonl": str(train_jsonl),
    }


if __name__ == "__main__":
    raise SystemExit(main())
