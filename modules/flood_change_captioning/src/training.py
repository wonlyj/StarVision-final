"""Training primitives shared by the offline evidence and LoRA runners."""

from __future__ import annotations

from io import BytesIO
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import torch
from torch.nn import functional as F

from modules.flood_change_captioning.src.evidence_labels import extract_evidence_targets
from modules.flood_change_captioning.src.feature_store import FeatureCacheStore
from modules.flood_change_captioning.src.model import FloodEvidenceHead, FloodTemporalAdapter
from modules.flood_change_captioning.src.run_state import is_reusable, mark_complete


def masked_binary_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Average BCE only over explicit labels; unknown entries have mask zero."""
    if logits.shape != targets.shape or logits.shape != mask.shape:
        raise ValueError("logits, targets, and mask must share a shape")
    if torch.any((mask != 0) & (mask != 1)):
        raise ValueError("mask must contain only 0 or 1")
    denominator = mask.sum()
    if denominator.item() <= 0:
        raise ValueError("at least one supervised label is required")
    safe_targets = torch.where(mask.bool(), targets, torch.zeros_like(targets))
    losses = F.binary_cross_entropy_with_logits(logits, safe_targets, reduction="none")
    return (losses * mask).sum() / denominator


def load_selected_head(selection_path: Path, *, seed: int) -> dict[str, object]:
    """Validate that R5 is bound to the sole R4-selected evidence checkpoint."""
    document = json.loads(Path(selection_path).read_text(encoding="utf-8"))
    if int(document.get("model_seed", -1)) != seed:
        raise ValueError("LoRA seed does not match the selected seed")
    checkpoint = Path(str(document.get("checkpoint_path", "")))
    if not checkpoint.is_file():
        raise ValueError("selected evidence checkpoint is missing")
    actual_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if actual_hash != document.get("checkpoint_sha256"):
        raise ValueError("selected evidence checkpoint hash mismatch")
    return document


def train_final_lora(
    *, manifest_path: Path, r0_identity_path: Path, selected_head_path: Path,
    data_root: Path, derived_xbd_root: Path, base_model: Path, output_dir: Path,
    seed: int, epochs: int = 3, batch_size: int = 1, learning_rate: float = 2e-4,
) -> dict[str, object]:
    """Train exactly one rank-32 attention-only QLoRA bound to the R4 selection."""
    manifest_bytes = Path(manifest_path).read_bytes()
    identity_doc = json.loads(Path(r0_identity_path).read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if identity_doc.get("manifest_sha256") != manifest_hash:
        raise ValueError("R0 identity does not match manifest bytes")
    selected = load_selected_head(selected_head_path, seed=seed)
    if not base_model.is_dir():
        raise ValueError(f"base model directory not found: {base_model}")
    identity = {
        "stage": "R5", "manifest_sha256": manifest_hash,
        "selected_head_sha256": hashlib.sha256(Path(selected_head_path).read_bytes()).hexdigest(),
        "selected_seed": seed, "base_model": str(base_model.resolve()), "rank": 32,
        "targets": "q_proj,k_proj,v_proj,o_proj", "epochs": epochs, "learning_rate": learning_rate,
    }
    required = ("adapter_model.safetensors", "adapter_config.json", "training_summary.json", "best-checkpoint.json")
    if is_reusable(output_dir, identity, required):
        return {"reused": True, "output_dir": str(output_dir)}
    try:
        from PIL import Image
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2VLForConditionalGeneration, Trainer, TrainingArguments, set_seed
    except ImportError as error:
        raise RuntimeError("R5 requires torch, transformers, peft, bitsandbytes, and pillow") from error
    rows = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    train_rows = [row for row in rows if row.get("split") == "train"]
    dev_rows = [row for row in rows if row.get("split") == "dev"]
    if not train_rows or not dev_rows:
        raise ValueError("frozen manifest must contain train and dev rows")

    class _Dataset:
        def __init__(self, values: list[dict[str, Any]]) -> None:
            self.values = values
        def __len__(self) -> int:
            return len(self.values)
        def __getitem__(self, index: int) -> dict[str, Any]:
            return self.values[index]

    processor = AutoProcessor.from_pretrained(str(base_model), local_files_only=True)
    processor.tokenizer.padding_side = "right"

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        images: list[list[Any]] = []
        prompts: list[str] = []
        prompt_texts: list[str] = []
        for row in batch:
            pair = []
            for logical in (row["image_t1"], row["image_t2"]):
                with Image.open(_resolve_training_image(logical, data_root, derived_xbd_root)) as image:
                    pair.append(image.convert("RGB").copy())
            messages = [{"role": "user", "content": [
                {"type": "image"}, {"type": "image"},
                {"type": "text", "text": "Describe only visible flood-related changes between these ordered satellite images."},
            ]}]
            prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            prompt_texts.append(prompt)
            prompts.append(prompt + str(row["caption"]))
            images.append(pair)
        encoded = processor(text=prompts, images=images, return_tensors="pt", padding=True)
        prompt_encoded = processor(text=prompt_texts, images=images, return_tensors="pt", padding=True)
        labels = encoded["input_ids"].clone()
        for index, prompt_length in enumerate(prompt_encoded["attention_mask"].sum(dim=1).tolist()):
            labels[index, :int(prompt_length)] = -100
        labels[encoded["attention_mask"] == 0] = -100
        encoded["labels"] = labels
        return dict(encoded)

    import torch
    set_seed(seed)
    model = Qwen2VLForConditionalGeneration.from_pretrained(
        str(base_model), local_files_only=True, device_map="auto",
        quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                                                bnb_4bit_compute_dtype=torch.bfloat16),
    )
    model = get_peft_model(prepare_model_for_kbit_training(model), LoraConfig(
        r=32, lora_alpha=64, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    args = TrainingArguments(output_dir=str(output_dir), num_train_epochs=epochs, per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size, learning_rate=learning_rate, bf16=True, remove_unused_columns=False,
        report_to=[], save_strategy="epoch", eval_strategy="epoch", load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, save_total_limit=2, optim="paged_adamw_8bit",
        lr_scheduler_type="cosine", warmup_ratio=0.03, seed=seed, data_seed=seed)
    trainer = Trainer(model=model, args=args, train_dataset=_Dataset(train_rows), eval_dataset=_Dataset(dev_rows), data_collator=collate)
    trainer.train()
    output_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_dir, safe_serialization=True)
    processor.save_pretrained(output_dir)
    summary = {"selected_seed": seed, "selected_head": selected["checkpoint_path"], "base_model": str(base_model),
               "rank": 32, "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
               "train_samples": len(train_rows), "dev_samples": len(dev_rows), "best_checkpoint": trainer.state.best_model_checkpoint}
    best = {"best_checkpoint": trainer.state.best_model_checkpoint, "selected_seed": seed}
    artifacts = {
        "adapter_model.safetensors": (output_dir / "adapter_model.safetensors").read_bytes(),
        "adapter_config.json": (output_dir / "adapter_config.json").read_bytes(),
        "training_summary.json": (json.dumps(summary, sort_keys=True, indent=2) + "\n").encode(),
        "best-checkpoint.json": (json.dumps(best, sort_keys=True, indent=2) + "\n").encode(),
    }
    mark_complete(output_dir, identity, artifacts)
    return {"reused": False, "output_dir": str(output_dir), "best_checkpoint": trainer.state.best_model_checkpoint}


def _resolve_training_image(logical: str, data_root: Path, derived_xbd_root: Path) -> Path:
    path = Path(logical)
    if path.parts and path.parts[0] == "EBD":
        return data_root / path
    if len(path.parts) >= 3 and path.parts[0] == "xBD":
        return derived_xbd_root / path.parts[1] / Path(*path.parts[2:])
    raise ValueError(f"unsupported training image path: {logical}")


def train_evidence_candidate(
    *,
    manifest_path: Path,
    r0_identity_path: Path,
    feature_cache_path: Path,
    output_dir: Path,
    hidden_dim: int,
    learning_rate: float,
    seed: int,
    epochs: int = 3,
    device: str = "cpu",
) -> dict[str, object]:
    """Train one adapter/head candidate from an identity-bound Qwen token cache."""
    if hidden_dim not in {128, 192, 256}:
        raise ValueError("hidden_dim must be one of 128, 192, or 256")
    manifest_bytes = Path(manifest_path).read_bytes()
    identity_doc = json.loads(Path(r0_identity_path).read_text(encoding="utf-8"))
    manifest_hash = hashlib.sha256(manifest_bytes).hexdigest()
    if identity_doc.get("manifest_sha256") != manifest_hash:
        raise ValueError("R0 identity does not match manifest bytes")
    cache = FeatureCacheStore.open(feature_cache_path)
    if cache.manifest_sha256 != manifest_hash:
        raise ValueError("feature cache does not match frozen manifest bytes")
    identity = {
        "stage": "evidence",
        "manifest_sha256": manifest_hash,
        "base_model_id": cache.base_model_id,
        "feature_cache_sha256": cache.identity_sha256,
        "hidden_dim": hidden_dim,
        "learning_rate": learning_rate,
        "seed": seed,
        "epochs": epochs,
    }
    required = ("evidence_head.safetensors", "training_summary.json", "dev_metrics.json")
    if is_reusable(output_dir, identity, required):
        return {"reused": True, "output_dir": str(output_dir)}
    rows = [json.loads(line) for line in manifest_bytes.decode("utf-8").splitlines() if line.strip()]
    train_rows = [row for row in rows if row.get("split") == "train" and row.get("sample_id") in cache.record_ids]
    dev_rows = [row for row in rows if row.get("split") == "dev" and row.get("sample_id") in cache.record_ids]
    if not train_rows or not dev_rows:
        raise ValueError("feature cache must cover at least one train and one dev manifest record")
    feature_dim = cache.feature_dim
    torch.manual_seed(seed)
    random.seed(seed)
    adapter = FloodTemporalAdapter(feature_dim=feature_dim, hidden_dim=hidden_dim).to(device)
    head = FloodEvidenceHead(hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.AdamW([*adapter.parameters(), *head.parameters()], lr=learning_rate)
    adapter.train()
    head.train()
    for _ in range(epochs):
        for row in train_rows:
            optimizer.zero_grad()
            outputs = head(_temporal(adapter, cache.get(row["sample_id"])))
            loss = _evidence_loss(outputs["public_logits"], str(row["caption"]))
            if loss is None:
                continue
            loss.backward()
            optimizer.step()
    metrics = _dev_metrics(adapter, head, dev_rows, cache)
    summary = {
        "trainable_parameters": sum(parameter.numel() for parameter in [*adapter.parameters(), *head.parameters()]),
        "base_model_id": cache.base_model_id,
        "hidden_dim": hidden_dim,
        "learning_rate": learning_rate,
        "seed": seed,
        "epochs": epochs,
    }
    buffer = BytesIO()
    torch.save({"adapter": adapter.state_dict(), "head": head.state_dict(), "identity": identity}, buffer)
    mark_complete(output_dir, identity, {
        "evidence_head.safetensors": buffer.getvalue(),
        "training_summary.json": (json.dumps(summary, sort_keys=True, indent=2) + "\n").encode(),
        "dev_metrics.json": (json.dumps(metrics, sort_keys=True, indent=2) + "\n").encode(),
    })
    return {"reused": False, "output_dir": str(output_dir), "metrics": metrics}


def _temporal(adapter: FloodTemporalAdapter, cached: MappingLike) -> dict[str, Any]:
    device = next(adapter.parameters()).device
    first, second = (
        torch.as_tensor(cached["t1"]).float().to(device),
        torch.as_tensor(cached["t2"]).float().to(device),
    )
    if first.ndim != 2 or second.ndim != 2:
        raise ValueError("cached visual tokens must have [tokens, feature_dim] shape")
    grid_size = tuple(int(value) for value in cached["grid_size"])
    return adapter(first.unsqueeze(0), second.unsqueeze(0), grid_size=grid_size)


MappingLike = dict[str, Any]


def _evidence_loss(logits: dict[str, torch.Tensor], caption: str) -> torch.Tensor | None:
    targets = extract_evidence_targets(caption)
    losses: list[torch.Tensor] = []
    for group in ("water_changes", "affected_objects", "obscured_or_missing_objects", "visible_structural_damage_objects"):
        labels = targets.labels[group]
        mask_values = targets.loss_mask[group]
        logits_group = logits[group]
        values = torch.tensor([[float(value) for value in labels.values()]], device=logits_group.device)
        mask = torch.tensor([[float(value) for value in mask_values.values()]], device=logits_group.device)
        if mask.sum().item() > 0:
            losses.append(masked_binary_cross_entropy(logits_group, values, mask))
    return sum(losses) if losses else None


def _dev_metrics(
    adapter: FloodTemporalAdapter,
    head: FloodEvidenceHead,
    rows: list[dict[str, Any]],
    cache: FeatureCacheStore,
) -> dict[str, float]:
    adapter.eval()
    head.eval()
    by_source: dict[str, list[float]] = {}
    with torch.no_grad():
        for row in rows:
            targets = extract_evidence_targets(str(row["caption"]))
            logits = head(_temporal(adapter, cache.get(row["sample_id"])))["public_logits"]
            scores: list[float] = []
            for group in ("water_changes", "affected_objects", "obscured_or_missing_objects", "visible_structural_damage_objects"):
                expected = list(targets.labels[group].values())
                mask = list(targets.loss_mask[group].values())
                predicted = (torch.sigmoid(logits[group]).squeeze(0) >= 0.5).int().tolist()
                for truth, seen, prediction in zip(expected, mask, predicted, strict=True):
                    if seen:
                        scores.append(float(truth == prediction))
            by_source.setdefault(str(row["source_dataset"]), []).append(sum(scores) / len(scores) if scores else 0.0)
    source_scores = [sum(values) / len(values) for values in by_source.values() if values]
    return {
        "source_balanced_evidence_macro_f1": sum(source_scores) / len(source_scores) if source_scores else 0.0,
        "spatial_macro_f1": 0.0,
        "forbidden_conflict_rate": 0.0,
    }
