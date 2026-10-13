import json
from pathlib import Path

import pytest

from modules.change_captioning.src.dataset import (
    prepare_evaluation_pairs,
    prepare_round2_split_files,
)
from modules.change_captioning.scripts.train import (
    CaptionTrainingCollator,
    apply_changed_pair_weight,
    build_parser as build_train_parser,
    build_quantization_config,
    build_training_argument_kwargs,
    main as train_main,
    truncate_caption,
)
from modules.change_captioning.scripts import train as train_script
from modules.change_captioning.scripts.evaluate import (
    evaluate_prediction_file,
    generate_prediction_files,
    load_pair_manifest,
)


FIXTURES = Path(__file__).parent / "fixtures"


def _write_pair(root: Path, split: str, filename: str) -> None:
    for side, fixture in (("A", "before.ppm"), ("B", "after.ppm")):
        directory = root / "images" / split / side
        directory.mkdir(parents=True, exist_ok=True)
        (directory / filename).write_bytes((FIXTURES / fixture).read_bytes())


def _official_row(index: int, *, split: str, changeflag: int) -> dict:
    filename = f"{split}_{index:06d}.ppm"
    return {
        "filepath": split,
        "filename": filename,
        "imgid": index,
        "sentences": [
            {"raw": f"English reference {caption_index} for pair {index}."}
            for caption_index in range(5)
        ],
        "split": split,
        "changeflag": changeflag,
    }


def _write_official_dataset(root: Path) -> None:
    rows = []
    for index in range(1, 9):
        row = _official_row(index, split="train", changeflag=int(index > 4))
        _write_pair(root, "train", row["filename"])
        rows.append(row)
    for index, changeflag in ((9, 0), (10, 1)):
        row = _official_row(index, split="val", changeflag=changeflag)
        _write_pair(root, "val", row["filename"])
        rows.append(row)
    (root / "LevirCCcaptions.json").write_text(
        json.dumps({"images": rows}),
        encoding="utf-8",
    )


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def test_round2_split_is_pair_level_stratified_and_deterministic(tmp_path):
    data_root = tmp_path / "LEVIR-MCI-dataset"
    data_root.mkdir()
    _write_official_dataset(data_root)
    fit_path = tmp_path / "fit.jsonl"
    dev_path = tmp_path / "dev.jsonl"

    summary = prepare_round2_split_files(
        data_root,
        "LevirCCcaptions.json",
        fit_path,
        dev_path,
        split_seed=20260710,
        dev_fraction=0.25,
        language="en",
    )

    fit_rows = _read_jsonl(fit_path)
    dev_rows = _read_jsonl(dev_path)
    fit_ids = {row["id"] for row in fit_rows}
    dev_ids = {row["id"] for row in dev_rows}
    assert fit_ids.isdisjoint(dev_ids)
    assert len(fit_rows) == 30
    assert len(dev_rows) == 10
    assert {row["changeflag"] for row in dev_rows} == {0, 1}
    assert all(row["source_split"] == "train" for row in fit_rows + dev_rows)
    assert all("Describe" in row["messages"][0]["content"] for row in fit_rows)
    assert summary["pairs"] == {
        "fit": {"total": 6, "changed": 3, "no_change": 3},
        "dev": {"total": 2, "changed": 1, "no_change": 1},
    }

    second_fit = tmp_path / "fit-second.jsonl"
    second_dev = tmp_path / "dev-second.jsonl"
    prepare_round2_split_files(
        data_root,
        "LevirCCcaptions.json",
        second_fit,
        second_dev,
        split_seed=20260710,
        dev_fraction=0.25,
        language="en",
    )
    assert second_fit.read_bytes() == fit_path.read_bytes()
    assert second_dev.read_bytes() == dev_path.read_bytes()


def test_prepare_evaluation_pairs_preserves_references_and_changeflag(tmp_path):
    data_root = tmp_path / "LEVIR-MCI-dataset"
    data_root.mkdir()
    _write_official_dataset(data_root)

    pairs = prepare_evaluation_pairs(
        data_root,
        "LevirCCcaptions.json",
        split="val",
    )

    assert len(pairs) == 2
    assert {pair["changeflag"] for pair in pairs} == {0, 1}
    assert all(len(pair["references"]) == 5 for pair in pairs)
    assert all(Path(pair["image_t1"]).is_file() for pair in pairs)
    assert all(Path(pair["image_t2"]).is_file() for pair in pairs)


def test_round2_train_dry_run_records_controlled_parameters(capsys):
    code = train_main([
        "--dry-run",
        "--language", "en",
        "--split-seed", "20260710",
        "--augmentation-seed", "3407",
        "--model-seed", "42",
        "--changed-pair-weight", "1.5",
        "--eval-jsonl", "dev.jsonl",
        "--early-stopping-patience", "1",
        "--learning-rate", "0.0001",
        "--lora-alpha", "64",
        "--gradient-accumulation-steps", "4",
        "--max-caption-tokens", "150",
        "--use-4bit",
        "--precision", "bf16",
        "--lora-target-modules", "q_proj,k_proj,v_proj,o_proj",
    ])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["language"] == "en"
    assert plan["seeds"] == {
        "split": 20260710,
        "augmentation": 3407,
        "model": 42,
    }
    assert plan["changed_pair_weight"] == 1.5
    assert plan["learning_rate"] == 0.0001
    assert plan["lora_alpha"] == 64
    assert plan["gradient_accumulation_steps"] == 4
    assert plan["early_stopping_patience"] == 1
    assert plan["max_caption_tokens"] == 150
    assert plan["quantization"] == {
        "load_in_4bit": True,
        "compute_dtype": "bf16",
        "quant_type": "nf4",
        "double_quant": True,
    }
    assert plan["eval_jsonl"] == "dev.jsonl"
    assert plan["lora_target_modules"] == [
        "q_proj", "k_proj", "v_proj", "o_proj",
    ]


def test_prepare_round2_cli_writes_fit_and_dev_jsonl(tmp_path, capsys):
    data_root = tmp_path / "LEVIR-MCI-dataset"
    data_root.mkdir()
    _write_official_dataset(data_root)
    fit_path = tmp_path / "fit.jsonl"
    dev_path = tmp_path / "dev.jsonl"

    code = train_main([
        "--prepare-round2",
        "--data-root", str(data_root),
        "--annotation-file", "LevirCCcaptions.json",
        "--fit-output", str(fit_path),
        "--dev-output", str(dev_path),
        "--dev-fraction", "0.25",
        "--language", "en",
        "--split-seed", "20260710",
        "--augmentation-seed", "3407",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["action"] == "prepare-round2"
    assert summary["pairs"]["fit"]["total"] == 6
    assert summary["pairs"]["dev"]["total"] == 2
    assert summary["seeds"] == {"split": 20260710, "augmentation": 3407}
    assert fit_path.is_file()
    assert dev_path.is_file()


def test_changed_pair_weight_is_deterministic_and_pair_balanced():
    records = [
        {"id": f"changed-{index}", "changeflag": 1}
        for index in range(4)
    ] + [
        {"id": f"same-{index}", "changeflag": 0}
        for index in range(4)
    ]

    first = apply_changed_pair_weight(records, 1.5, model_seed=42)
    second = apply_changed_pair_weight(records, 1.5, model_seed=42)

    assert first == second
    assert len(first) == 10
    assert sum(row["changeflag"] == 1 for row in first) == 6
    assert sum(row["changeflag"] == 0 for row in first) == 4


def test_training_arguments_enable_dev_best_checkpoint_and_model_seed(tmp_path):
    parser = build_train_parser()
    args = parser.parse_args([
        "--model-seed", "73",
        "--early-stopping-patience", "1",
        "--precision", "bf16",
    ])

    kwargs = build_training_argument_kwargs(args, tmp_path, has_eval=True)

    assert kwargs["seed"] == 73
    assert kwargs["data_seed"] == 73
    assert kwargs["load_best_model_at_end"] is True
    assert kwargs["metric_for_best_model"] == "eval_loss"
    assert kwargs["greater_is_better"] is False
    assert kwargs["save_strategy"] == "epoch"
    assert kwargs["eval_strategy"] == "epoch"
    assert kwargs["save_total_limit"] == 3


def test_periodic_checkpoint_callback_requests_save_every_500_steps():
    parser = build_train_parser()
    args = parser.parse_args([])

    assert args.checkpoint_save_steps == 500
    assert args.checkpoint_save_total_limit == 3
    assert args.resume_from_checkpoint is None

    callback = train_script.PeriodicCheckpointCallback(
        args.checkpoint_save_steps
    )
    control = type("Control", (), {"should_save": False})()
    state = type("State", (), {"global_step": 499})()
    callback.on_step_end(None, state, control)
    assert control.should_save is False

    state.global_step = 500
    callback.on_step_end(None, state, control)
    assert control.should_save is True


def test_resume_checkpoint_must_be_complete_and_inside_adapter_output(tmp_path):
    adapter_output = tmp_path / "adapter"
    checkpoint = adapter_output / "checkpoint-500"
    checkpoint.mkdir(parents=True)
    for filename in (
        "trainer_state.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "adapter_model.safetensors",
    ):
        (checkpoint / filename).write_bytes(b"state")

    resolved = train_script.validate_resume_checkpoint(
        checkpoint,
        adapter_output,
    )

    assert resolved == checkpoint.resolve()

    (checkpoint / "scheduler.pt").unlink()
    with pytest.raises(ValueError, match="lacks required state"):
        train_script.validate_resume_checkpoint(checkpoint, adapter_output)

    outside = tmp_path / "checkpoint-1000"
    outside.mkdir()
    with pytest.raises(ValueError, match="outside adapter output"):
        train_script.validate_resume_checkpoint(outside, adapter_output)


def test_four_bit_quantization_uses_requested_bf16_compute_dtype():
    import torch
    from transformers import BitsAndBytesConfig

    args = build_train_parser().parse_args([
        "--use-4bit",
        "--precision", "bf16",
    ])

    config = build_quantization_config(args, BitsAndBytesConfig, torch)

    assert config.load_in_4bit is True
    assert config.load_in_8bit is False
    assert config.bnb_4bit_compute_dtype == torch.bfloat16
    assert config.bnb_4bit_quant_type == "nf4"
    assert config.bnb_4bit_use_double_quant is True


def test_caption_token_limit_is_explicit_and_deterministic():
    class Tokenizer:
        @staticmethod
        def encode(text, add_special_tokens):
            assert add_special_tokens is False
            return text.split()

        @staticmethod
        def decode(tokens, skip_special_tokens):
            assert skip_special_tokens is True
            return " ".join(tokens)

    assert truncate_caption(Tokenizer(), "one two three four", 3) == "one two three"
    assert truncate_caption(Tokenizer(), "one two", 3) == "one two"


def test_training_collator_masks_prompt_for_mixed_length_batch(monkeypatch):
    import torch

    class Tokenizer:
        padding_side = "left"

        @staticmethod
        def encode(text, add_special_tokens):
            return text.split()

        @staticmethod
        def decode(tokens, skip_special_tokens):
            return " ".join(tokens)

    class FakeProcessor:
        tokenizer = Tokenizer()

        def __call__(self, *, text, images, return_tensors, padding):
            rows = []
            for value in text:
                caption_length = int(value.rsplit(":", 1)[-1]) if ":" in value else 0
                rows.append([101, 102] + list(range(201, 201 + caption_length)))
            width = max(len(row) for row in rows)
            input_ids = []
            attention_mask = []
            for row in rows:
                pad = [0] * (width - len(row))
                if self.tokenizer.padding_side == "left":
                    input_ids.append(pad + row)
                    attention_mask.append([0] * len(pad) + [1] * len(row))
                else:
                    input_ids.append(row + pad)
                    attention_mask.append([1] * len(row) + [0] * len(pad))
            return {
                "input_ids": torch.tensor(input_ids),
                "attention_mask": torch.tensor(attention_mask),
            }

    monkeypatch.setattr(train_script, "load_images", lambda paths: [])
    monkeypatch.setattr(
        train_script,
        "render_chat_text",
        lambda processor, *, prompt, images, caption=None,
        add_generation_prompt: (
            f"prompt:{len(caption.split())}" if caption is not None else "prompt"
        ),
    )
    collator = CaptionTrainingCollator(FakeProcessor())

    batch = collator([
        {"messages": [{"content": "p"}], "caption": "short", "images": []},
        {
            "messages": [{"content": "p"}],
            "caption": "a longer caption",
            "images": [],
        },
    ])

    assert batch["labels"][0].tolist() == [-100, -100, 201, -100, -100]
    assert batch["labels"][1].tolist() == [-100, -100, 201, 202, 203]


def test_legacy_training_keeps_changed_weight_disabled_by_default():
    args = build_train_parser().parse_args([])

    assert args.changed_pair_weight == 1.0
    assert args.language == "zh"


def test_stratified_evaluation_requires_complete_reference_coverage(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(
        "\n".join([
            json.dumps({"id": "changed", "caption": "a building appeared"}),
            json.dumps({"id": "same", "caption": "no change"}),
        ]) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        "\n".join([
            json.dumps({
                "id": "changed",
                "references": ["a building appeared"],
                "changeflag": 1,
            }),
            json.dumps({
                "id": "same",
                "references": ["no change"],
                "changeflag": 0,
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    result = evaluate_prediction_file(
        predictions,
        references,
        require_complete=True,
        expected_samples=2,
    )

    assert result["coverage"] == {
        "predictions": 2,
        "references": 2,
        "matched": 2,
        "missing_prediction_ids": [],
        "unexpected_prediction_ids": [],
        "prediction_rows": {
            "raw_rows": 2,
            "valid_rows": 2,
            "unique_ids": 2,
            "duplicate_ids": 0,
            "invalid_rows": 0,
        },
        "reference_rows": {
            "raw_rows": 2,
            "valid_rows": 2,
            "unique_ids": 2,
            "duplicate_ids": 0,
            "invalid_rows": 0,
        },
        "timing_rows": {
            "raw_rows": 2,
            "valid_rows": 0,
            "invalid_or_missing_rows": 2,
        },
    }
    assert result["strata"]["changed"]["evaluated_samples"] == 1
    assert result["strata"]["no_change"]["evaluated_samples"] == 1
    assert result["strata"]["changed"]["metrics"]["bleu_4"] == 1.0
    assert result["classification"] == {
        "change_status_accuracy": 1.0,
        "changed_recall": 1.0,
        "no_change_accuracy": 1.0,
    }

    predictions.write_text(
        json.dumps({"id": "changed", "caption": "a building appeared"}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="incomplete prediction coverage"):
        evaluate_prediction_file(
            predictions,
            references,
            require_complete=True,
            expected_samples=2,
        )


@pytest.mark.parametrize(
    ("prediction_row", "message"),
    [
        ({"id": "", "caption": "a building appeared"}, "blank prediction id"),
        ({"id": "changed", "caption": ""}, "blank prediction caption"),
    ],
)
def test_evaluation_rejects_invalid_prediction_rows(
    tmp_path,
    prediction_row,
    message,
):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(json.dumps(prediction_row) + "\n", encoding="utf-8")
    references.write_text(json.dumps({
        "id": "changed",
        "references": ["a building appeared"],
        "changeflag": 1,
    }) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        evaluate_prediction_file(predictions, references)


def test_evaluation_rejects_blank_reference_and_non_object_jsonl(tmp_path):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(json.dumps({
        "id": "changed",
        "caption": "a building appeared",
    }) + "\n", encoding="utf-8")
    references.write_text(json.dumps({
        "id": "changed",
        "references": [""],
        "changeflag": 1,
    }) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="blank reference caption"):
        evaluate_prediction_file(predictions, references)

    predictions.write_text("[]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        evaluate_prediction_file(predictions, references)


def test_generate_prediction_files_preserves_pair_metadata(tmp_path):
    data_root = tmp_path / "LEVIR-MCI-dataset"
    data_root.mkdir()
    _write_official_dataset(data_root)
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"

    class FakeModule:
        def __init__(self, config):
            assert config["mock_mode"] is False
            assert config["language"] == "en"
            assert config["model_path"].endswith("base-model")

        def __call__(self, inputs):
            assert inputs["language"] == "en"
            return {
                "status": "success",
                "caption": "no change",
                "inference_time_ms": 12.5,
            }

    count = generate_prediction_files(
        data_root=data_root,
        annotation_file="LevirCCcaptions.json",
        split="val",
        manifest_path=None,
        predictions_path=predictions,
        references_path=references,
        adapter_path=tmp_path / "adapter",
        base_model=tmp_path / "base-model",
        language="en",
        device="cuda:0",
        precision="bf16",
        module_factory=FakeModule,
    )

    assert count == 2
    reference_rows = _read_jsonl(references)
    prediction_rows = _read_jsonl(predictions)
    assert {row["changeflag"] for row in reference_rows} == {0, 1}
    assert all(len(row["references"]) == 5 for row in reference_rows)
    assert all(row["inference_time_ms"] == 12.5 for row in prediction_rows)
    result = evaluate_prediction_file(
        predictions,
        references,
        require_complete=True,
        expected_samples=2,
    )
    assert result["performance"] == {
        "samples": 2,
        "mean_inference_ms": 12.5,
        "median_inference_ms": 12.5,
        "p95_inference_ms": 12.5,
        "throughput_samples_per_s": 80.0,
    }


def test_pair_manifest_collapses_five_caption_rows_per_pair(tmp_path):
    manifest = tmp_path / "dev.jsonl"
    rows = []
    for caption_index in range(5):
        rows.append({
            "id": "pair-1",
            "caption_index": caption_index,
            "caption": f"reference {caption_index}",
            "image_t1": "before.png",
            "image_t2": "after.png",
            "changeflag": 1,
            "source_split": "train",
        })
    manifest.write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n",
        encoding="utf-8",
    )

    pairs = load_pair_manifest(manifest)

    assert pairs == [{
        "id": "pair-1",
        "image_t1": "before.png",
        "image_t2": "after.png",
        "references": [f"reference {index}" for index in range(5)],
        "changeflag": 1,
        "source_split": "train",
    }]


def test_prediction_generation_rejects_test_manifest(tmp_path):
    manifest = tmp_path / "test.jsonl"
    manifest.write_text(json.dumps({
        "id": "sealed",
        "caption": "reference",
        "image_t1": "test/A/sealed.png",
        "image_t2": "test/B/sealed.png",
        "changeflag": 1,
        "source_split": "test",
    }) + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="must not read test"):
        generate_prediction_files(
            data_root=None,
            annotation_file="LevirCCcaptions.json",
            split="val",
            manifest_path=manifest,
            predictions_path=tmp_path / "predictions.jsonl",
            references_path=tmp_path / "references.jsonl",
            adapter_path=tmp_path / "adapter",
            base_model=tmp_path / "base-model",
            language="en",
            device="cuda:0",
            precision="bf16",
        )
