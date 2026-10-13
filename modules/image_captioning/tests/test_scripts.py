import json
from pathlib import Path

from modules.image_captioning.scripts import train as train_script
from modules.image_captioning.scripts.evaluate import main as evaluate_main


FIXTURES = Path(__file__).parent / "fixtures"


def copy_scene(target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes((FIXTURES / "scene.ppm").read_bytes())
    return target


def write_vrsbench_caption_fixture(data_root: Path) -> Path:
    image = copy_scene(data_root / "Images_train" / "Images_train" / "scene.ppm")
    (data_root / "VRSBench_train.json").write_text(
        json.dumps([
            {
                "id": "Final_Data/v1.2",
                "image": "scene.ppm",
                "conversations": [
                    {
                        "from": "human",
                        "value": "<image>\n[caption] describe this image",
                    },
                    {"from": "gpt", "value": "caption target"},
                    {
                        "from": "human",
                        "value": "<image>\n[refer] locate the road",
                    },
                    {"from": "gpt", "value": "{<1><1><2><2>}"},
                ],
            }
        ]),
        encoding="utf-8",
    )
    return image


def test_train_dry_run_reports_image_captioning_plan(capsys):
    code = train_script.main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "image_captioning"
    assert plan["training_method"] == "8-bit QLoRA"
    assert plan["dataset"] == "VRSBench"
    assert plan["init_only"] is False


def test_train_prepare_only_writes_vrsbench_caption_conversations(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image = write_vrsbench_caption_fixture(data_root)
    output = tmp_path / "prepared_train.jsonl"

    code = train_script.main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--prepared-output",
        str(output),
        "--language",
        "en",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["caption"] == "caption target"
    assert record["images"] == [str(image.resolve())]
    assert record["messages"][1]["content"] == "caption target"


def test_train_non_dry_run_calls_training_launcher(tmp_path, monkeypatch, capsys):
    data_root = tmp_path / "vrsbench"
    write_vrsbench_caption_fixture(data_root)
    output = tmp_path / "prepared_train.jsonl"
    calls = []

    def fake_run_qlora_training(args, train_jsonl):
        calls.append((args, train_jsonl))
        return {
            "action": "init",
            "module": "image_captioning",
            "loaded_records": 1,
            "train_jsonl": str(train_jsonl),
        }

    monkeypatch.setattr(train_script, "run_qlora_training", fake_run_qlora_training)

    code = train_script.main([
        "--data-root",
        str(data_root),
        "--prepared-output",
        str(output),
        "--init-only",
    ])

    assert code == 0
    assert len(calls) == 1
    result = json.loads(capsys.readouterr().out)
    assert result["action"] == "init"
    assert result["train_jsonl"] == str(output.resolve())


def test_evaluate_dry_run_reports_image_captioning_plan(capsys):
    code = evaluate_main(["--dry-run", "--dataset", "VRSBench"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "evaluate"
    assert plan["module"] == "image_captioning"
    assert plan["dataset"] == "VRSBench"
    assert plan["metrics"] == ["bleu_4", "meteor", "rouge_l", "cider"]


def test_evaluate_predictions_against_reference_jsonl(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    output = tmp_path / "metrics.json"
    predictions.write_text(
        json.dumps({"id": "sample", "caption": "new airport road"}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        json.dumps({
            "id": "sample",
            "references": ["new airport road", "airport service road"],
        }) + "\n",
        encoding="utf-8",
    )

    code = evaluate_main([
        "--predictions",
        str(predictions),
        "--references",
        str(references),
        "--output",
        str(output),
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["evaluated_samples"] == 1
    assert result["metrics"]["bleu_4"] == 1.0
    assert result["metrics"]["rouge_l"] == 1.0
    assert "chair" not in result["metrics"]
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_evaluate_accepts_utf8_bom_jsonl(tmp_path, capsys):
    predictions = tmp_path / "predictions_bom.jsonl"
    references = tmp_path / "references_bom.jsonl"
    predictions.write_text(
        json.dumps({"id": "sample", "caption": "new airport road"}) + "\n",
        encoding="utf-8-sig",
    )
    references.write_text(
        json.dumps({"id": "sample", "caption": "new airport road"}) + "\n",
        encoding="utf-8-sig",
    )

    code = evaluate_main([
        "--predictions",
        str(predictions),
        "--references",
        str(references),
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["evaluated_samples"] == 1
    assert result["metrics"]["bleu_4"] == 1.0


def test_evaluate_scores_non_exact_token_overlap(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(
        json.dumps({"id": "sample", "caption": "new airport road"}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        json.dumps({"id": "sample", "caption": "new airport service road"}) + "\n",
        encoding="utf-8",
    )

    code = evaluate_main([
        "--predictions",
        str(predictions),
        "--references",
        str(references),
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["meteor"] > 0
    assert result["metrics"]["rouge_l"] > 0
