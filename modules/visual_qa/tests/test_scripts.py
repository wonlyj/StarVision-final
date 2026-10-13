import json
from pathlib import Path

from modules.visual_qa.scripts import evaluate as evaluate_script
from modules.visual_qa.scripts.evaluate import main as evaluate_main
from modules.visual_qa.scripts.train import main as train_main


FIXTURES = Path(__file__).parent / "fixtures"


def test_train_dry_run_reports_visual_qa_plan(capsys):
    code = train_main(["--dry-run"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "visual_qa"
    assert plan["training_method"] == "8-bit QLoRA"
    assert plan["dataset"] == "VRSBench"


def test_train_prepare_only_writes_vqa_conversations(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images"
    image_dir.mkdir(parents=True)
    scene = image_dir / "scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "annotations.json").write_text(
        json.dumps([
            {
                "id": "sample",
                "image": "Images/scene.png",
                "question": "How many ships are visible?",
                "answer": "2",
                "question_type": "quantity",
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared.jsonl"

    code = train_main([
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
    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert records[0]["answer"] == "2"
    assert records[0]["question_type"] == "quantity"
    assert "<image>" not in records[0]["messages"][0]["content"]
    assert records[0]["images"] == [str(scene.resolve())]


def test_train_prepare_only_accepts_vrsbench_train_conversations(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_train"
    image_dir.mkdir(parents=True)
    scene = image_dir / "scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "VRSBench_train.json").write_text(
        json.dumps([
            {
                "id": "sample",
                "image": "scene.png",
                "conversations": [
                    {
                        "from": "human",
                        "value": "<image>\n[caption] describe this image",
                    },
                    {"from": "gpt", "value": "caption target"},
                    {
                        "from": "human",
                        "value": (
                            "<image>\n[vqa] How many ships are visible? "
                            "A short answer to the question is"
                        ),
                    },
                    {"from": "gpt", "value": "2"},
                ],
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_train.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--annotation-file",
        "VRSBench_train.json",
        "--prepared-output",
        str(output),
        "--language",
        "en",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["answer"] == "2"
    assert record["question"] == "How many ships are visible?"
    assert record["question_type"] == "quantity"
    assert record["images"] == [str(scene.resolve())]


def test_train_prepare_only_accepts_vrsbench_eval_vqa_format(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_val"
    image_dir.mkdir(parents=True)
    scene = image_dir / "eval_scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "VRSBench_EVAL_vqa.json").write_text(
        json.dumps([
            {
                "image_id": "eval_scene.png",
                "question": "What color are the vehicles?",
                "ground_truth": "Yellow",
                "question_id": 7,
                "type": "object color",
            }
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_eval.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root",
        str(data_root),
        "--annotation-file",
        "VRSBench_EVAL_vqa.json",
        "--prepared-output",
        str(output),
        "--language",
        "en",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["answer"] == "Yellow"
    assert record["question_type"] == "color"
    assert record["images"] == [str(scene.resolve())]


def test_train_prepare_maps_object_quantity_to_canonical_quantity(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_val"
    image_dir.mkdir(parents=True)
    scene = image_dir / "eval_scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "VRSBench_EVAL_vqa.json").write_text(
        json.dumps([{
            "image_id": "eval_scene.png",
            "question": "How many ships are visible?",
            "ground_truth": "2",
            "question_id": 8,
            "type": "object quantity",
        }]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_eval.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root", str(data_root),
        "--annotation-file", "VRSBench_EVAL_vqa.json",
        "--prepared-output", str(output),
        "--language", "en",
    ])

    assert code == 0
    capsys.readouterr()
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["question_type"] == "quantity"
    assert record["raw_question_type"] == "object quantity"
    assert record["refusal_labeled"] is False


def test_train_prepare_uses_vrsbench_human_type_sidecar(tmp_path, capsys):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_train"
    annotation_dir = data_root / "Annotations_train"
    image_dir.mkdir(parents=True)
    annotation_dir.mkdir()
    scene = image_dir / "scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    question = "Could this open area support an airport?"
    (data_root / "VRSBench_train.json").write_text(
        json.dumps([{
            "id": "sample",
            "image": "scene.png",
            "conversations": [
                {"from": "human", "value": f"<image>\n[vqa] {question}"},
                {"from": "gpt", "value": "Yes, because it is flat and open."},
            ],
        }]),
        encoding="utf-8",
    )
    (annotation_dir / "scene.json").write_text(
        json.dumps({
            "image": "scene.png",
            "qa_pairs": [{
                "ques_id": 1,
                "question": question,
                "type": "reasoning",
                "answer": "Yes, because it is flat and open.",
            }],
        }),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_train.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root", str(data_root),
        "--annotation-file", "VRSBench_train.json",
        "--prepared-output", str(output),
        "--language", "en",
    ])

    assert code == 0
    capsys.readouterr()
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["question_type"] == "reasoning"
    assert record["raw_question_type"] == "reasoning"


def test_train_prepare_reads_nested_vrsbench_human_type_sidecar(tmp_path, capsys):
    """The released VRSBench archive nests its human QA annotations once."""
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_train" / "Images_train"
    annotation_dir = data_root / "Annotations_train" / "Annotations_train"
    image_dir.mkdir(parents=True)
    annotation_dir.mkdir(parents=True)
    scene = image_dir / "scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    question = "Could this open area support an airport?"
    (data_root / "VRSBench_train.json").write_text(
        json.dumps([{
            "id": "Final_Data/v1.2",
            "image": "Images_train/Images_train/scene.png",
            "conversations": [
                {"from": "human", "value": f"<image>\n[vqa] {question}"},
                {"from": "gpt", "value": "Yes, because it is flat and open."},
            ],
        }]),
        encoding="utf-8",
    )
    (annotation_dir / "scene.json").write_text(
        json.dumps({
            "image": "scene.png",
            "qa_pairs": [{
                "question": question,
                "type": "reasoning",
            }],
        }),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_train.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root", str(data_root),
        "--annotation-file", "VRSBench_train.json",
        "--prepared-output", str(output),
        "--language", "en",
    ])

    assert code == 0
    capsys.readouterr()
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["question_type"] == "reasoning"
    assert record["raw_question_type"] == "reasoning"


def test_train_prepare_assigns_unique_ids_when_vrsbench_source_id_repeats(
    tmp_path,
    capsys,
):
    data_root = tmp_path / "vrsbench"
    image_dir = data_root / "Images_train"
    image_dir.mkdir(parents=True)
    for image_name in ("one.png", "two.png"):
        (image_dir / image_name).write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "VRSBench_train.json").write_text(
        json.dumps([
            {
                "id": "Final_Data/v1.2",
                "image": f"Images_train/{image_name}",
                "conversations": [
                    {"from": "human", "value": "<image>\n[vqa] What is visible?"},
                    {"from": "gpt", "value": "A ship."},
                ],
            }
            for image_name in ("one.png", "two.png")
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "prepared_train.jsonl"

    code = train_main([
        "--prepare-only",
        "--data-root", str(data_root),
        "--annotation-file", "VRSBench_train.json",
        "--prepared-output", str(output),
        "--language", "en",
    ])

    assert code == 0
    capsys.readouterr()
    records = [
        json.loads(line)
        for line in output.read_text(encoding="utf-8").splitlines()
    ]
    assert len(records) == 2
    assert len({record["id"] for record in records}) == 2


def test_train_prepare_filters_and_converts_mme_remote_sensing(tmp_path, capsys):
    data_root = tmp_path / "mme"
    image_dir = data_root / "remote_sensing"
    image_dir.mkdir(parents=True)
    scene = image_dir / "scene.png"
    scene.write_bytes((FIXTURES / "scene.png").read_bytes())
    (data_root / "MME_RealWorld.json").write_text(
        json.dumps([
            {
                "Question_id": "remote/count/1",
                "Image": "remote_sensing/scene.png",
                "Text": "How many ships are visible?",
                "Answer choices": ["(A) One", "(B) Two", "(E) None apply"],
                "Ground truth": "B",
                "Category": "count",
                "Subtask": "Remote Sensing",
            },
            {
                "Question_id": "other/1",
                "Image": "remote_sensing/scene.png",
                "Text": "Unrelated question",
                "Answer choices": ["(A) One"],
                "Ground truth": "A",
                "Category": "count",
                "Subtask": "Monitoring",
            },
        ]),
        encoding="utf-8",
    )
    output = tmp_path / "mme.jsonl"

    code = train_main([
        "--prepare-only",
        "--dataset", "MME-RealWorld",
        "--data-root", str(data_root),
        "--annotation-file", "MME_RealWorld.json",
        "--prepared-output", str(output),
        "--language", "en",
    ])

    assert code == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["prepared_samples"] == 1
    record = json.loads(output.read_text(encoding="utf-8").strip())
    assert record["id"] == "remote/count/1"
    assert record["question_type"] == "quantity"
    assert record["answer"] == "Two"
    assert "(A) One" in record["question"]
    assert record["refusal_labeled"] is True


def test_evaluate_dry_run_reports_visual_qa_plan(capsys):
    code = evaluate_main(["--dry-run", "--dataset", "VRSBench"])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "evaluate"
    assert plan["module"] == "visual_qa"
    assert plan["dataset"] == "VRSBench"
    assert plan["metrics"] == [
        "accuracy",
        "accuracy_by_type",
        "equivalent_accuracy",
        "equivalent_accuracy_by_type",
        "sample_count_by_type",
        "prediction_coverage",
        "refusal_accuracy",
    ]


def test_evaluate_predictions_against_reference_jsonl(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    output = tmp_path / "metrics.json"
    predictions.write_text(
        json.dumps({"id": "sample", "answer": "2", "refusal": False}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        json.dumps({
            "id": "sample",
            "question": "How many ships are visible?",
            "answer": "2",
            "question_type": "quantity",
            "refusal": False,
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
    assert result["metrics"]["accuracy"] == 1.0
    assert result["metrics"]["accuracy_by_type"]["quantity"] == 1.0
    assert result["metrics"]["refusal_accuracy"] == 1.0
    assert json.loads(output.read_text(encoding="utf-8")) == result


def test_evaluate_reports_conservative_equivalence_and_unknown_refusal(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(
        "\n".join([
            json.dumps({"id": "plane", "answer": "airplane"}),
            json.dumps({"id": "tank", "answer": "storage-tank"}),
        ]) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        "\n".join([
            json.dumps({
                "id": "plane",
                "question": "What is visible?",
                "answer": "plane",
                "question_type": "object category",
            }),
            json.dumps({
                "id": "tank",
                "question": "What is visible?",
                "answer": "storagetank",
                "question_type": "object category",
            }),
        ]) + "\n",
        encoding="utf-8",
    )

    code = evaluate_main([
        "--predictions", str(predictions),
        "--references", str(references),
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    metrics = result["metrics"]
    assert metrics["accuracy"] == 0.0
    assert metrics["equivalent_accuracy"] == 1.0
    assert metrics["sample_count_by_type"] == {"object_category": 2}
    assert metrics["refusal_accuracy"] is None
    assert metrics["refusal_status"].startswith("not_computable")


def test_evaluate_ignores_synthetic_negative_refusal_values(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(
        json.dumps({"id": "one", "answer": "yes", "refusal": False}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        json.dumps({
            "id": "one",
            "answer": "yes",
            "refusal": False,
            "refusal_labeled": False,
        }) + "\n",
        encoding="utf-8",
    )

    code = evaluate_main([
        "--predictions", str(predictions),
        "--references", str(references),
    ])

    assert code == 0
    metrics = json.loads(capsys.readouterr().out)["metrics"]
    assert metrics["refusal_accuracy"] is None


def test_evaluate_require_complete_rejects_missing_prediction_ids(
    tmp_path,
    capsys,
):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(
        json.dumps({"id": "one", "answer": "yes"}) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        "\n".join([
            json.dumps({"id": "one", "answer": "yes"}),
            json.dumps({"id": "two", "answer": "no"}),
        ]) + "\n",
        encoding="utf-8",
    )

    code = evaluate_main([
        "--predictions", str(predictions),
        "--references", str(references),
        "--require-complete",
    ])

    assert code == 2
    assert "prediction/reference id mismatch" in capsys.readouterr().err


def test_evaluate_rejects_duplicate_reference_or_prediction_ids(tmp_path, capsys):
    predictions = tmp_path / "predictions.jsonl"
    references = tmp_path / "references.jsonl"
    predictions.write_text(
        "\n".join([
            json.dumps({"id": "duplicate", "answer": "yes"}),
            json.dumps({"id": "duplicate", "answer": "no"}),
        ]) + "\n",
        encoding="utf-8",
    )
    references.write_text(
        "\n".join([
            json.dumps({"id": "duplicate", "answer": "yes"}),
            json.dumps({"id": "duplicate", "answer": "no"}),
        ]) + "\n",
        encoding="utf-8",
    )

    code = evaluate_main([
        "--predictions", str(predictions),
        "--references", str(references),
        "--require-complete",
    ])

    assert code == 2
    assert "duplicate sample id" in capsys.readouterr().err


def test_evaluate_can_generate_predictions_with_canonical_types(
    tmp_path,
    capsys,
    monkeypatch,
):
    references = tmp_path / "references.jsonl"
    predictions = tmp_path / "predictions.jsonl"
    references.write_text(
        "\n".join([
            json.dumps({
                "id": "direction-1",
                "image": str(FIXTURES / "scene.png"),
                "question": "Which direction is the ship heading?",
                "answer": "north",
                "question_type": "object direction",
            }),
            json.dumps({
                "id": "scene-2",
                "image": str(FIXTURES / "scene.png"),
                "question": "Describe this image.",
                "answer": "scene",
            }),
        ]) + "\n",
        encoding="utf-8",
    )
    calls = []

    class FakeModule:
        def __init__(self, config):
            calls.append({"config": config})

        def __call__(self, inputs):
            calls.append({"inputs": inputs})
            answer = "north" if "question_type" in inputs else "scene"
            return {
                "status": "success",
                "answer": answer,
                "question_type": inputs.get("question_type", "scene"),
                "confidence": 0.8,
                "refusal": False,
                "inference_time_ms": 1.0,
            }

    monkeypatch.setattr(evaluate_script, "VisualQAModule", FakeModule)
    monkeypatch.setattr(evaluate_script, "clear_shared_mllm_runtimes", lambda: None)

    code = evaluate_main([
        "--generate",
        "--references", str(references),
        "--predictions", str(predictions),
        "--adapter-path", "modules/visual_qa/weights/lora_adapter",
        "--base-model", "fake-base",
        "--device", "cpu",
        "--precision", "fp32",
        "--local-files-only",
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["accuracy"] == 1.0
    assert calls[0]["config"]["adapter_path"] == str(
        (Path(__file__).resolve().parents[3]
         / "modules/visual_qa/weights/lora_adapter").resolve()
    )
    assert calls[1]["inputs"]["question_type"] == "direction"
    assert "question_type" not in calls[2]["inputs"]
    rows = [
        json.loads(line)
        for line in predictions.read_text(encoding="utf-8").splitlines()
    ]
    assert rows[0]["id"] == "direction-1"
    assert rows[0]["answer"] == "north"
