import json

from scripts.evaluate import main as evaluate_main
from scripts.accept_module import main as accept_main
from scripts.run import main as run_main, parse_images
from scripts.train_module import main as train_main


def test_parse_images_supports_named_and_unnamed_paths():
    assert parse_images(["scene.png"]) == {"image": "scene.png"}
    assert parse_images([
        "image_t1=before.png",
        "image_t2=after.png",
    ]) == {
        "image_t1": "before.png",
        "image_t2": "after.png",
    }


def test_run_list_tools_discovers_integrated_mock_modules(capsys):
    code = run_main([
        "--list-tools",
        "--no-mllm",
        "--json",
        "--set",
        "modules.change_detection.mock_mode=true",
        "--set",
        "modules.change_captioning.mock_mode=true",
        "--set",
        "modules.image_captioning.enabled=false",
        "--set",
        "modules.visual_qa.enabled=false",
        "--set",
        "modules.visual_grounding.enabled=false",
        "--set",
        "modules.object_counting.enabled=false",
    ])

    assert code == 0
    assert set(json.loads(capsys.readouterr().out)) == {
        "change_detection",
        "change_captioning",
        "scene_classification",
        "semantic_segmentation",
    }


def test_training_dry_run_reports_dispatch_plan(capsys):
    code = train_main([
        "--module",
        "change_detection",
        "--dry-run",
        "--precision",
        "fp16",
    ])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["action"] == "train"
    assert plan["module"] == "change_detection"
    assert plan["arguments"] == ["--precision", "fp16"]


def test_evaluation_dry_run_supports_all_modules(capsys):
    code = evaluate_main([
        "--module",
        "all",
        "--dataset",
        "VRSBench",
        "--dry-run",
    ])

    assert code == 0
    plans = json.loads(capsys.readouterr().out)
    assert len(plans) == 8
    assert all(
        plan["arguments"][-2:] == ["--dataset", "VRSBench"]
        for plan in plans
    )


def test_evaluation_overlay_keeps_all_eight_modules(capsys):
    code = evaluate_main([
        "--module",
        "all",
        "--dataset",
        "all",
        "--config",
        "configs/scene-segmentation.yaml",
        "--dry-run",
    ])

    assert code == 0
    plans = json.loads(capsys.readouterr().out)
    assert len(plans) == 8
    assert {plan["module"] for plan in plans} >= {
        "scene_classification",
        "semantic_segmentation",
    }
    assert all(plan["arguments"][-2:] == ["--dataset", "all"] for plan in plans)


def test_implemented_module_script_requires_training_inputs(capsys):
    code = train_main(["--module", "change_detection"])

    assert code == 2
    assert "--data-root is required unless --train-jsonl is provided" in (
        capsys.readouterr().err
    )


def test_acceptance_cli_reports_integrated_module(capsys):
    code = accept_main([
        "--module",
        "change_detection",
        "--json",
        "--skip-script-dry-run",
    ])

    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "pass"
    assert report["reports"][0]["module"] == "change_detection"


def test_acceptance_mock_requires_smoke(capsys):
    code = accept_main([
        "--module",
        "change_detection",
        "--mock",
    ])

    assert code == 2
    assert "--mock requires --smoke" in capsys.readouterr().err


def test_acceptance_real_requires_input(capsys):
    code = accept_main([
        "--module",
        "change_detection",
        "--real",
    ])

    assert code == 2
    assert "--smoke/--real requires --input or --input-file" in (
        capsys.readouterr().err
    )
