from modules.scene_classification.scripts.evaluate import main as evaluate_main
from modules.scene_classification.scripts.prepare_data import main as prepare_main
from modules.scene_classification.scripts.train import main as train_main


def test_scene_script_dry_runs(capsys) -> None:
    assert prepare_main(["--data-root", "NWPU", "--output-dir", "manifests", "--dry-run"]) == 0
    assert train_main(["--data-root", "NWPU", "--output-dir", "outputs", "--dry-run"]) == 0
    assert evaluate_main([
        "--data-root", "NWPU",
        "--manifest", "val.jsonl",
        "--encoder-checkpoint", "encoder.pth",
        "--checkpoint", "head.pth",
        "--dry-run",
    ]) == 0
    output = capsys.readouterr().out
    assert output.count('"module": "scene_classification"') == 3
    assert output.count('"dry_run": true') == 3


def test_scene_training_dry_run_separates_split_and_training_seeds(capsys) -> None:
    assert train_main([
        "--data-root", "NWPU",
        "--output-dir", "outputs",
        "--seed", "17",
        "--split-seed", "3407",
        "--resume-from-checkpoint", "resume.pth",
        "--dry-run",
    ]) == 0
    output = capsys.readouterr().out
    assert '"seed": 17' in output
    assert '"split_seed": 3407' in output
    assert '"resume_from_checkpoint": "resume.pth"' in output
