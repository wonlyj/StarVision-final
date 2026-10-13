from modules.semantic_segmentation.scripts.evaluate import main as evaluate_main
from modules.semantic_segmentation.scripts.prepare_data import main as prepare_main
from modules.semantic_segmentation.scripts.train import main as train_main


def test_segmentation_script_dry_runs(capsys) -> None:
    assert prepare_main([
        "--processed-root", "processed",
        "--participant-labels-root", "labels",
        "--output-root", "prepared",
        "--dry-run",
    ]) == 0
    assert train_main(["--processed-root", "processed", "--prepared-root", "prepared", "--dry-run"]) == 0
    assert evaluate_main([
        "--processed-root", "processed",
        "--prepared-root", "prepared",
        "--manifest", "val.jsonl",
        "--encoder-checkpoint", "encoder.pth",
        "--checkpoint", "head.pth",
        "--dry-run",
    ]) == 0
    output = capsys.readouterr().out
    assert output.count('"module": "semantic_segmentation"') == 3
    assert output.count('"dry_run": true') == 3


def test_p0_prepare_dry_run_does_not_require_raw_participant_labels(capsys) -> None:
    assert prepare_main([
        "--processed-root", "datasets/POTSDAM",
        "--output-root", "outputs/data",
        "--pre-repaired",
        "--dry-run",
    ]) == 0
    output = capsys.readouterr().out
    assert '"pre_repaired": true' in output
    assert '"participant_labels_root": null' in output
