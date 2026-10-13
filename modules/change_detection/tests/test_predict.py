import json
from pathlib import Path

from modules.change_detection.scripts.evaluate import evaluate_mask_files
from modules.change_detection.scripts.predict import main as predict_main
from modules.change_detection.scripts.train import main as train_main


FIXTURES = Path(__file__).parent / "fixtures"
MASK_PGM = b"P2\n2 2\n255\n0 255\n0 255\n"


def test_checkpoint_prediction_writes_complete_mask_manifest(tmp_path, capsys):
    before = tmp_path / "before.ppm"
    after = tmp_path / "after.ppm"
    mask = tmp_path / "mask.pgm"
    before.write_bytes((FIXTURES / "before.ppm").read_bytes())
    after.write_bytes((FIXTURES / "after.ppm").read_bytes())
    mask.write_bytes(MASK_PGM)
    manifest = tmp_path / "data.jsonl"
    manifest.write_text(
        json.dumps({
            "id": "sample",
            "image_t1": str(before),
            "image_t2": str(after),
            "mask": str(mask),
        }) + "\n",
        encoding="utf-8",
    )
    checkpoint = tmp_path / "model.pth"
    assert train_main([
        "--train-jsonl", str(manifest),
        "--output", str(checkpoint),
        "--epochs", "1",
        "--max-steps", "1",
        "--batch-size", "1",
        "--input-size", "2,2",
        "--device", "cpu",
        "--precision", "fp32",
    ]) == 0
    capsys.readouterr()
    predictions = tmp_path / "predictions.jsonl"
    masks_dir = tmp_path / "predicted_masks"

    code = predict_main([
        "--input-jsonl", str(manifest),
        "--checkpoint", str(checkpoint),
        "--output-jsonl", str(predictions),
        "--masks-dir", str(masks_dir),
        "--input-size", "2,2",
        "--device", "cpu",
    ])

    assert code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["predicted_samples"] == 1
    prediction_row = json.loads(predictions.read_text(encoding="utf-8").strip())
    assert prediction_row["id"] == "sample"
    assert Path(prediction_row["mask"]).is_file()
    metrics = evaluate_mask_files(predictions, manifest)
    assert metrics["evaluated_samples"] == 1
