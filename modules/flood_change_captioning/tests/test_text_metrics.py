from modules.flood_change_captioning.src.text_metrics import compute_caption_metric_report


def test_caption_metrics_report_bleu_1_and_bleu_2_without_bleu_4():
    pairs = [
        {
            "sample_id": "ebd-1",
            "source_dataset": "EBD",
            "reference": "water expanded bridge",
            "prediction": "water expanded road",
        },
        {
            "sample_id": "xbd-1",
            "source_dataset": "xBD",
            "reference": "roads flooded",
            "prediction": "roads flooded",
        },
    ]

    report = compute_caption_metric_report(pairs)

    assert set(report["overall"]) == {"bleu_1", "bleu_2", "meteor", "rouge_l", "cider_d"}
    assert "bleu_4" not in report["overall"]
    assert report["by_source"]["EBD"]["sample_count"] == 1
    assert report["by_source"]["EBD"]["metrics"]["bleu_1"] == 0.666667
    assert report["by_source"]["EBD"]["metrics"]["bleu_2"] == 0.57735
    assert report["by_source"]["xBD"]["metrics"]["bleu_1"] == 1.0
    assert report["by_source"]["xBD"]["metrics"]["bleu_2"] == 1.0
