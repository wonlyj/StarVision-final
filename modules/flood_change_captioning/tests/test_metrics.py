from modules.flood_change_captioning.src.metrics import active_label_macro_f1


def test_macro_f1_excludes_label_without_truth_or_prediction_support():
    metrics = active_label_macro_f1(
        {"expanded_water": [1, 0], "new_water": [0, 0]},
        {"expanded_water": [1, 0], "new_water": [0, 0]},
    )

    assert metrics["macro_f1"] == 1.0
    assert metrics["support"]["new_water"] == 0
    assert metrics["active_labels"] == ["expanded_water"]
