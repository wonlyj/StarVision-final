from pathlib import Path

import torch
from PIL import Image

from modules.scene_classification.src.training import (
    build_loader,
    build_scene_model,
    run_scene_epoch,
)
from shared.eo_encoder import parameter_count


def test_scene_training_step_and_parameter_budget(tmp_path: Path) -> None:
    rows = []
    for class_index, class_name in enumerate(("airport", "forest")):
        directory = tmp_path / class_name
        directory.mkdir()
        for index in range(2):
            path = directory / f"{index}.png"
            Image.new("RGB", (32, 32), color=(20 + class_index * 40, 30, 50)).save(path)
            rows.append({"image": path.relative_to(tmp_path).as_posix(), "class_index": class_index})
    loader = build_loader(rows, tmp_path, input_size=(32, 32), batch_size=2, num_workers=0, augment=False, shuffle=False)
    model = build_scene_model(num_classes=2, width=4)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    train = run_scene_epoch(model, loader, device=torch.device("cpu"), optimizer=optimizer)
    val = run_scene_epoch(model, loader, device=torch.device("cpu"))

    assert train["samples"] == val["samples"] == 4
    assert 0 <= val["accuracy"] <= 1
    assert parameter_count(model) < 1_000_000
