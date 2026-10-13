from pathlib import Path

import torch
from PIL import Image

from modules.semantic_segmentation.src.data import ISPRS_PALETTE
from modules.semantic_segmentation.src.training import (
    build_loader,
    build_segmentation_model,
    run_segmentation_epoch,
)
from shared.eo_encoder import parameter_count


def test_segmentation_training_step_and_parameter_budget(tmp_path: Path) -> None:
    image_dir = tmp_path / "train" / "images_1024"
    mask_dir = tmp_path / "train" / "masks_1024"
    image_dir.mkdir(parents=True)
    mask_dir.mkdir(parents=True)
    rows = []
    for index in range(2):
        image_name = f"top_potsdam_4_10_RGB_{index}.tif"
        mask_name = f"top_potsdam_4_10_RGB_{index}.png"
        Image.new("RGB", (32, 32), color=(30 + index * 20, 50, 70)).save(image_dir / image_name)
        Image.new("RGB", (32, 32), color=ISPRS_PALETTE[index]).save(mask_dir / mask_name)
        rows.append({
            "image": f"train/images_1024/{image_name}",
            "mask": f"train/masks_1024/{mask_name}",
            "mask_source": "processed_original",
        })
    loader = build_loader(rows, tmp_path, tmp_path / "prepared", crop_size=32, batch_size=2, num_workers=0, augment=False, shuffle=False)
    model = build_segmentation_model(width=4, decoder_channels=8)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    train = run_segmentation_epoch(model, loader, device=torch.device("cpu"), optimizer=optimizer)
    val = run_segmentation_epoch(model, loader, device=torch.device("cpu"))

    assert train["images"] == val["images"] == 2
    assert 0 <= val["miou"] <= 1
    assert parameter_count(model) < 1_000_000
