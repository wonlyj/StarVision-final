"""Shared browser visualization behavior."""

import base64
import io
from pathlib import Path

from PIL import Image

from shared.visualization import render_bounding_boxes_png_base64


def test_oriented_box_uses_angle_when_rendering(tmp_path: Path) -> None:
    source = tmp_path / "source.png"
    Image.new("RGB", (100, 100), color=(0, 0, 0)).save(source)

    horizontal = render_bounding_boxes_png_base64(
        str(source),
        [[0.25, 0.40, 0.75, 0.60]],
    )
    oriented = render_bounding_boxes_png_base64(
        str(source),
        [[0.25, 0.40, 0.75, 0.60]],
        angles=[45.0],
    )
    horizontal_image = Image.open(io.BytesIO(base64.b64decode(horizontal)))
    oriented_image = Image.open(io.BytesIO(base64.b64decode(oriented)))

    assert horizontal_image.getpixel((25, 40)) == (0, 255, 255)
    assert oriented_image.tobytes() != horizontal_image.tobytes()
