import torch

from shared.eo_encoder import SegFormerEOEncoder, parameter_count


def test_segformer_b0_mainline_has_four_scales_and_lightweight_budget() -> None:
    encoder = SegFormerEOEncoder()
    encoder.eval()
    with torch.inference_mode():
        features = encoder(torch.randn(1, 3, 64, 64))

    assert [feature.shape[1] for feature in features] == [32, 64, 160, 256]
    assert [feature.shape[-1] for feature in features] == [16, 8, 4, 2]
    assert 3_000_000 < parameter_count(encoder) < 5_000_000
