"""Exercise crop perturbations at the real predictor call site."""
from pathlib import Path

from PIL import Image

from competition_api.model import StarVisionPredictor
from competition_api.stability import aligned_window, stable_refinement, supported_candidate
from competition_api.focus import accept_local_recovery


def test_one_pixel_coarse_jitter_does_not_change_local_crop(tmp_path):
    path = tmp_path / 'source.png'
    Image.new('RGB', (6000, 5000), 'gray').save(path)

    def replay(delta):
        class Grounder:
            text_vocabulary = None

            def _active_model_config(self):
                return {'max_text_tokens': 32}

            def preprocess(self, values):
                with Image.open(values['image']) as im:
                    size = im.size
                return {**values, 'original_size': size}

            def infer(self, values):
                if Path(values['image']).stem == 'whole':
                    return {'bbox': [.1 + delta / 6000, .65, .3 + delta / 6000, .8], 'iou_confidence': .6}
                return {'bbox': [.1, .1, .8, .8], 'iou_confidence': .2}

        predictor = StarVisionPredictor.__new__(StarVisionPredictor)
        predictor.grounder = Grounder()
        predictor._ground(path, 'The lawn in the bottom left of the image.')
        return next(v for v in predictor._grounding_diagnostic['views'] if v['view'] == 'area_context_aligned16')

    first, second = replay(0), replay(1)
    assert first['window'] == second['window']
    assert first['model_image_size'] == second['model_image_size']


def test_alignment_keeps_real_pixels_and_an_odd_direction_boundary():
    assert aligned_window((2926, 0, 5302, 1131), (5616, 3744), 8, (2808, 0, 5616, 1872)) == (2920, 0, 5304, 1136)
    assert aligned_window((2051, 2052, 4097, 4096), (4097, 4096), 16, (2048, 2048, 4097, 4096)) == (2048, 2048, 4097, 4096)


def candidate(box, score, window):
    return {'bbox_normalized': box, 'model_iou_confidence': score, 'window': window}


def test_a_lone_confidence_spike_cannot_overrule_disagreeing_real_crops():
    coarse = candidate([.5, .1, .95, .4], .35, [1000, 0, 2000, 500])
    high = candidate([.85, .2, .88, .23], .9, [1100, 0, 1900, 450])
    others = [candidate([.6, .15, .65, .2], .4, [1096, 0, 1904, 456]),
              candidate([.6, .15, .65, .2], .45, [1088, 0, 1904, 464])]
    assert supported_candidate(coarse, [high, *others], 'top_right', accept_local_recovery) is None


def test_a_corroborated_candidate_still_must_pass_the_original_score_gate():
    coarse = candidate([.5, .1, .95, .4], .35, [1000, 0, 2000, 500])
    raw = candidate([.75, .2, .79, .23], .33, [1100, 0, 1900, 450])
    aligned = candidate([.751, .201, .791, .231], .53, [1096, 0, 1904, 456])
    assert supported_candidate(coarse, [raw, aligned], 'top_right', accept_local_recovery) is aligned
    aligned['model_iou_confidence'] = .49
    assert supported_candidate(coarse, [raw, aligned], 'top_right', accept_local_recovery) is None
    aligned['model_iou_confidence'] = .99
    aligned['window'] = raw['window']
    assert supported_candidate(coarse, [raw, aligned], 'top_right', accept_local_recovery) is None


def test_weak_confidence_gain_does_not_authorize_a_large_geometry_change():
    coarse = candidate([.6, .6, .9, .9], .6, [1000, 1000, 2000, 2000])
    fine = candidate([.7, .7, .75, .75], .63, [1000, 1000, 2000, 2000])
    assert not stable_refinement(coarse, fine, 'bottom_right')
    fine['model_iou_confidence'] = .9
    assert stable_refinement(coarse, fine, 'bottom_right')
    assert not stable_refinement(coarse, fine, 'bottom_right', confirmed=True)
    fine['bbox_normalized'] = [.61, .61, .89, .89]
    assert stable_refinement(coarse, fine, 'bottom_right', confirmed=True)
