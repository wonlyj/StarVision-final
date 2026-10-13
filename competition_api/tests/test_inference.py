"""Regressions at the API-to-existing-module boundary; no score claims."""

from pathlib import Path

from PIL import Image
import pytest

from competition_api.model import StarVisionPredictor
from competition_api.protocol import APIError, PredictRequest, prompt_for_request


@pytest.fixture(scope="module")
def checkpoint():
    import torch

    path = Path(__file__).resolve().parents[2] / "modules/visual_grounding/weights/grounding_head.pth"
    return torch.load(path, map_location="cpu", weights_only=True)


def request_for(kind, question, *, values=None):
    body = {
        "protocol_version": "2.0", "request_id": "synthetic:input",
        "item_id": "synthetic-input", "question": question,
        "images": [{"asset_id": "a" * 32, "sha256": "b" * 64, "mime_type": "image/png"}],
        "answer_type": "bbox" if kind == "bbox" else "region_label",
        "response_constraint": {"type": kind},
    }
    if kind == "bbox":
        body.update(image_width=100, image_height=80)
    else:
        body["images"].append({"asset_id": "c" * 32, "sha256": "d" * 64, "mime_type": "image/png"})
        body["response_constraint"].update(values=values, question_form="change_region")
    return PredictRequest.model_validate(body)


@pytest.mark.parametrize("question,expected", [
    ("请框出图像左上角的白色飞机。请只返回原图像素坐标 [x1,y1,x2,y2]。", ("white", "airplane", "top-left")),
    ("请定位道路左侧的红色建筑物，并返回边界框坐标。", ("red", "building", "left", "road")),
    ("请定位红色建筑物右侧的白色车辆。", ("white", "vehicle", "right", "red", "building")),
    ("请找到图中最大的建筑物。", ("largest", "building")),
])
def test_grounding_api_preprocess_uses_saved_english_vocabulary(tmp_path, checkpoint, question, expected):
    # Exercise the real module preprocessing and the deployed checkpoint vocabulary.
    # Only inference is replaced: this test measures input compatibility, not IoU.
    from modules.visual_grounding.src.module import VisualGroundingModule
    from modules.visual_grounding.src.model import tokenize_text

    path = tmp_path / "image.png"
    Image.new("RGB", (100, 80), "gray").save(path)
    grounder = VisualGroundingModule.__new__(VisualGroundingModule)
    grounder.text_vocabulary = checkpoint["text_vocabulary"]
    grounder._active_model_config = lambda: checkpoint["model_config"]
    captured = {}

    def infer(processed):
        captured.update(processed)
        return {"bbox": [0.1, 0.2, 0.5, 0.8]}

    grounder.infer = infer
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder = grounder
    assert predictor.predict(request_for("bbox", question), [path]) == [10, 16, 50, 64]
    words = tokenize_text(captured["referring_expression"])
    assert set(expected) <= set(words)
    assert len(words) <= checkpoint["model_config"]["max_text_tokens"]
    active = captured["text_token_ids"][captured["text_token_ids"] != 0]
    assert (active != grounder.text_vocabulary["<unk>"]).all().item()


def test_long_grounding_format_instructions_do_not_truncate_target(tmp_path, checkpoint):
    from modules.visual_grounding.src.module import VisualGroundingModule
    from modules.visual_grounding.src.model import tokenize_text

    path = tmp_path / "image.png"
    Image.new("RGB", (100, 80), "gray").save(path)
    question = (
        "For the satellite image, locate exactly one target described in the referring expression. "
        "Use the original image coordinates and preserve the full extent of the target, including its visible edges. "
        "Referring expression: The small white airplane near the runway. "
        "Return only the bounding box in original image pixel coordinates as a four element "
        "array, without any explanations, units, normalized coordinates or additional text."
    )
    # The old call passed the entire question: the actual target was beyond 32.
    assert "airplane" not in tokenize_text(question)[:checkpoint["model_config"]["max_text_tokens"]]
    grounder = VisualGroundingModule.__new__(VisualGroundingModule)
    grounder.text_vocabulary = checkpoint["text_vocabulary"]
    grounder._active_model_config = lambda: checkpoint["model_config"]
    captured = {}
    grounder.infer = lambda processed: captured.update(processed) or {"bbox": [0.1, 0.2, 0.5, 0.8]}
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder = grounder
    predictor.predict(request_for("bbox", question), [path])
    words = tokenize_text(captured["referring_expression"])
    assert words == ["the", "small", "white", "airplane", "near", "the", "runway"]


@pytest.mark.parametrize("marker", ["Description: ", "DESCRIPTION:\n"])
def test_coordinate_task_wrapper_keeps_description_in_grounding_tokens(tmp_path, checkpoint, marker):
    from modules.visual_grounding.src.module import VisualGroundingModule
    from modules.visual_grounding.src.model import tokenize_text

    description = "The target is the blue ship near the shore in the bottom right of the image."
    question = (
        "Given a 1769 x 1323 pixel satellite image, identify the bounding box of the object "
        "in the format [xmin, ymin, xmax, ymax], where the top-left corner is (x_min, y_min) "
        "and the bottom-right corner is (x_max, y_max). You should answer directly with "
        "the bounding box without further explanation. " + marker + description
    )
    assert "ship" not in tokenize_text(question)[:32]
    path = tmp_path / "image.png"
    Image.new("RGB", (100, 80), "gray").save(path)
    grounder = VisualGroundingModule.__new__(VisualGroundingModule)
    grounder.text_vocabulary = checkpoint["text_vocabulary"]
    grounder._active_model_config = lambda: checkpoint["model_config"]
    captured = {}
    grounder.infer = lambda processed: captured.update(processed) or {"bbox": [0.1, 0.2, 0.5, 0.8]}
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder = grounder
    predictor.predict(request_for("bbox", question), [path])
    words = tokenize_text(captured["referring_expression"])
    assert words == tokenize_text(description)
    assert "ship" in words[:32] and "bottom" in words[:32] and "right" in words[:32]
    assert "xmin" not in words and "pixel" not in words


def test_long_primary_target_is_not_overridden_by_neighbor_directions(tmp_path, checkpoint):
    from modules.visual_grounding.src.module import VisualGroundingModule
    text = (
        "Description: The target is the only blue ship in the top left area of the image. "
        "To its right, there are green trees and a road. Below it, there are several "
        "buildings, green grass, a parking lot and a gray road with several cars."
    )
    path = tmp_path / "image.png"
    Image.new("RGB", (100, 80), "gray").save(path)
    grounder = VisualGroundingModule.__new__(VisualGroundingModule)
    grounder.text_vocabulary = checkpoint["text_vocabulary"]
    grounder._active_model_config = lambda: checkpoint["model_config"]
    captured = {}
    grounder.infer = lambda processed: captured.update(processed) or {"bbox": [0.1, 0.2, 0.5, 0.8]}
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder = grounder
    predictor.predict(request_for("bbox", text), [path])
    assert captured["referring_expression"] == "the only blue ship in the top left area of the image"


def test_large_grounding_input_keeps_aspect_and_returns_original_pixels(tmp_path, checkpoint):
    from modules.visual_grounding.src.module import VisualGroundingModule
    path = tmp_path / "wide.png"
    Image.new("RGB", (2000, 1000), "gray").save(path)
    grounder = VisualGroundingModule.__new__(VisualGroundingModule)
    grounder.text_vocabulary = checkpoint["text_vocabulary"]
    grounder._active_model_config = lambda: checkpoint["model_config"]
    captured = {}
    grounder.infer = lambda processed: captured.update(processed) or {"bbox": [0.1, 0.2, 0.5, 0.8]}
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder = grounder
    body = request_for("bbox", "The ship on the left.")
    body.image_width, body.image_height = 2000, 1000
    assert predictor.predict(body, [path]) == [200, 200, 1000, 800]
    assert captured["original_size"] == (896, 448)
    assert not Path(captured["image_path"]).exists()  # Only the temporary model image is removed.
    assert path.exists()


def test_long_target_without_absolute_image_location_preserves_context():
    from competition_api.inference import grounding_expression
    text = (
        "The target is the building beside the red road. To its right there are trees "
        "and grass, and the target has a blue canopy near a parking lot with several "
        "cars and a gray lane that separates it from another building"
    )
    assert grounding_expression(text) == text


def test_change_region_ambiguous_caption_falls_back_to_original_prompt_and_exact_label_decoder():
    values = ["top_left", "center", "bottom_right", "none"]
    request = request_for("enum", "Where did the buildings change?", values=values)
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    calls = []

    def generate(prompt, paths, adapter, tokens, allowed):
        calls.append((prompt, adapter, allowed))
        if allowed is None:
            return "Several buildings have appeared."
        return "bottom_right"

    predictor._generate = generate
    assert predictor.predict(request, [Path("before"), Path("after")]) == "bottom_right"
    assert len(calls) == 3  # Native caption, position caption, then exact decoding; same adapter.
    assert calls[0][1] == "change_captioning" and calls[0][2] is None
    prompt, adapter, allowed = calls[2]
    assert adapter == "change_captioning"
    assert allowed == values
    assert prompt == prompt_for_request(request)
    assert "Region choices" not in prompt


@pytest.mark.parametrize("caption,label", [
    ("A villa has been built in the right area of the scene.", "right"),
    ("A building with a parking lot appears on the right.", "right"),
    ("New houses appeared in the upper-left corner of the image.", "top_left"),
])
def test_change_region_uses_explicit_native_caption_location_without_forced_prefix(caption, label):
    values = ["bottom", "bottom_left", "bottom_right", "center", "left", "right", "top", "top_left", "top_right"]
    request = request_for("enum", "Which region contains the primary change?", values=values)
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    calls = []
    def generate(*args):
        calls.append(args)
        return caption
    predictor._generate = generate
    assert predictor.predict(request, [Path("before"), Path("after")]) == label
    assert len(calls) == 1 and calls[0][2] == "change_captioning" and calls[0][-1] is None
    assert request.question in calls[0][0]
    assert calls[0][0].index("before") < calls[0][0].index("after")


def test_change_region_does_not_guess_if_model_violates_decoding_contract():
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    predictor._generate = lambda *args: "I think C"
    request = request_for("enum", "Where changed?", values=["left", "right", "center"])
    with pytest.raises(APIError, match="invalid_model_answer"):
        predictor.predict(request, [Path("before"), Path("after")])


@pytest.mark.parametrize("caption,expected", [
    ("New houses appeared at the bottom-right corner of the image.", "bottom_right"),
    ("A road appeared in the center of the scene.", "center"),
    ("A villa appeared on the right-hand side of the image.", "right"),
    ("A building appears in the upper area of the scene.", "top"),
    ("A building appears on the left of the road.", None),
    ("A building appears on the left and right.", None),
    ("New houses appeared on the left. A road appeared on the right.", None),
    ("There are no changes on the right.", None),
    ("The image is unchanged.", None),
    ("Several buildings appeared.", None),
    ("right", None),
    ("A building appeared right after the tree was removed.", None),
])
def test_caption_region_parser_requires_one_absolute_location(caption, expected):
    from competition_api.inference import region_from_caption
    values = ["bottom", "bottom_left", "bottom_right", "center", "left", "right", "top", "top_left", "top_right"]
    assert region_from_caption(caption, values) == expected


def test_caption_region_parser_never_returns_an_unallowed_value():
    from competition_api.inference import region_from_caption
    assert region_from_caption("A building appeared on the right.", ["left", "center"]) is None


def test_non_region_questions_keep_original_prompt_and_decoder():
    request = request_for("enum", "Is there a change?", values=["Yes", "No"])
    request.response_constraint.question_form = None
    request.answer_type = "short_text"
    predictor = StarVisionPredictor.__new__(StarVisionPredictor)
    calls = []
    predictor._generate = lambda *args: calls.append(args) or "Yes"
    assert predictor.predict(request, [Path("before"), Path("after")]) == "Yes"
    assert calls[0][0] == prompt_for_request(request)
    assert calls[0][-1] == ["Yes", "No"]


@pytest.mark.parametrize("question,expected", [
    ("请给出图中红色建筑物的边界框。", "The red building located in the image."),
    ("请在图中框出左上角的白色飞机。", "The white airplane located at the top-left corner of the image."),
    ("What is the bounding box of the red building next to the road?", "the red building next to the road"),
    ("Please locate the building marked 'A' next to the road.", "the building marked 'A' next to the road"),
    ("请定位道路旁边带有异形遮阳棚的摊位。", "道路旁边带有异形遮阳棚的摊位"),
    ("Locate the red building.\nReturn only the bounding box coordinates.", "the red building"),
])
def test_grounding_wrappers_preserve_semantic_target(question, expected):
    from competition_api.inference import grounding_expression

    assert grounding_expression(question) == expected


def test_unknown_region_labels_are_preserved_and_large_sets_keep_original_decoder():
    from competition_api.inference import text_inference_plan

    request = request_for("enum", "Use the regions defined here.", values=["ZONE_1", "ZONE_2"])
    plan = text_inference_plan(request)
    assert plan.allowed_values == ["ZONE_1", "ZONE_2"]
    assert plan.prompt == prompt_for_request(request)
    request.response_constraint.values = [f"ZONE_{i}" for i in range(27)]
    plan = text_inference_plan(request)
    assert plan.prompt == prompt_for_request(request)
    assert plan.allowed_values == request.response_constraint.values
