"""Input adaptation and same-expert refinement, independent of development IDs."""

from pathlib import Path
import pytest

from competition_api.inference import grounding_expression, region_from_caption
from competition_api.model import StarVisionPredictor
from competition_api.protocol import PredictRequest


@pytest.mark.parametrize("heading,target,neighbors", [
    ("The object to be located is", "the small blue ship at the upper right of the image", "Above it is water and below it is a road lined with trees and several white houses."),
    ("The area to be identified is", "the parking lot in the bottom right of the image, where the largest number of cars is observed", "Above this parking lot is a black building and to the left is a road with several trees."),
    ("The building to be located is", "in the upper left corner of the image, featuring a blue curved canopy", "Adjacent to its right is a road and below it is a parking area surrounded by tall trees."),
    ("The target is", "the red building in the bottom right area of the image", "It is flanked by several small green trees on both sides, with another building above and an open space below it."),
])
def test_long_target_wrappers_keep_complete_primary_description(heading, target, neighbors):
    expected = "the building " + target if heading == "The building to be located is" else target
    assert grounding_expression(heading + " " + target + ". " + neighbors) == expected


def test_comma_neighbor_boundary_keeps_unknown_target_qualifier():
    text = (
        "To locate the large violet circular intersection at the top right corner of the image, "
        "above it is a cluster of gray buildings, to the left is an open space and below it "
        "are two buildings with red roofs and several white vehicles parked on the road"
    )
    assert grounding_expression(text) == "the large violet circular intersection at the top right corner of the image"


def test_later_target_qualifier_is_not_dropped():
    text = (
        "The target is the building on the left side of the image. Above it is a long road "
        "surrounded by trees and houses. The target also has a distinctive green circular "
        "canopy which separates it from all the other buildings in this image"
    )
    assert grounding_expression(text) == text


@pytest.mark.parametrize("caption,label", [
    ("Some houses are built in the lower half of the scene.", "bottom"),
    ("A new road appears in the upper half of the image.", "top"),
    ("A new building appears in the middle right area of the image.", "right"),
    ("A building appears in the lower half of the road.", None),
])
def test_explicit_image_halves_keep_absolute_and_relative_roles(caption,label):
    values = ["top", "bottom", "left", "right", "center", "top_left", "top_right", "bottom_left", "bottom_right"]
    assert region_from_caption(caption,values) == label


def change_request():
    return PredictRequest.model_validate({
        "protocol_version":"2.0", "request_id":"synthetic:refinement", "item_id":"synthetic-refinement",
        "question":"Which region contains the primary change?", "answer_type":"region_label",
        "images":[{"asset_id":value*32,"sha256":value*64,"mime_type":"image/png"} for value in ("a","b")],
        "response_constraint":{"type":"enum","values":["left","right","top_right"],"question_form":"change_region"},
    })


def test_missing_caption_location_gets_one_same_adapter_position_followup():
    predictor=StarVisionPredictor.__new__(StarVisionPredictor)
    calls=[]
    def generate(prompt,paths,adapter,tokens,allowed):
        calls.append((prompt,adapter,allowed))
        if len(calls)==1:
            return "Some houses were built around a road."
        return "A row of houses appears in the top right corner of the image."
    predictor._generate=generate
    assert predictor.predict(change_request(),[Path("before"),Path("after")]) == "top_right"
    assert len(calls)==2 and all(call[1]=="change_captioning" and call[2] is None for call in calls)
    assert "Include where" in calls[1][0]


def test_unclear_position_followup_keeps_original_label_decoder():
    predictor=StarVisionPredictor.__new__(StarVisionPredictor)
    calls=[]
    def generate(prompt,paths,adapter,tokens,allowed):
        calls.append((prompt,adapter,allowed))
        return "A road was built." if allowed is None else "left"
    predictor._generate=generate
    assert predictor.predict(change_request(),[Path("before"),Path("after")]) == "left"
    assert len(calls)==3
    assert calls[-1][2]==change_request().response_constraint.values


def test_crop_box_is_mapped_back_with_both_offset_and_scale():
    from competition_api.grounding import map_window_box
    assert map_window_box([.25,.25,.75,.75],(800,100,2000,700),(2000,1000)) == [.55,.25,.85,.55]


def test_image_region_uses_whole_image_reference_not_reference_object():
    from competition_api.grounding import image_region, search_window, crop_expression
    text="the blue car in the upper left area of the parking lot on the right side of the image"
    assert image_region(text)=="right"
    assert search_window("right",(2000,1000))==(800,0,2000,1000)
    assert crop_expression(text)=="the blue car in the upper left area of the parking lot"


def test_unknown_or_relative_location_does_not_create_a_crop():
    from competition_api.grounding import image_region
    assert image_region("the building to the right of the red road") is None
    assert image_region("the building between the left and right sides of the image") is None


@pytest.mark.parametrize("crop_confidence,expected_view,expected", [
    (.9,"object",[1220,210,1580,390]),
    (.15,"whole",[500,250,1500,750]),
])
def test_real_image_crop_path_recovers_pixels_and_keeps_whole_fallback(tmp_path,crop_confidence,expected_view,expected):
    from PIL import Image
    source=tmp_path/"image.png"
    Image.new("RGB",(2000,1000),"blue").save(source)
    inputs=[]
    class Grounder:
        text_vocabulary=None
        def _active_model_config(self):
            return {"max_text_tokens":32}
        def preprocess(self,values):
            with Image.open(values["image"]) as image:
                size=image.size
            return {"image_path":values["image"],"original_size":size,"referring_expression":values["referring_expression"]}
        def infer(self,processed):
            inputs.append(processed)
            confidence = .1 if len(inputs)==1 else (.7 if len(inputs)==2 and crop_confidence==.9 else crop_confidence)
            return {"bbox":[.25,.25,.75,.75],"iou_confidence":confidence}
    predictor=StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder=Grounder()
    body=change_request().model_copy(update={"answer_type":"bbox","images":change_request().images[:1],
        "image_width":2000,"image_height":1000,"question":"The blue ship at the top right corner of the image.",
        "response_constraint":change_request().response_constraint.model_copy(update={"type":"bbox","coordinate_format":"pixel_xyxy","length":4})})
    assert predictor.predict(body,[source])==expected
    # This fallback fills its direction boundary, so aligned retries deduplicate.
    assert len(inputs)==(3 if crop_confidence==.9 else 6) and all(not Path(values["image_path"]).exists() for values in inputs)
    assert source.exists()
    assert predictor._grounding_diagnostic["selected_view"]==expected_view
    assert inputs[1]["referring_expression"]=="The blue ship"


def test_oriented_image_keeps_entire_transposed_view_and_skips_crop(tmp_path):
    from PIL import Image
    source=tmp_path/"oriented.jpg"
    exif=Image.Exif()
    exif[274]=6
    Image.new("RGB",(2000,1000),"blue").save(source,exif=exif)
    sizes=[]
    class Grounder:
        text_vocabulary=None
        def _active_model_config(self):
            return {"max_text_tokens":32}
        def preprocess(self,values):
            with Image.open(values["image"]) as image:
                size=image.size
            sizes.append(size)
            return {"original_size":size,"referring_expression":values["referring_expression"]}
        def infer(self,processed):
            return {"bbox":[.25,.25,.75,.75],"iou_confidence":.8}
    predictor=StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder=Grounder()
    assert predictor._ground(source,"The blue ship at the top right corner of the image.")==[.25,.25,.75,.75]
    assert sizes==[(448,896)]
    assert predictor._grounding_diagnostic["selected_view"]=="whole"


def test_failed_global_box_recovers_small_object_in_original_pixel_frame(tmp_path):
    from PIL import Image
    source=tmp_path/'image.png'
    Image.new('RGB',(2000,1000),'gray').save(source)
    results=iter([
        ([.8,.03,.97,.3],.05),  # low-confidence global candidate
        ([.25,.25,.75,.75],.06),
        ([.25,.25,.75,.75],.04),
        ([.25,.25,.75,.75],.10),
        ([.25,.3,.7,.8],.35),   # fresh regional candidate
        ([.45,.45,.55,.55],.70),
        ([.45,.45,.55,.55],.70),  # independent aligned context
        ([.45,.45,.55,.55],.70),
        ([.25,.25,.75,.75],.90),
    ])
    class Grounder:
        text_vocabulary=None
        def _active_model_config(self):return {'max_text_tokens':32}
        def preprocess(self,values):
            with Image.open(values['image']) as im:size=im.size
            return {'original_size':size,'referring_expression':values['referring_expression']}
        def infer(self,processed):
            bbox,confidence=next(results)
            return {'bbox':bbox,'iou_confidence':confidence}
    predictor=StarVisionPredictor.__new__(StarVisionPredictor)
    predictor.grounder=Grounder()
    body=change_request().model_copy(update={'answer_type':'bbox','images':change_request().images[:1],
        'image_width':2000,'image_height':1000,'question':'The white car at the top right corner of the image.',
        'response_constraint':change_request().response_constraint.model_copy(update={'type':'bbox','coordinate_format':'pixel_xyxy','length':4})})
    # A second zoom cannot replace the corroborated extent with a tiny subset.
    assert predictor.predict(body,[source])==pytest.approx([1436.5,225,1533.5,275])
    assert predictor._grounding_diagnostic['selected_view']=='local_detail'
    assert source.exists()
