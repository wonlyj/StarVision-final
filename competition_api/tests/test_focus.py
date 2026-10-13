"""Target/frame roles and safe original-coordinate object refinement."""

import pytest

from competition_api.focus import accept_area_context, accept_local_recovery, accept_refinement, context_window, focus_plan, object_window, quadrant_window, region_consistent, same_target_neighborhood
from competition_api.grounding import map_window_box


def view(box, confidence):
    return {'bbox_normalized':box,'model_iou_confidence':confidence}


def test_reference_object_position_does_not_override_absolute_search_region():
    plan=focus_plan('The target is the gray car in the upper left area of the parking lot on the right side of the image.',32)
    assert plan.region=='right' and plan.target_kind=='small_object'
    assert 'upper left area of the parking lot' in plan.local
    assert 'right side of the image' not in plan.local


def test_building_subject_and_unknown_compound_parts_survive_local_zoom():
    vocabulary={'the':2,'gray':3,'black':4,'flat-roofed':5,'building':6}
    plan=focus_plan('The building to be located is the gray-black flat-roofed structure at the bottom right corner of the image.',32,vocabulary)
    assert plan.target_kind=='building'
    assert plan.local=='the gray black flat-roofed building'


@pytest.mark.parametrize('noun',['parking lot','lawn','park','intersection','playground'])
def test_extended_regions_are_not_reclassified_as_single_small_objects(noun):
    plan=focus_plan('The target is the '+noun+' at the top left of the image.',32)
    assert plan.target_kind=='area'


def test_conflicting_absolute_positions_do_not_authorize_a_quadrant():
    assert focus_plan('The ship in the top left of the image or the bottom right of the image.',32).region is None
    assert focus_plan('The ship to the left of the building.',32).region is None


def test_odd_image_dimensions_and_zoom_offset_restore_original_pixels():
    size=(4097,4096)
    window=quadrant_window('bottom_right',size)
    assert window==(2048,2048,4097,4096)
    box=map_window_box([.25,.25,.75,.75],window,size)
    assert [x*(size[0] if i%2==0 else size[1]) for i,x in enumerate(box)]==pytest.approx([2560.25,2560,3584.75,3584])
    zoom=object_window(box,size)
    assert zoom==(2457,2457,3688,3687)


def test_refinement_is_a_new_box_not_a_fixed_shrink_and_can_be_rejected():
    coarse=view([.6,.6,.9,.9],.3)
    assert accept_refinement(coarse,view([.65,.65,.8,.8],.7),'bottom_right')
    assert not accept_refinement(coarse,view([.2,.2,.35,.35],.99),'bottom_right')
    assert not accept_refinement(coarse,view([.9,.9,.98,.98],.99),'bottom_right')
    assert not accept_refinement(coarse,view([.6,.6,.9,.9],.99),'bottom_right')
    assert not accept_refinement(coarse,view([.65,.65,.8,.8],.1),'bottom_right')


def test_spatial_conflict_is_detected_before_a_confident_wrong_box_is_ranked():
    assert not region_consistent([.05,.05,.2,.2],'bottom_right')
    assert region_consistent([.45,.45,.55,.55],'bottom_right')


def test_confident_crop_cannot_switch_to_a_disjoint_reference_object():
    assert not same_target_neighborhood([.7,.1,.9,.3],[.5,.1,.6,.3])
    assert same_target_neighborhood([.7,.1,.9,.3],[.72,.12,.8,.2])


def test_detailed_object_attributes_are_retained():
    plan=focus_plan('The target is the white boat moving on the water surface at the top left of the image.',32)
    assert plan.local=='the white boat moving on the water surface'
    assert 'moving' in plan.local


def test_extended_target_can_recover_a_missing_edge_without_switching_neighbors():
    coarse=view([.1,.65,.3,.8],.6)
    assert accept_area_context(coarse,view([.1,.63,.31,.85],.7),'bottom_left')
    assert not accept_area_context(coarse,view([.35,.7,.4,.8],.99),'bottom_left')
    assert not accept_area_context(coarse,view([.1,.63,.31,.85],.61),'bottom_left')


def test_small_object_recovery_requires_support_and_large_confidence_gain():
    coarse=view([.5,.1,.9,.4],.3)
    assert accept_local_recovery(coarse,view([.7,.2,.72,.22],.7),'top_right')
    assert not accept_local_recovery(coarse,view([.7,.2,.72,.22],.4),'top_right')
    assert not accept_local_recovery(coarse,view([.91,.2,.93,.22],.99),'top_right')


def test_context_crop_preserves_original_direction_boundary_and_offset():
    assert context_window([.6,.05,.8,.3],(2000,1000),.6,(1000,0,2000,500))==(1000,0,1840,450)
    with pytest.raises(ValueError):
        context_window([.6,.05,.8,.3],(2000,1000),float('nan'))
