"""Single-grounder target roles, frame constraints, and bounded object zooms."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from competition_api.grounding import crop_expression, image_region
from competition_api.inference import grounding_expression


@dataclass(frozen=True)
class GroundingFocus:
    original: str
    primary: str
    local: str
    region: str | None
    target_kind: str | None


def focus_plan(question: str, token_limit: int, vocabulary=None) -> GroundingFocus:
    original=grounding_expression(question,max_tokens=2**31)
    primary=grounding_expression(question,max_tokens=token_limit)
    target=re.sub(r'^(?:the target is|the (?P<subject>area|object|building|vehicle|boat|ship) to be (?:located|identified) is)\s+', '',primary,flags=re.I)
    # Recover an explicit target subject; a high-rise/structure is still a building.
    heading=re.match(r'the building to be (?:located|identified) is\b',original,re.I)
    if heading and not re.search(r'\bbuilding\b',target,re.I):
        target=re.sub(r'\bstructure\b','building',target,flags=re.I)
        target=re.sub(r'\bhigh-rise\b','high-rise building',target,flags=re.I)
    # Use the primary noun before any neighboring-object description.
    first=re.split(r'[.!?]',target,maxsplit=1)[0]
    kind=None
    nouns=re.search(r'\b(parking lot|playground|lawn|park|intersection|region|area|building|high-rise|structure|boat|ship|vessel|car|bus|vehicle)\b',first,re.I)
    if nouns:
        noun=nouns[0].lower()
        kind='area' if noun in {'parking lot','playground','lawn','park','intersection','region','area'} else (
            'building' if noun in {'building','high-rise','structure'} else 'small_object')
    local=crop_expression(target)
    local=re.sub(r'\b(?:located|situated|positioned)\s*$', '',local,flags=re.I).strip(' ,.;')
    if vocabulary:
        # Split an unknown compound only if every part is already a known word.
        def known_parts(match):
            word=match[0].lower(); parts=word.split('-')
            return ' '.join(parts) if word not in vocabulary and all(p in vocabulary for p in parts) else match[0]
        local=re.sub(r'\b[a-z]+(?:-[a-z]+)+\b',known_parts,local,flags=re.I)
    region=image_region(primary)
    if re.search(r'\b(?:or|and)\s+(?:the\s+)?(?:top|upper|bottom|lower|left|right|center|middle)\b[^.!?]{0,50}\bof\s+(?:the\s+)?(?:image|scene|picture|frame)\b',primary,re.I):
        region=None  # A second coordinated position may omit its preposition.
    return GroundingFocus(original,primary,local or primary,region,kind)


def quadrant_window(region: str, size: tuple[int,int]):
    w,h=size
    if w<=0 or h<=0 or region not in {'top_left','top_right','bottom_left','bottom_right','top','bottom','left','right','center'}:
        raise ValueError('Invalid image region')
    x1,y1,x2,y2=0,0,w,h
    if 'left' in region: x2=math.ceil(w*.5)
    if 'right' in region: x1=math.floor(w*.5)
    if 'top' in region: y2=math.ceil(h*.5)
    if 'bottom' in region: y1=math.floor(h*.5)
    if region=='center': x1,y1,x2,y2=math.floor(w*.25),math.floor(h*.25),math.ceil(w*.75),math.ceil(h*.75)
    return x1,y1,x2,y2


def region_consistent(box,region):
    if not region: return True
    cx,cy=(box[0]+box[2])/2,(box[1]+box[3])/2
    # A small tolerance keeps targets that straddle the central boundary.
    if 'left' in region and cx>.55: return False
    if 'right' in region and cx<.45: return False
    if 'top' in region and cy>.55: return False
    if 'bottom' in region and cy<.45: return False
    return region!='center' or (.2<=cx<=.8 and .2<=cy<=.8)


def object_window(box,size):
    return context_window(box,size,.1)


def context_window(box,size,padding,boundary=None):
    """Keep actual surrounding pixels; return no synthetic geometry."""
    w,h=size
    if not math.isfinite(padding) or padding<0:
        raise ValueError('Invalid context padding')
    x1,y1,x2,y2=[v*(w if i%2==0 else h) for i,v in enumerate(box)]
    dx,dy=(x2-x1)*padding,(y2-y1)*padding
    bx1,by1,bx2,by2=boundary or (0,0,w,h)
    window=(max(bx1,math.floor(x1-dx)),max(by1,math.floor(y1-dy)),min(bx2,math.ceil(x2+dx)),min(by2,math.ceil(y2+dy)))
    if not 0<=window[0]<window[2]<=w or not 0<=window[1]<window[3]<=h:
        raise ValueError('Invalid context window')
    return window


def same_target_neighborhood(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    smaller=min((a[2]-a[0])*(a[3]-a[1]),(b[2]-b[0])*(b[3]-b[1]))
    return intersection/smaller>=.3


def accept_refinement(coarse,fine,region):
    a=coarse['bbox_normalized']; b=fine['bbox_normalized']
    area_a=(a[2]-a[0])*(a[3]-a[1]); area_b=(b[2]-b[0])*(b[3]-b[1])
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return (region_consistent(b,region) and .015<=area_b/area_a<=.95 and intersection/area_b>=.6
            and fine['model_iou_confidence']>=max(.25,coarse['model_iou_confidence']))


def accept_area_context(coarse,fine,region):
    """An extended target can grow to recover a previously missing edge."""
    a=coarse['bbox_normalized'];b=fine['bbox_normalized']
    area_a=(a[2]-a[0])*(a[3]-a[1]);area_b=(b[2]-b[0])*(b[3]-b[1])
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return (region_consistent(b,region) and .1<=area_b/area_a<=2.5
            and intersection/min(area_a,area_b)>=.5
            and fine['model_iou_confidence']>=max(.25,coarse['model_iou_confidence']+.02))


def accept_local_recovery(coarse,fine,region):
    """A high-confidence small object inside a new, explicit-region search."""
    a=coarse['bbox_normalized'];b=fine['bbox_normalized']
    area_a=(a[2]-a[0])*(a[3]-a[1]);area_b=(b[2]-b[0])*(b[3]-b[1])
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return (region_consistent(b,region) and .001<=area_b/area_a<=.95
            and intersection/area_b>=.6
            and fine['model_iou_confidence']>=max(.5,coarse['model_iou_confidence']+.1))
