"""Corroborate sensitive local crops with aligned real-pixel views."""
from __future__ import annotations

import math


def aligned_window(window, size, step, boundary=None):
    """Round outwards on a source-pixel lattice, preserving image boundaries."""
    w, h = size
    if not isinstance(step, int) or step < 1:
        raise ValueError('Invalid crop lattice')
    x1, y1, x2, y2 = window
    bx1, by1, bx2, by2 = boundary or (0, 0, w, h)
    result = (max(bx1, math.floor(x1 / step) * step),
              max(by1, math.floor(y1 / step) * step),
              min(bx2, math.ceil(x2 / step) * step),
              min(by2, math.ceil(y2 / step) * step))
    if not (0 <= result[0] <= x1 < x2 <= result[2] <= w
            and 0 <= result[1] <= y1 < y2 <= result[3] <= h):
        raise ValueError('Invalid aligned crop')
    return result


def box_iou(a, b):
    inter = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-inter
    return inter / union if union > 0 else 0


def supported_candidate(coarse, candidates, region, accept):
    """Keep the existing gate, and require a second real crop to agree.

    Scores from differently scaled crops are only ranked after geometry agrees.
    Do not average boxes, lower the original gate, or count the same window twice.
    """
    from competition_api.focus import region_consistent
    supported = []
    for candidate in candidates:
        if not accept(coarse, candidate, region):
            continue
        witnesses = [other for other in candidates
                     if other['window'] != candidate['window']
                     and other['model_iou_confidence'] >= .25
                     and region_consistent(other['bbox_normalized'], region)
                     and box_iou(candidate['bbox_normalized'], other['bbox_normalized']) >= .6]
        if witnesses:
            supported.append(candidate)
    if not supported:
        return None
    # Deterministic preference for the original view on an exact score tie.
    return max(supported, key=lambda v: v['model_iou_confidence'])


def stable_refinement(coarse, fine, region, *, confirmed=False):
    """A small score change cannot justify a large change in target geometry.

    Once two independent crops have confirmed a tight recovery, a final zoom
    must still describe that same extent, regardless of its larger score.
    """
    from competition_api.focus import accept_refinement
    if not accept_refinement(coarse, fine, region):
        return False
    agreement = box_iou(coarse['bbox_normalized'], fine['bbox_normalized']) >= .6
    return agreement or (not confirmed and fine['model_iou_confidence'] >= coarse['model_iou_confidence'] + .1)
