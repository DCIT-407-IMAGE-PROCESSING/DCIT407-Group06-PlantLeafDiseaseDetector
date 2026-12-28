"""Diseased pixels = inside the leaf AND NOT healthy green."""
import numpy as np
from scipy import ndimage as ndi

from .morphology import opening

# Healthy-green range on OpenCV's HSV scale. These are starting values to tune per crop.
DEFAULT_PARAMS = dict(h_lo=30, h_hi=90, s_min=40, v_min=40, min_area=20)


def remove_small_regions(mask, min_area):
    """Delete blobs with fewer than min_area pixels."""
    labels, _ = ndi.label(mask)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= min_area
    keep[0] = False                          # label 0 is the background
    return keep[labels]


def healthy_green_mask(hsv, params=DEFAULT_PARAMS):
    """True where a pixel falls inside the healthy-green range."""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= params["h_lo"]) & (h <= params["h_hi"])
            & (s >= params["s_min"]) & (v >= params["v_min"]))


def detect_disease(hsv, leaf, params=DEFAULT_PARAMS):
    """Return a True/False mask of the diseased part of the leaf."""
    disease = leaf & ~healthy_green_mask(hsv, params)
    disease = opening(disease, 3)
    return remove_small_regions(disease, params["min_area"])
