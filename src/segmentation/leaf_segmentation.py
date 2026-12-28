"""Find the leaf: Otsu threshold on leaf colour strength, then clean the mask."""
import numpy as np
from scipy import ndimage as ndi

from .morphology import closing, opening


def otsu_threshold(gray):
    """Return the threshold t that maximises the between-class variance.

    gray must be a uint8 array. Class 0 is <= t and class 1 is > t.
    """
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    p = hist / hist.sum()
    omega = np.cumsum(p)                     # probability of class 0
    mu = np.cumsum(p * np.arange(256))       # cumulative mean of class 0

    denom = omega * (1.0 - omega)
    valid = denom > 1e-12                    # both classes must be non-empty
    sigma_b = np.zeros(256)
    sigma_b[valid] = (mu[-1] * omega[valid] - mu[valid]) ** 2 / denom[valid]
    return int(np.argmax(sigma_b))           # 0 if the image is one flat value


def largest_component(mask):
    """Keep only the biggest connected blob."""
    labels, n = ndi.label(mask)
    if n == 0:
        return mask.astype(bool)
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0                             # label 0 is the background
    return labels == sizes.argmax()


def leaf_colour_strength(rgb):
    """max(R, G) - B for every pixel.

    Green, yellow and brown leaf tissue all have much less blue than red or
    green. Grey, white and black backgrounds do not, so they score near 0.
    """
    r, g, b = (rgb[..., i].astype(np.int16) for i in range(3))
    return np.clip(np.maximum(r, g) - b, 0, 255).astype(np.uint8)


def segment_leaf(rgb, k=5, t_min=10, t_max=40):
    """Return a True/False mask of the leaf.

    Assumes ONE leaf on a plain grey, white or black background.
    Otsu picks the threshold. It is limited to t_min..t_max so that noise in an
    empty background is not selected, and a photo filled by the leaf is not
    cut in two.
    """
    strength = leaf_colour_strength(rgb)
    t = min(max(otsu_threshold(strength), t_min), t_max)
    leaf = closing(opening(strength > t, 3), k)
    leaf = largest_component(leaf)
    # Fill holes so grey or black lesions inside the leaf still count as leaf.
    return ndi.binary_fill_holes(leaf)
