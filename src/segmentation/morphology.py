"""Binary erosion, dilation, opening and closing written with NumPy."""
import numpy as np


def dilate(mask, k=3):
    """A pixel becomes True if ANY pixel in its k x k neighbourhood is True."""
    if k < 1 or k % 2 == 0:
        raise ValueError("Kernel size k must be a positive odd number")
    h, w = mask.shape
    padded = np.pad(mask.astype(bool), k // 2, constant_values=False)
    out = np.zeros((h, w), dtype=bool)
    for dy in range(k):            # loops over the kernel, not over the pixels
        for dx in range(k):
            out |= padded[dy:dy + h, dx:dx + w]
    return out


def erode(mask, k=3):
    """A pixel stays True only if ALL its neighbours are True.

    This is the same as dilating the background and inverting the result.
    """
    return ~dilate(~mask.astype(bool), k)


def opening(mask, k=3):
    """Erosion then dilation: removes small specks."""
    return dilate(erode(mask, k), k)


def closing(mask, k=3):
    """Dilation then erosion: fills small gaps."""
    return erode(dilate(mask, k), k)
