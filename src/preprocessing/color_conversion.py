"""RGB to HSV conversion written from first principles with NumPy."""
import numpy as np


def rgb_to_hsv(img_rgb):
    """Convert a uint8 RGB image to HSV on OpenCV's scale.

    H is 0-179 (degrees / 2), S and V are 0-255.
    """
    rgb = img_rgb.astype(np.float32) / 255.0
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    v = rgb.max(axis=2)                  # V = max(R, G, B)
    d = v - rgb.min(axis=2)              # d = max - min
    s = np.where(v > 0, d / np.maximum(v, 1e-12), 0.0)

    # Hue depends on which channel is the largest. Grey pixels (d = 0) keep H = 0.
    safe = np.where(d > 0, d, 1.0)       # avoids dividing by zero
    red = (d > 0) & (v == r)
    green = (d > 0) & (v == g) & ~red
    blue = (d > 0) & ~red & ~green

    h = np.zeros_like(v)
    h[red] = ((g - b)[red] / safe[red]) % 6
    h[green] = (b - r)[green] / safe[green] + 2
    h[blue] = (r - g)[blue] / safe[blue] + 4

    # One unit of h is 60 degrees, which is 30 on the halved scale.
    H = np.round(h * 30).astype(np.int32) % 180
    S = np.round(s * 255)
    V = np.round(v * 255)
    return np.stack([H, S, V], axis=2).astype(np.uint8)
