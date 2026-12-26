"""Draw product photos whose true sharpness is known."""

import cv2
import numpy as np

PRODUCTS = ("bottle", "mug", "ring", "chair", "box")


def draw(product: str, side: int, shade: int) -> np.ndarray:
    """Draw one product in the given grey level on a white background."""
    canvas = np.full((side, side), 255, np.uint8)
    detail = max(0, shade - 12)  # Labels and edges are slightly darker than the body.

    def at(*points):
        return [(round(x * side), round(y * side)) for x, y in points]

    def box(start, end, colour):
        cv2.rectangle(canvas, *at(start, end), colour, -1)

    def line(start, end, width, colour):
        cv2.line(canvas, *at(start, end), colour, max(1, round(width * side)), cv2.LINE_AA)

    if product == "bottle":
        box((0.45, 0.15), (0.55, 0.32), shade)
        box((0.36, 0.30), (0.64, 0.85), shade)
        box((0.40, 0.48), (0.60, 0.68), detail)
    elif product == "mug":
        cv2.circle(canvas, *at((0.68, 0.52)), round(0.12 * side), shade, round(0.04 * side), cv2.LINE_AA)
        box((0.30, 0.32), (0.66, 0.74), shade)
        line((0.34, 0.40), (0.62, 0.40), 0.01, detail)
    elif product == "ring":
        cv2.circle(canvas, *at((0.5, 0.56)), round(0.20 * side), shade, round(0.03 * side), cv2.LINE_AA)
        cv2.circle(canvas, *at((0.5, 0.33)), round(0.05 * side), detail, -1, cv2.LINE_AA)
    elif product == "chair":
        box((0.32, 0.18), (0.68, 0.48), shade)
        box((0.30, 0.52), (0.70, 0.58), shade)
        for x in (0.33, 0.67):
            line((x, 0.48), (x, 0.86), 0.025, shade)
    elif product == "box":
        corners = np.array(at((0.28, 0.36), (0.60, 0.26), (0.76, 0.42), (0.74, 0.74), (0.42, 0.80), (0.28, 0.62)))
        cv2.fillPoly(canvas, [corners], shade, cv2.LINE_AA)
        line((0.44, 0.50), (0.76, 0.42), 0.006, detail)
        line((0.44, 0.50), (0.42, 0.80), 0.006, detail)
    else:
        raise ValueError(f"Unknown product: {product}")
    return canvas


def photograph(product: str, side: int, shade: int, blur: float = 0.0, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    """Add defocus, measured in pixels of a 1000 px photo, and then sensor noise."""
    photo = draw(product, side, shade)
    if blur:
        photo = cv2.GaussianBlur(photo, (0, 0), blur * side / 1000)
    if noise:
        grain = np.random.default_rng(seed).standard_normal(photo.shape, dtype=np.float32) * noise
        photo = np.clip(photo + grain, 0, 255).astype(np.uint8)
    return photo
