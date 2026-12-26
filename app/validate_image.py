from io import BytesIO
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.request_logging import logger

MIN_SIDE = 1000
MIN_SHARPNESS = 18
# Edges are measured at one working size so the score does not depend on resolution.
WORKING_SIDE = 1000
EDGE_WINDOW = np.ones((15, 15), np.uint8)
MIN_EDGE_CONTRAST = 8.0  # Grey levels; weaker variation is treated as noise.


def rejected(reason: str, started: float) -> dict:
    """Fail an image that could not be decoded, so it has no scores."""
    logger.info("validation.completed", extra={
        "stage": "validation", "status": "fail", "reasons": [reason],
        "latency_ms": round((perf_counter() - started) * 1000, 3),
    })
    return {
        "status": "fail",
        "reasons": [reason],
        "scores": {"min_side": None, "sharpness": None},
    }


def to_rgb(image: Image.Image) -> Image.Image:
    """Flatten transparency onto white; dropping alpha can hide dark products."""
    if not image.has_transparency_data:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    background = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(background, rgba).convert("RGB")


def sharpness_score(gray: np.ndarray) -> float:
    """Return how abrupt the strongest edges are, as a percentage of their contrast.

    Dividing each edge's steepest slope by its local contrast keeps pale products
    comparable with dark ones. Only strong edges count, so plain backgrounds
    do not lower the score. Images without a usable edge score 0.
    """
    shorter_side = min(gray.shape)
    if shorter_side > WORKING_SIDE:
        scale = WORKING_SIDE / shorter_side
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)  # Suppress noise.
    contrast = cv2.dilate(smooth, EDGE_WINDOW) - cv2.erode(smooth, EDGE_WINDOW)
    strong = contrast >= max(MIN_EDGE_CONTRAST, 0.5 * float(np.percentile(contrast, 99.5)))
    if not strong.any():
        return 0.0

    # scale=1/8 turns the 3x3 Sobel response into grey levels per pixel.
    dx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    dy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    slope = cv2.dilate(cv2.magnitude(dx, dy), EDGE_WINDOW)
    return 100 * float(np.percentile(slope[strong] / contrast[strong], 75))


def validate_image(image_bytes: bytes) -> dict:
    started = perf_counter()
    logger.info("validation.started", extra={"stage": "validation"})
    try:
        with Image.open(BytesIO(image_bytes)) as uploaded:
            image = to_rgb(ImageOps.exif_transpose(uploaded))
    except Image.DecompressionBombError:
        # Pillow rejects extreme dimensions from the header, before decoding pixels.
        return rejected("image_too_large", started)
    except (UnidentifiedImageError, OSError, ValueError):
        return rejected("invalid_image", started)

    width, height = image.size
    shorter_side = min(width, height)

    gray = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2GRAY)
    sharpness = sharpness_score(gray)

    reasons = []

    if shorter_side < MIN_SIDE:
        reasons.append("low_resolution")

    if sharpness < MIN_SHARPNESS:
        reasons.append("blurry")

    logger.info("validation.completed", extra={
        "stage": "validation", "status": "fail" if reasons else "pass",
        "reasons": reasons, "min_side": shorter_side,
        "sharpness": round(sharpness, 2),
        "latency_ms": round((perf_counter() - started) * 1000, 3),
    })
    return {
        "status": "fail" if reasons else "pass",
        "reasons": reasons,
        "scores": {
            "min_side": shorter_side,
            "sharpness": round(sharpness, 2),
        },
    }
