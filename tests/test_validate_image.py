from io import BytesIO
from unittest.mock import Mock

import cv2
import numpy as np
import pytest
from PIL import Image, ImageDraw

from app import validate_image as module


@pytest.mark.parametrize("payload", [b"", b"not an image", b"\x89PNG\r\n\x1a\n"])
def test_invalid_image(payload):
    assert module.validate_image(payload) == {
        "status": "fail", "reasons": ["invalid_image"],
        "scores": {"min_side": None, "sharpness": None},
    }


@pytest.mark.parametrize("error", [OSError("decode"), ValueError("decode")])
def test_decode_errors_are_controlled(monkeypatch, error):
    monkeypatch.setattr(module.Image, "open", Mock(side_effect=error))
    assert module.validate_image(b"image")["reasons"] == ["invalid_image"]


def test_extreme_dimensions_are_rejected(monkeypatch, make_image):
    # Pillow raises above twice this limit.
    monkeypatch.setattr(module.Image, "MAX_IMAGE_PIXELS", 1000)
    assert module.validate_image(make_image(size=(100, 100))) == {
        "status": "fail", "reasons": ["image_too_large"],
        "scores": {"min_side": None, "sharpness": None},
    }


@pytest.mark.parametrize("size,sharpness,reasons", [
    ((1000, 1200), 18, []),
    ((999, 1200), 18, ["low_resolution"]),
    ((1200, 999), 18, ["low_resolution"]),
    ((1001, 1000), 17.999, ["blurry"]),
    ((800, 1200), 0, ["low_resolution", "blurry"]),
    ((1000, 1000), 18.001, []),
])
def test_quality_boundaries(monkeypatch, make_image, size, sharpness, reasons):
    # Isolate exact thresholds; separate tests below exercise real OpenCV.
    monkeypatch.setattr(module, "sharpness_score", Mock(return_value=sharpness))
    result = module.validate_image(make_image(size=size))
    assert result == {
        "status": "fail" if reasons else "pass", "reasons": reasons,
        "scores": {"min_side": min(size), "sharpness": round(sharpness, 2)},
    }


@pytest.mark.parametrize("mode", ["RGB", "RGBA", "L", "P"])
def test_uniform_images_are_blurry(make_image, mode):
    result = module.validate_image(make_image(mode=mode))
    assert result["reasons"] == ["blurry"]
    assert result["scores"] == {"min_side": 1000, "sharpness": 0.0}


def product_photo(side=1000, shade=30, blur=0.0, noise=0.0):
    """Draw one product on white; blur is relative to a 1000 px image."""
    pixels = np.full((side, side), 255, np.uint8)
    cv2.ellipse(pixels, (side // 2, side // 2), (side // 4, side // 3), 20, 0, 360,
                shade, -1, cv2.LINE_AA)
    if blur:
        pixels = cv2.GaussianBlur(pixels, (0, 0), blur * side / 1000)
    if noise:
        grain = np.random.default_rng(0).normal(0, noise, pixels.shape)
        pixels = np.clip(pixels + grain, 0, 255).astype(np.uint8)
    output = BytesIO()
    Image.fromarray(pixels).save(output, format="PNG", compress_level=1)
    return output.getvalue()


@pytest.mark.parametrize("side", [1000, 2500])
@pytest.mark.parametrize("shade", [30, 215, 240])
def test_sharpness_ignores_contrast_and_resolution(side, shade):
    sharp = module.validate_image(product_photo(side, shade))
    blurred = module.validate_image(product_photo(side, shade, blur=4))
    assert sharp["reasons"] == []
    assert blurred["reasons"] == ["blurry"]


def test_noise_does_not_make_a_blurred_product_sharp():
    assert module.validate_image(product_photo(blur=6, noise=6))["reasons"] == ["blurry"]


def test_dark_product_on_transparent_background_passes():
    image = Image.new("RGBA", (1000, 1000), (0, 0, 0, 0))
    ImageDraw.Draw(image).ellipse((250, 250, 750, 750), fill=(0, 0, 0, 255))
    output = BytesIO()
    image.save(output, format="PNG")
    assert module.validate_image(output.getvalue())["reasons"] == []


def test_exif_orientation_is_applied(monkeypatch):
    image = Image.new("RGB", (1200, 1000))
    exif = Image.Exif()
    exif[274] = 6  # Rotate 90 degrees clockwise.
    output = BytesIO()
    image.save(output, format="JPEG", exif=exif)
    convert = Mock(wraps=module.cv2.cvtColor)
    monkeypatch.setattr(module.cv2, "cvtColor", convert)
    module.validate_image(output.getvalue())
    assert convert.call_args.args[0].shape == (1200, 1000, 3)
