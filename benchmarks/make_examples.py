"""Create the photos in examples/ and the comparison picture in the README.

Run from the project folder: python -m benchmarks.make_examples
"""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from app.validate_image import MIN_SHARPNESS, sharpness_score
from benchmarks.blur import LAPLACIAN_THRESHOLD, laplacian_variance
from benchmarks.sample_photos import photograph

FOLDER = Path(__file__).resolve().parent.parent / "examples"
PANEL = 360
GREEN, RED, TEXT = "#1a7f37", "#cf222e", "#1f2328"

EXAMPLES = (
    ("Sharp, pale product", True, "sharp_pale_mug.jpg", dict(product="mug", side=1600, shade=225, noise=1)),
    ("Sharp, 3000 px photo", True, None, dict(product="ring", side=3000, shade=90)),
    ("Blurred, with noise", False, "blurred_bottle.jpg", dict(product="bottle", side=1600, shade=60, blur=8, noise=4)),
)


def main():
    FOLDER.mkdir(exist_ok=True)
    picture = Image.new("RGB", (PANEL * len(EXAMPLES), PANEL + 110), "white")
    pen = ImageDraw.Draw(picture)
    title, body = ImageFont.load_default(20), ImageFont.load_default(17)
    for index, (label, is_sharp, filename, options) in enumerate(EXAMPLES):
        gray = photograph(**options)
        photo = Image.fromarray(gray)
        if filename:
            photo.save(FOLDER / filename, quality=85)
        left = index * PANEL
        picture.paste(photo.resize((PANEL, PANEL), Image.Resampling.LANCZOS), (left, 0))
        pen.text((left + 16, PANEL + 4), label, fill=TEXT, font=title)
        for row, (method, score, minimum) in enumerate((
            ("Laplacian", laplacian_variance(gray), LAPLACIAN_THRESHOLD),
            ("This project", sharpness_score(gray), MIN_SHARPNESS),
        )):
            accepted = score >= minimum
            verdict = f"{'accepted' if accepted else 'rejected'} ({'right' if accepted == is_sharp else 'wrong'})"
            pen.text((left + 16, PANEL + 36 + row * 28), f"{method}: {score:.0f}, {verdict}",
                     fill=GREEN if accepted == is_sharp else RED, font=body)
        if index:
            pen.line((left, 0, left, picture.height), fill="#d0d7de")
    picture.save(FOLDER / "blur_check.png", optimize=True)


if __name__ == "__main__":
    main()
