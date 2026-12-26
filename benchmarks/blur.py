"""Compare the blur check with the usual Laplacian variance method.

Run from the project folder: python -m benchmarks.blur
"""

from concurrent.futures import ProcessPoolExecutor
from itertools import product as combinations

import cv2
import numpy as np

from app.validate_image import MIN_SHARPNESS, sharpness_score
from benchmarks.sample_photos import PRODUCTS, photograph

SIDES = (1000, 2000, 3000)
SHADES = {"dark": 40, "mid": 130, "pale": 225}
NOISE = (0, 3, 6)  # Standard deviation in grey levels: none, moderate, heavy.
SHARP, BLURRED = (0,), (4, 8)
LAPLACIAN_THRESHOLD = 50


def laplacian_variance(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def measure(case):
    name, side, shade, noise, blur = case
    cv2.setNumThreads(1)
    gray = photograph(name, side, SHADES[shade], blur, noise)
    return case, laplacian_variance(gray), sharpness_score(gray)


def best_threshold(scores, is_sharp):
    """Return the cut-off with the most correct answers on this very data."""
    return max(np.unique(scores), key=lambda cut: np.mean((scores >= cut) == is_sharp))


def main():
    cases = list(combinations(PRODUCTS, SIDES, SHADES, NOISE, SHARP + BLURRED))
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(measure, cases, chunksize=9))
    is_sharp = np.array([case[4] in SHARP for case, _, _ in results])
    old = np.array([score for _, score, _ in results])
    new = np.array([score for _, _, score in results])
    tuned = best_threshold(old, is_sharp)

    print(f"{len(cases)} photos: {is_sharp.sum()} sharp, {(~is_sharp).sum()} blurred\n")
    print("| Method | Sharp photos accepted | Blurred photos caught | Correct |")
    print("|---|---:|---:|---:|")
    for label, passed in (
        (f"Laplacian variance >= {LAPLACIAN_THRESHOLD}", old >= LAPLACIAN_THRESHOLD),
        (f"Laplacian variance, best cut-off for this data ({tuned:.1f})", old >= tuned),
        (f"This project, edge steepness >= {MIN_SHARPNESS}", new >= MIN_SHARPNESS),
    ):
        print(f"| {label} | {(passed & is_sharp).sum()} of {is_sharp.sum()} "
              f"| {(~passed & ~is_sharp).sum()} of {(~is_sharp).sum()} | {np.mean(passed == is_sharp):.0%} |")

    print("\nMistakes by this project (product, size, shade, noise, blur) and score:")
    for case, _, score in results:
        if (score >= MIN_SHARPNESS) != (case[4] in SHARP):
            print(f"  {case} {score:.1f}")


if __name__ == "__main__":
    main()
