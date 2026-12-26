"""Measure how long GET /health waits while the service checks a burst of large photos.

Compares checking images inside the request handler with the process pool.
Run from the project folder: python -m benchmarks.responsiveness
"""

import asyncio
import logging
from statistics import median
from time import perf_counter

import cv2
import httpx

from app.main import app
from app.request_logging import start_queue_logging, stop_queue_logging
from app.settings import Settings
from app.validate_image import validate_image
from app.validation_pool import ValidationPool
from benchmarks.sample_photos import photograph

UPLOADS = 24
PHOTO_SIDE = 3000
WORKERS = 4
ROUNDS = 3
INTERVAL = 0.01  # Seconds between health checks.


class InlineValidation:
    """The simple approach: do the CPU work on the event loop."""

    async def validate(self, image_bytes, request_id):
        return validate_image(image_bytes)


async def burst(client, photo):
    """Send every upload at once and time health checks until all have finished."""
    started = perf_counter()
    uploads = asyncio.gather(*(
        client.post("/upload", files={"file": ("photo.jpg", photo, "image/jpeg")}) for _ in range(UPLOADS)
    ))
    waits = []
    due = started
    while not uploads.done():
        # Count from when the check was due: a blocked event loop also delays sending it.
        due = max(due + INTERVAL, perf_counter())
        await asyncio.sleep(due - perf_counter())
        (await client.get("/health")).raise_for_status()
        waits.append((perf_counter() - due) * 1000)
    for response in await uploads:
        # Blurred photos stop after the local checks, so Gemini is not involved.
        assert response.json()["reasons"] == ["blurry"], response.text
    return waits, perf_counter() - started


async def main():
    photo = cv2.imencode(".jpg", photograph("bottle", PHOTO_SIDE, shade=40, blur=8, noise=3))[1].tobytes()
    runtime = start_queue_logging(handlers=[logging.NullHandler()])
    pool = ValidationPool(workers=WORKERS, wait_timeout=60, log_queue=runtime["queue"])
    state = app.app.state
    state.settings = Settings(gemini_model="unused")
    print(f"{UPLOADS} uploads at once, {PHOTO_SIDE}x{PHOTO_SIDE} px, {WORKERS} worker processes, "
          f"middle of {ROUNDS} rounds\n")
    print("| Image checks run in | Slowest health check | Time for all uploads |")
    print("|---|---:|---:|")
    try:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=120) as client:
            for label, validation in (("the request handler", InlineValidation()), ("a process pool", pool)):
                state.validation_pool = validation
                await burst(client, photo)  # Warm up, so worker start-up is not timed.
                rounds = [await burst(client, photo) for _ in range(ROUNDS)]
                slowest = median(max(waits) for waits, _ in rounds)
                total = median(seconds for _, seconds in rounds)
                print(f"| {label} | {slowest:,.0f} ms | {total:.1f} s |")
    finally:
        await pool.close()
        await asyncio.to_thread(stop_queue_logging, runtime)


if __name__ == "__main__":
    asyncio.run(main())
