"""Ask a local decision model, served by Ollama, the questions behind each fact."""

import asyncio
from base64 import b64encode
from contextlib import asynccontextmanager
from io import BytesIO

import httpx
from PIL import Image, ImageOps

from app.analyze_image import run_analysis
from app.schemas import ProductAnalysis
from app.settings import Settings
from app.validate_image import to_rgb

PHOTO_SIDE = 896  # Longest side sent to the model; larger photos only take longer.
STATE = "A product photo submitted for an online catalogue."
# The model picks from this list; it cannot write its own answer.
PRODUCT_TYPES = (
    "earrings", "necklace", "bracelet", "ring", "watch", "glasses", "clothing", "shoes", "bag",
    "bottle", "mug", "kitchenware", "chair", "sofa", "table", "bed", "lamp", "decor", "electronics",
    "toy", "book", "cosmetics", "food", "tool", "box",
)
# "noul" is Ollama's name for a yes/no question answered with the probability of yes.
QUESTIONS = {
    "single_product": {
        "type": "noul",
        "instructions": "Is exactly one product shown in the image?",
        "criteria": {
            "true": "Exactly one product is shown. A matching pair sold together, such as earrings, "
                    "counts as one product.",
            "false": "No product is shown, or more than one separate product is shown.",
        },
    },
    "clean_packshot": {
        "type": "noul",
        "instructions": "Is this a clean packshot?",
        "criteria": {
            "true": "The product is isolated on a plain background, with no text or watermark, "
                    "and is not worn by a person.",
            "false": "There is text, a watermark, clutter or a lifestyle scene, or a person is wearing the product.",
        },
    },
    "worn_on": {
        "type": "choice",
        "instructions": "Where on the body is this product meant to be worn?",
        "criteria": {
            "ear": None, "neck": None, "wrist": None, "finger": None, "face": None,
            "none": "Not worn on any of these places",
        },
    },
    "sits_in_room": {
        "type": "noul",
        "instructions": "Is the product furniture or decor intended for a room?",
    },
    "product_type": {
        "type": "choice",
        "instructions": "What type of product is shown?",
        "criteria": {**dict.fromkeys(PRODUCT_TYPES), "unknown": "None of these, no product, or unclear"},
    },
}


def prepare_photo(image_bytes: bytes) -> str:
    """Return an upright, smaller JPEG as base64, whatever format was uploaded."""
    with Image.open(BytesIO(image_bytes)) as uploaded:
        photo = to_rgb(ImageOps.exif_transpose(uploaded))
    photo.thumbnail((PHOTO_SIDE, PHOTO_SIDE))
    output = BytesIO()
    photo.save(output, format="JPEG", quality=92)
    return b64encode(output.getvalue()).decode()


def read_facts(response: httpx.Response) -> ProductAnalysis:
    """Turn probabilities into facts. Confidence is that of the less certain deciding answer."""
    answers = response.json()["answers"]
    yes = {name: answers[name]["noul"] for name in ("single_product", "clean_packshot", "sits_in_room")}
    if not all(0 <= probability <= 1 for probability in yes.values()):
        raise ValueError("Probability out of range")
    facts = {name: probability >= 0.5 for name, probability in yes.items()}
    facts["confidence"] = round(min(
        max(yes[name], 1 - yes[name]) for name in ("single_product", "clean_packshot")
    ), 4)
    facts["worn_on"] = answers["worn_on"]["choice"]
    facts["product_type"] = answers["product_type"]["choice"]
    return ProductAnalysis.model_validate(facts, strict=True)


class OllamaResources:
    def __init__(self, settings: Settings, client: httpx.AsyncClient):
        self.settings = settings
        self.client = client
        self.semaphore = asyncio.Semaphore(settings.ollama_max_concurrent)
        self.admission = asyncio.Queue(
            maxsize=settings.ollama_max_concurrent + settings.ollama_max_waiting,
        )

    async def analyze(self, image_bytes: bytes, mime_type: str) -> ProductAnalysis | None:
        async def ask():
            photo = await asyncio.to_thread(prepare_photo, image_bytes)
            response = await self.client.post("/v1/systemone", json={
                "model": self.settings.ollama_model, "state": STATE, "images": [photo], "questions": QUESTIONS,
            })
            return response.raise_for_status()

        return await run_analysis(
            ask, read_facts, self.semaphore,
            admission=self.admission, model=self.settings.ollama_model,
            queue_timeout=self.settings.ollama_queue_timeout,
            total_timeout=self.settings.ollama_total_timeout,
            attempt_timeout=self.settings.ollama_attempt_timeout,
        )


@asynccontextmanager
async def ollama_resources(settings: Settings):
    """Share one HTTP client; Ollama loads the model when the first photo arrives."""
    # trust_env=False keeps photos away from any system proxy.
    async with httpx.AsyncClient(
        base_url=settings.ollama_url, timeout=settings.ollama_attempt_timeout, trust_env=False,
    ) as client:
        yield OllamaResources(settings, client)
