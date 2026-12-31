import asyncio
import copy
import json
from base64 import b64decode
from io import BytesIO
from unittest.mock import Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import analyze_image as analysis_module
from app import main
from app import ollama_resources as module
from app.analyze_image import AnalysisBusy
from app.schemas import ProductAnalysis
from app.settings import Settings

ANSWERS = {
    "single_product": {"type": "noul", "noul": 0.9},
    "clean_packshot": {"type": "noul", "noul": 0.8},
    "worn_on": {"type": "choice", "choice": "ear", "probabilities": {"ear": 0.9}, "confidence": 0.8},
    "sits_in_room": {"type": "noul", "noul": 0.1},
    "product_type": {"type": "choice", "choice": "earrings", "probabilities": {"earrings": 0.9}, "confidence": 0.8},
}


def reply(status=200, **changes):
    answers = copy.deepcopy(ANSWERS)
    for name, value in changes.items():
        answers[name]["noul" if answers[name]["type"] == "noul" else "choice"] = value
    return httpx.Response(status, json={"model": "d3:4b", "answers": answers})


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(analysis_module, "retry_delay", lambda error, base: 0)


@pytest.fixture
def serve(monkeypatch):
    """Answer Ollama's HTTP requests locally, through the app's own client setup."""
    real_client = httpx.AsyncClient

    def install(handler):
        def create(**options):
            return real_client(**options, transport=httpx.MockTransport(handler))
        monkeypatch.setattr(module.httpx, "AsyncClient", create)
    return install


def analyze(image_bytes, settings=None):
    async def run():
        async with module.ollama_resources(settings or Settings()) as resources:
            result = await resources.analyze(image_bytes, "image/png")
            assert resources.admission.empty()
            return result
    return asyncio.run(run())


def test_request_and_facts(serve, make_image):
    requests = []

    def handler(request):
        requests.append(request)
        return reply()

    serve(handler)
    facts = analyze(make_image(size=(3000, 1500)), Settings(ollama_url="http://ollama.test:1", ollama_model="d3:2b"))
    assert facts.model_dump() == {
        "single_product": True, "clean_packshot": True, "product_type": "earrings",
        "worn_on": "ear", "sits_in_room": False, "confidence": 0.8,
    }
    assert str(requests[0].url) == "http://ollama.test:1/v1/systemone"
    body = json.loads(requests[0].content)
    assert body["model"] == "d3:2b"
    assert body["state"]
    assert set(body["questions"]) == set(ProductAnalysis.model_fields) - {"confidence"}
    with Image.open(BytesIO(b64decode(body["images"][0]))) as sent:
        assert (sent.format, sent.size) == ("JPEG", (896, 448))


def test_photo_is_upright_and_transparency_becomes_white():
    exif = Image.Exif()
    exif[0x0112] = 6  # Stored sideways.
    output = BytesIO()
    Image.new("RGBA", (400, 200), (0, 0, 0, 0)).save(output, format="PNG", exif=exif)
    with Image.open(BytesIO(b64decode(module.prepare_photo(output.getvalue())))) as sent:
        assert sent.size == (200, 400)
        assert sent.getpixel((100, 200)) == (255, 255, 255)


@pytest.mark.parametrize("single,clean,confidence,status,reasons", [
    (0.9, 0.95, 0.9, "pass", []),
    (0.6, 0.95, 0.6, "pass", []),
    (0.59, 0.95, 0.59, "needs_review", ["low_confidence"]),
    (0.95, 0.5, 0.5, "needs_review", ["low_confidence"]),
    (0.95, 0.04, 0.95, "fail", ["not_packshot"]),
    (0.02, 0.99, 0.98, "fail", ["not_single_product"]),
])
def test_probabilities_drive_the_decision(single, clean, confidence, status, reasons):
    facts = module.read_facts(reply(single_product=single, clean_packshot=clean))
    assert facts.confidence == pytest.approx(confidence)
    decision = main.decide(facts)
    assert (decision["status"], decision["reasons"]) == (status, reasons)


@pytest.mark.parametrize("bad", [
    reply(single_product=1.2), reply(clean_packshot=-0.1), reply(single_product="yes"),
    reply(sits_in_room=None), reply(worn_on="head"), reply(product_type=None),
    httpx.Response(200, json={"answers": {}}), httpx.Response(200, json={}), httpx.Response(200, text="not JSON"),
])
def test_unusable_answers_are_not_retried(serve, make_image, bad):
    handler = Mock(side_effect=lambda request: httpx.Response(200, content=bad.content))
    serve(handler)
    assert analyze(make_image()) is None
    handler.assert_called_once()


@pytest.mark.parametrize("failure,calls", [
    (httpx.ConnectError("Ollama is not running"), 2), (httpx.ReadTimeout("slow"), 2),
    (500, 2), (503, 2), (400, 1), (404, 1),
])
@pytest.mark.parametrize("recovers", [True, False])
def test_failures(serve, make_image, failure, calls, recovers):
    attempts = []

    def handler(request):
        attempts.append(request)
        if recovers and len(attempts) == 2:
            return reply()
        if isinstance(failure, Exception):
            raise failure
        return httpx.Response(failure, json={"error": "private detail"})

    serve(handler)
    assert (analyze(make_image()) is not None) == (recovers and calls == 2)
    assert len(attempts) == calls


def test_error_log_has_status_but_no_details(monkeypatch, serve, make_image):
    warning = Mock()
    monkeypatch.setattr(analysis_module.logger, "warning", warning)
    serve(lambda request: httpx.Response(404, json={"error": "private detail"}))
    assert analyze(make_image()) is None
    warning.assert_called_once()
    assert warning.call_args.kwargs["extra"]["provider_status"] == 404
    assert "private detail" not in str(warning.call_args)


def test_one_photo_at_a_time_and_a_full_queue_is_busy(serve, make_image):
    async def run():
        entered, release = asyncio.Event(), asyncio.Event()
        calls = []

        async def handler(request):
            calls.append(request)
            entered.set()
            await release.wait()
            return reply()

        serve(handler)
        photo = make_image()
        async with module.ollama_resources(Settings(ollama_max_waiting=1)) as resources:
            first = asyncio.create_task(resources.analyze(photo, "image/png"))
            await asyncio.wait_for(entered.wait(), timeout=5)
            second = asyncio.create_task(resources.analyze(photo, "image/png"))
            await asyncio.sleep(0)
            with pytest.raises(AnalysisBusy):
                await resources.analyze(photo, "image/png")
            assert len(calls) == 1
            release.set()
            assert all(await asyncio.gather(first, second))
            assert len(calls) == 2

    asyncio.run(run())


def test_upload_uses_ollama_without_gemini(monkeypatch, serve):
    monkeypatch.setenv("ANALYSIS_PROVIDER", "ollama")
    monkeypatch.delenv("GEMINI_API_KEY")
    serve(lambda request: reply())
    with TestClient(main.app) as client, open("examples/sharp_pale_mug.jpg", "rb") as photo:
        response = client.post("/upload", files={"file": ("mug.jpg", photo, "image/jpeg")})
    assert response.status_code == 200
    assert response.json()["status"] == "pass"
    assert response.json()["facts"]["confidence"] == 0.8
