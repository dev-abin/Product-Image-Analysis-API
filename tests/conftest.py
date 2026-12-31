from io import BytesIO
from unittest.mock import Mock

import pytest
from PIL import Image

from app import gemini_resources


@pytest.fixture(autouse=True)
def block_real_providers(monkeypatch):
    """Never use local credentials or contact Gemini or Ollama during a test."""
    monkeypatch.setenv("ANALYSIS_PROVIDER", "gemini")
    monkeypatch.setenv("OLLAMA_URL", "http://127.0.0.1:9")  # Nothing listens on this port.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    monkeypatch.setattr(
        gemini_resources.genai, "Client",
        Mock(side_effect=AssertionError("Unexpected Gemini client creation")),
    )


@pytest.fixture
def facts_data():
    return {
        "single_product": True,
        "clean_packshot": True,
        "product_type": "earrings",
        "worn_on": "ear",
        "sits_in_room": False,
        "confidence": 0.9,
    }


@pytest.fixture
def make_image():
    """Generate small reproducible fixtures without checking images into Git."""
    def make(size=(1000, 1000), mode="RGB", color=128, **save_options):
        output = BytesIO()
        Image.new(mode, size, color).save(output, format="PNG", **save_options)
        return output.getvalue()

    return make
