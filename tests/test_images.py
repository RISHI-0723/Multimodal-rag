"""
tests/test_images.py

Tests for Member 4's process_image() pipeline.

The Ollama vision call is mocked in most tests (fast, deterministic,
no GPU/model dependency for CI). One test is marked to hit the real
local Ollama server if you want to run an end-to-end smoke test.

Run:
    pytest tests/test_images.py -v
    pytest tests/test_images.py -v -m "not live_ollama"   # skip the live one
"""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest
from PIL import Image, ImageDraw

from images import process_image
from schemas import ContentItem, IngestionResult, Modality

FAKE_DESCRIPTION = "A screenshot showing dark-themed text on a plain background."


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _make_text_image(path: Path, text: str = "The Quick Brown Fox") -> Path:
    """Create a simple PNG/JPG with real text, so Tesseract has something
    to find."""
    img = Image.new("RGB", (400, 120), color="white")
    draw = ImageDraw.Draw(img)
    draw.text((10, 40), text, fill="black")
    img.save(path)
    return path


@pytest.fixture
def png_image(tmp_path) -> Path:
    return _make_text_image(tmp_path / "sample.png")


@pytest.fixture
def jpg_image(tmp_path) -> Path:
    return _make_text_image(tmp_path / "sample.jpg")


@pytest.fixture
def mock_ollama():
    """Patch the network call to Ollama so tests are fast and offline."""
    with patch("images._run_vision_model", return_value=FAKE_DESCRIPTION) as m:
        yield m


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_process_png_returns_ingestion_result(png_image, mock_ollama):
    result = process_image(str(png_image))
    assert isinstance(result, IngestionResult)
    assert result.success is True
    assert result.error is None


def test_process_jpg_returns_ingestion_result(jpg_image, mock_ollama):
    result = process_image(str(jpg_image))
    assert isinstance(result, IngestionResult)
    assert result.success is True


def test_items_is_list_of_content_items(png_image, mock_ollama):
    result = process_image(str(png_image))
    assert isinstance(result.items, list)
    assert len(result.items) == 1
    assert isinstance(result.items[0], ContentItem)


def test_modality_is_image(png_image, mock_ollama):
    item = process_image(str(png_image)).items[0]
    assert item.modality == Modality.IMAGE


def test_content_is_nonempty_semantic_description(png_image, mock_ollama):
    item = process_image(str(png_image)).items[0]
    assert item.content == FAKE_DESCRIPTION
    assert len(item.content) > 0
    # content must be the semantic description, not the raw OCR text
    assert item.content != item.metadata["ocr_text"]


def test_image_path_matches_input(png_image, mock_ollama):
    item = process_image(str(png_image)).items[0]
    assert item.location.image_path == str(png_image)


def test_ocr_metadata_present(png_image, mock_ollama):
    item = process_image(str(png_image)).items[0]
    assert "ocr_text" in item.metadata
    # real Tesseract should pick up at least some of the rendered text
    assert "Quick" in item.metadata["ocr_text"] or "quick" in item.metadata["ocr_text"].lower()


def test_vector_id_is_none(png_image, mock_ollama):
    item = process_image(str(png_image)).items[0]
    assert item.vector_id is None


def test_parent_id_is_none(png_image, mock_ollama):
    item = process_image(str(png_image)).items[0]
    assert item.parent_id is None


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_missing_file_returns_failed_result():
    result = process_image("does/not/exist.png")
    assert isinstance(result, IngestionResult)
    assert result.success is False
    assert result.error is not None
    assert result.items == []


def test_unsupported_extension_returns_failed_result(tmp_path):
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not an image")
    result = process_image(str(bad_file))
    assert result.success is False
    assert "Unsupported" in result.error


def test_corrupt_image_returns_failed_result(tmp_path):
    fake_png = tmp_path / "corrupt.png"
    fake_png.write_bytes(b"not actually a png")
    result = process_image(str(fake_png))
    assert result.success is False
    assert result.items == []


def test_ollama_failure_returns_failed_result(png_image):
    with patch("images._run_vision_model", side_effect=RuntimeError("Ollama down")):
        result = process_image(str(png_image))
    assert result.success is False
    assert "Ollama down" in result.error


# ---------------------------------------------------------------------------
# Optional live smoke test — requires Ollama + qwen2.5vl:3b running locally
# ---------------------------------------------------------------------------


@pytest.mark.live_ollama
def test_live_ollama_end_to_end(png_image):
    result = process_image(str(png_image))
    assert result.success is True
    assert len(result.items[0].content) > 0
