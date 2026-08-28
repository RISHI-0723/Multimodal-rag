"""
images.py
=========

Member 4 — Image Processing Engine.

Converts a single image file into a standardized ContentItem /
IngestionResult, per the locked contract defined in schemas.py.

Pipeline:

    image path
      -> validate file
      -> Pillow load
      -> OpenCV preprocessing (for OCR)
      -> Tesseract OCR            -> literal text  -> metadata["ocr_text"]
      -> Ollama qwen2.5vl:3b      -> semantic desc  -> item.content
      -> ContentItem
      -> IngestionResult

Scope boundary (per project spec): this module stops at
ContentItem / IngestionResult. Embeddings, FAISS, retrieval, reranking,
LLM answering, citations, and relationship detection are handled by
other members downstream.
"""

from __future__ import annotations

import base64
import logging
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytesseract
import requests
from PIL import Image

from schemas import (
    ContentItem,
    IngestionResult,
    Modality,
    Source,
    SourceLocation,
    SourceType,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config (inline defaults — config.py was empty at time of writing;
# move these there if/when the team populates it).
# ---------------------------------------------------------------------------

SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5vl:3b"
OLLAMA_TIMEOUT_SECONDS = 120  # 3B VL model on a 4GB-VRAM GPU can be slow

VISION_PROMPT = (
    "Describe this image in detail for search and retrieval purposes. "
    "Focus on what the image depicts: its subject, layout, and any "
    "notable objects, people, charts, diagrams, or scenes. Do not simply "
    "transcribe visible text — describe what the image represents "
    "semantically, as if writing a caption for someone who cannot see it."
)


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------


def _validate_file(path: str) -> Path:
    """Validate that `path` points to a readable, supported image file."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image file not found: {path}")
    if not p.is_file():
        raise ValueError(f"Path is not a file: {path}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported image extension '{p.suffix}'. "
            f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )
    return p


def _load_image_pil(path: Path) -> Image.Image:
    """Load and sanity-check the image with Pillow."""
    try:
        with Image.open(path) as img:
            img.verify()  # raises if the file is corrupt/truncated
    except Exception as e:
        raise ValueError(f"Failed to load image with Pillow: {e}") from e
    # verify() invalidates the file handle, so re-open for real use
    return Image.open(path).convert("RGB")


def _preprocess_for_ocr(pil_img: Image.Image) -> np.ndarray:
    """
    OpenCV preprocessing to improve Tesseract accuracy:
    grayscale -> denoise -> adaptive threshold.
    """
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    denoised = cv2.fastNlMeansDenoising(gray, h=10)
    thresh = cv2.adaptiveThreshold(
        denoised,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        2,
    )
    return thresh


def _run_ocr(preprocessed: np.ndarray) -> str:
    """Run Tesseract OCR. Returns '' on failure rather than raising —
    OCR is a nice-to-have signal, not a hard requirement for the item."""
    try:
        text = pytesseract.image_to_string(preprocessed)
    except Exception as e:
        logger.warning("Tesseract OCR failed: %s", e)
        return ""
    return text.strip()


def _image_to_base64(path: Path) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def _run_vision_model(path: Path) -> str:
    """
    Call local Ollama (qwen2.5vl:3b) for a semantic visual description.

    Uses /api/generate with stream=False (single JSON response, not
    newline-delimited chunks) and the image as base64 in the `images`
    field, which is what Ollama's multimodal generate endpoint expects.
    """
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": VISION_PROMPT,
        "images": [_image_to_base64(path)],
        "stream": False,
    }

    try:
        response = requests.post(
            OLLAMA_URL, json=payload, timeout=OLLAMA_TIMEOUT_SECONDS
        )
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"Ollama vision request failed: {e}") from e

    data = response.json()
    description = (data.get("response") or "").strip()

    if not description:
        raise RuntimeError("Ollama returned an empty description")

    return description


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def process_image(path: str) -> IngestionResult:
    """
    Process a single image file into an IngestionResult containing one
    ContentItem with OCR text (metadata) + semantic description (content).

    On any failure, returns an IngestionResult with success=False and
    error set, rather than raising — callers can inspect the result
    instead of wrapping every call in try/except.
    """
    source_id = str(uuid.uuid4())

    try:
        p = _validate_file(path)

        source = Source(
            source_id=source_id,
            filename=p.name,
            source_type=SourceType.IMAGE,
            file_path=str(p),
            mime_type=f"image/{p.suffix.lstrip('.').lower()}",
            file_size=p.stat().st_size,
        )

        pil_img = _load_image_pil(p)
        preprocessed = _preprocess_for_ocr(pil_img)
        ocr_text = _run_ocr(preprocessed)
        visual_description = _run_vision_model(p)

        item = ContentItem(
            item_id=str(uuid.uuid4()),
            source_id=source_id,
            modality=Modality.IMAGE,
            content=visual_description,
            location=SourceLocation(image_path=str(p)),
            parent_id=None,
            vector_id=None,
            metadata={"ocr_text": ocr_text},
        )

        return IngestionResult(
            source=source,
            items=[item],
            relationships=[],
            success=True,
            error=None,
        )

    except Exception as e:
        logger.error("process_image failed for %s: %s", path, e)
        fallback_source = Source(
            source_id=source_id,
            filename=Path(path).name if path else "unknown",
            source_type=SourceType.IMAGE,
            file_path=str(path),
        )
        return IngestionResult(
            source=fallback_source,
            items=[],
            relationships=[],
            success=False,
            error=str(e),
        )
