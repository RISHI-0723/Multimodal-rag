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


def _to_grayscale(pil_img: Image.Image) -> np.ndarray:
    """Convert to plain OpenCV grayscale — no thresholding. This is the
    best starting point for clean, computer-generated images (screenshots,
    rendered text, UI captures): adaptive thresholding tends to introduce
    noise/artifacts on this kind of image rather than helping."""
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


def _otsu_threshold(gray: np.ndarray) -> np.ndarray:
    """Fallback preprocessing for low-contrast/scanned images where plain
    grayscale doesn't yield usable OCR text. Otsu auto-picks a threshold
    rather than using a fixed/adaptive window, which is gentler than the
    adaptive approach for this use case."""
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return thresh


def _run_ocr(pil_img: Image.Image) -> str:
    """
    Run Tesseract OCR, trying plain grayscale first (best for clean
    screenshots/renders) and falling back to Otsu thresholding only if
    grayscale yields nothing (helps with low-contrast/scanned photos).

    Returns '' on failure rather than raising — OCR is a supporting
    signal, not a hard requirement for the item.
    """
    gray = _to_grayscale(pil_img)
    try:
        text = pytesseract.image_to_string(gray).strip()
        if text:
            return text
        # grayscale found nothing — try a threshold fallback before giving up
        text = pytesseract.image_to_string(_otsu_threshold(gray)).strip()
        return text
    except Exception as e:
        logger.warning("Tesseract OCR failed: %s", e)
        return ""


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
        ocr_text = _run_ocr(pil_img)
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