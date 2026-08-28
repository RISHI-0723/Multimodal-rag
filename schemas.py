"""
schemas.py
==========

Shared data contracts for the entire Multimodal RAG system.

IMPORTANT:
------------
This file does NOT process documents, images, or audio.

It only defines the standard format that every module must use.

Pipeline:

PDF/DOCX  ───────┐
Image ────────────┼──> ContentItem
Audio ────────────┘

ContentItem
     ↓
Embedding
     ↓
FAISS
     ↓
Retrieval
     ↓
Reranking
     ↓
LLM
     ↓
QueryResponse
"""

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, ConfigDict


# ============================================================
# 1. MODALITY
# ============================================================

class Modality(str, Enum):
    """
    Type of content represented by an indexed item.
    """

    TEXT = "text"
    IMAGE = "image"
    AUDIO = "audio"


# ============================================================
# 2. SOURCE TYPE
# ============================================================

class SourceType(str, Enum):
    """
    Original file type uploaded by the user.
    """

    PDF = "pdf"
    DOC = "doc"
    DOCX = "docx"
    TXT = "txt"
    CSV = "csv"
    IMAGE = "image"
    AUDIO = "audio"
    UNKNOWN = "unknown"


# ============================================================
# 3. RELATIONSHIP TYPE
# ============================================================

class RelationshipType(str, Enum):
    """
    Describes how two pieces of evidence are connected.
    """

    SAME_SOURCE = "same_source"
    SAME_PAGE = "same_page"
    OCR_OF = "ocr_of"
    TRANSCRIPT_OF = "transcript_of"
    REFERENCES = "references"
    RELATED_TO = "related_to"


# ============================================================
# 4. SOURCE
# ============================================================

class Source(BaseModel):
    """
    Represents ONE original uploaded file.

    Example:

        report.pdf
        meeting.wav
        screenshot.png
    """

    model_config = ConfigDict(extra="forbid")

    source_id: str

    filename: str

    source_type: SourceType

    file_path: str

    mime_type: str | None = None

    file_size: int | None = None


# ============================================================
# 5. LOCATION
# ============================================================

class SourceLocation(BaseModel):
    """
    Identifies where an item came from inside its source.
    """

    model_config = ConfigDict(extra="forbid")

    # Document location
    page_number: int | None = None

    section: str | None = None

    # Audio location
    timestamp_start: float | None = None

    timestamp_end: float | None = None

    # Image location
    image_path: str | None = None


# ============================================================
# 6. CONTENT ITEM
# ============================================================

class ContentItem(BaseModel):
    """
    THE MOST IMPORTANT MODEL.

    Every meaningful piece of information entering
    the RAG system becomes a ContentItem.

    Examples:

        PDF paragraph
        DOCX chunk
        Image
        Audio transcript segment
    """

    model_config = ConfigDict(extra="forbid")

    # Unique ID for this particular chunk/item
    item_id: str

    # ID of original uploaded file
    source_id: str

    # text / image / audio
    modality: Modality

    # Human-readable/searchable content
    #
    # TEXT  -> extracted text
    # IMAGE -> OCR + image description
    # AUDIO -> transcript
    content: str

    # Where this item came from
    location: SourceLocation = Field(
        default_factory=SourceLocation
    )

    # Parent item if this item belongs to another item
    #
    # Example:
    # document -> page -> chunk
    parent_id: str | None = None

    # ID used to connect this item with FAISS
    vector_id: int | None = None

    # Additional modality-specific information
    metadata: dict[str, Any] = Field(
        default_factory=dict
    )


# ============================================================
# 7. RELATIONSHIP
# ============================================================

class Relationship(BaseModel):
    """
    Represents a connection between two ContentItems.
    """

    model_config = ConfigDict(extra="forbid")

    relationship_id: str

    source_item_id: str

    target_item_id: str

    relationship_type: RelationshipType

    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
    )

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )


# ============================================================
# 8. RETRIEVAL RESULT
# ============================================================

class RetrievalResult(BaseModel):
    """
    Result returned directly from vector retrieval.
    """

    model_config = ConfigDict(extra="forbid")

    item: ContentItem

    score: float

    rank: int


# ============================================================
# 9. RERANKED RESULT
# ============================================================

class RerankedResult(BaseModel):
    """
    Result after reranking.
    """

    model_config = ConfigDict(extra="forbid")

    item: ContentItem

    retrieval_score: float

    rerank_score: float

    rank: int


# ============================================================
# 10. CITATION
# ============================================================

class Citation(BaseModel):
    """
    Represents a source citation shown to the user.
    """

    model_config = ConfigDict(extra="forbid")

    citation_id: int

    item_id: str

    source_id: str

    filename: str

    modality: Modality

    location: SourceLocation

    excerpt: str | None = None


# ============================================================
# 11. QUERY REQUEST
# ============================================================

class QueryRequest(BaseModel):
    """
    Query received from the frontend.
    """

    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1
    )

    top_k: int = Field(
        default=10,
        ge=1,
        le=100
    )

    rerank_top_k: int = Field(
        default=5,
        ge=1,
        le=50
    )

    inference_mode: str = Field(
        default="online"
    )


# ============================================================
# 12. QUERY RESPONSE
# ============================================================

class QueryResponse(BaseModel):
    """
    Final response returned to the frontend.
    """

    model_config = ConfigDict(extra="forbid")

    answer: str

    citations: list[Citation] = Field(
        default_factory=list
    )

    retrieved_items: list[RerankedResult] = Field(
        default_factory=list
    )

    relationships: list[Relationship] = Field(
        default_factory=list
    )

    abstained: bool = False

    confidence: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0
    )


# ============================================================
# 13. INGESTION RESULT
# ============================================================

class IngestionResult(BaseModel):
    """
    Result returned after a file has been processed.
    """

    model_config = ConfigDict(extra="forbid")

    source: Source

    items: list[ContentItem] = Field(
        default_factory=list
    )

    relationships: list[Relationship] = Field(
        default_factory=list
    )

    success: bool = True

    error: str | None = None