from typing import Literal

from pydantic import BaseModel, Field

Approach = Literal["direct", "hint", "socratic"]
DocumentStatus = Literal["uploading", "indexing", "ready", "error"]
MaterialType = Literal["summary", "flashcards", "faq", "study_guide", "concept_map"]


class Source(BaseModel):
    document_id: str
    filename: str
    location: str  # e.g. "page 3" or merged, "pages 3, 7, 12"
    number: int | None = None  # the [Sn] citation number used in the answer


class ChatRequest(BaseModel):
    question: str = Field(min_length=1)
    approach: Approach = "direct"
    conversation_id: str | None = None
    document_ids: list[str] | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[Source]
    conversation_id: str
    # The conversation's title after this message. An untitled conversation is
    # named after its first question, and the rule for doing so lives in the
    # store: returning the result means the frontend never has to reimplement it.
    title: str
    # Faithfulness based confidence, 0 to 100. None when not applicable
    # (refusals, scoring disabled, or the check failed).
    confidence: int | None = None
    # Mean cosine similarity of the retrieved chunks, 0 to 1. None when
    # nothing was retrieved.
    retrieval_strength: float | None = None


class DocumentOut(BaseModel):
    id: str
    filename: str
    type: Literal["pdf", "pptx"]
    status: DocumentStatus
    error: str | None = None


class MessageOut(BaseModel):
    id: str
    role: Literal["user", "bot"]
    text: str
    approach: Approach | None = None
    sources: list[Source] = []
    created_at: str
    confidence: int | None = None
    retrieval_strength: float | None = None


class ConversationOut(BaseModel):
    id: str
    title: str
    updated_at: str


class ConversationDetail(ConversationOut):
    messages: list[MessageOut]


class ConversationCreate(BaseModel):
    title: str | None = None


class GenerateRequest(BaseModel):
    material_type: MaterialType
    document_ids: list[str] = Field(min_length=1)


class GenerateResponse(BaseModel):
    generation_id: str
    material_type: MaterialType
    content: str  # the generated Markdown
    filename: str  # suggested download name, without extension
    pdf_available: bool
    apkg_available: bool = False  # Anki deck export, flashcards only
