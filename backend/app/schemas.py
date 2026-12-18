from typing import Literal
from pydantic import BaseModel, Field


class ChatHistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=4000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    image_base64: str | None = None
    history: list[ChatHistoryItem] = Field(default_factory=list)
    top_k: int | None = Field(default=None, ge=1, le=15)


class SourceCitation(BaseModel):
    document_id: str
    filename: str
    page: int
    snippet: str
    score: float
    distance: float
    has_ocr: bool = False
    table_count: int = 0
    snapshot_url: str | None = None
    kind: str = "page"


class PlantIdentification(BaseModel):
    nama_umum: str = "Tidak teridentifikasi pasti"
    nama_latin: str = "-"
    famili: str = "-"
    ciri_daun: str = "-"
    khasiat_utama: str = "-"
    cara_pengolahan: str = "-"
    perhatian: str = "-"
    keyakinan: Literal["tinggi", "sedang", "rendah", "tidak_diketahui"] = "tidak_diketahui"


class AskResponse(BaseModel):
    answer: str
    mode: Literal["qa", "identify_and_qa"]
    model: str
    rag_used: bool
    identification: PlantIdentification | None = None
    visual_observation: str | None = None
    sources: list[SourceCitation] = Field(default_factory=list)
    warning: str | None = None


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    service: str
    ollama_connected: bool
    ollama_url: str
    ollama_model: str
    resolved_model: str | None = None
    model_available: bool
    available_models: list[str] = Field(default_factory=list)
    chroma_connected: bool
    chroma_path: str
    stored_pages: int = 0
    stored_documents: int = 0
    message: str


class DocumentInfo(BaseModel):
    id: str
    filename: str
    pages: int
    images: int
    ocr_pages: int
    tables: int


class DocumentsListResponse(BaseModel):
    documents: list[DocumentInfo]
    stored_pages: int
