"""Pydantic models for the RAG knowledge base and khasiat Q&A."""

from datetime import datetime
from typing import List, Optional
import uuid

from pydantic import BaseModel, Field


class Chunk(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    document_id: str
    plant_id: Optional[str] = None
    plant_nama: Optional[str] = None
    teks: str
    sumber: str
    halaman: int = 1
    created_at: datetime = Field(
        default_factory=lambda: datetime.now().astimezone())


class DocumentIn(BaseModel):
    judul: str
    sumber: str
    teks: str
    plant_id: Optional[str] = None


class DocumentSummary(BaseModel):
    id: str
    judul: str
    sumber: str
    jenis: str = "teks"
    plant_id: Optional[str] = None
    jumlah_chunk: int = 0
    karakter: int = 0
    status: str = "terindeks"
    created_at: datetime


class DocumentsResponse(BaseModel):
    items: List[DocumentSummary] = []
    total: int = 0
    total_chunk: int = 0
    total_karakter: int = 0
    terakhir_reindex: Optional[datetime] = None


class ChunksResponse(BaseModel):
    items: List[Chunk] = []
    total: int = 0


class RetrievedChunk(BaseModel):
    chunk_id: str
    document_id: str
    judul: str
    sumber: str
    teks: str
    skor: float
    plant_nama: Optional[str] = None
    halaman: int = 1


class RagQueryIn(BaseModel):
    pertanyaan: str
    session_id: Optional[str] = None
    top_k: int = 4
    plant_id: Optional[str] = None


class Citation(BaseModel):
    penanda: int
    chunk_id: str
    judul: str
    sumber: str
    halaman: int = 1
    kutipan: str
    skor: float


class RagAnswer(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    session_id: str
    pertanyaan: str
    jawaban: str
    citations: List[Citation] = []
    retrieved: List[RetrievedChunk] = []
    retrieval_ms: int = 0
    latency_ms: int = 0
    model: str = ""
    engine: str = ""
    grounded: bool = True
    created_at: datetime = Field(
        default_factory=lambda: datetime.now().astimezone())


class RagHistoryItem(BaseModel):
    id: str
    session_id: str
    pertanyaan: str
    jawaban: str
    jumlah_sitasi: int
    latency_ms: int
    model: str
    created_at: datetime


class RagHistoryResponse(BaseModel):
    items: List[RagHistoryItem] = []
    total: int = 0
    avg_latency_ms: float = 0.0


class RetrievalTestIn(BaseModel):
    query: str
    top_k: int = 5


class RetrievalTestOut(BaseModel):
    query: str
    tokens: List[str] = []
    results: List[RetrievedChunk] = []
    total_chunk: int = 0
    vocabulary_size: int = 0
    engine: str = ""
    elapsed_ms: int = 0


class CorpusStats(BaseModel):
    total_dokumen: int = 0
    total_chunk: int = 0
    total_karakter: int = 0
    vocabulary_size: int = 0
    vektor_dimensi: int = 0
    total_tanaman: int = 0
    total_identifikasi: int = 0
    total_pertanyaan: int = 0
    terakhir_reindex: Optional[datetime] = None
    model_rag: str = ""
    model_vision: str = ""
    engine_retrieval: str = ""
