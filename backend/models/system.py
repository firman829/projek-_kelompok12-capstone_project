"""Models untuk panel telemetri sistem."""

from datetime import datetime
from typing import List, Optional

from pydantic import BaseModel


class CollectionCount(BaseModel):
    collection: str
    label: str
    count: int


class SpeciesCount(BaseModel):
    nama_indonesia: str
    nama_latin: str
    jumlah: int


class SystemStats(BaseModel):
    collections: List[CollectionCount] = []
    total_plants: int = 0
    total_dokumen: int = 0
    total_chunk: int = 0
    total_identifikasi: int = 0
    total_pertanyaan: int = 0
    avg_identification_ms: float = 0.0
    avg_rag_ms: float = 0.0
    agreement_rate: float = 0.0
    avg_confidence: float = 0.0
    top_species: List[SpeciesCount] = []
    model_vision: str = ""
    model_rag: str = ""
    engine_retrieval: str = ""
    vector_dimension: int = 0
    vocabulary_size: int = 0
    terakhir_reindex: Optional[datetime] = None
    llm_configured: bool = False
