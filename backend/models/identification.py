"""Pydantic models for the two-tier leaf identification pipeline."""

from datetime import datetime
from typing import List, Optional
import uuid

from pydantic import BaseModel, Field

from models.plants import Plant


class FeatureSet(BaseModel):
    """Ciri yang benar-benar diekstraksi dari citra oleh pipeline lokal (Pillow + numpy)."""

    image_width: int
    image_height: int
    aspect_ratio: float
    eccentricity: float
    solidity: float
    green_ratio: float
    hue_mean: float
    saturation_mean: float
    texture_contrast: float
    texture_entropy: float
    leaf_area_ratio: float
    background_distance: float


class Candidate(BaseModel):
    plant_id: Optional[str] = None
    nama_indonesia: str
    nama_latin: str
    famili: str
    image_url: str = ""
    local_score: float
    ai_score: float
    final_score: float
    verified_by_ai: bool = False


class IdentificationResult(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(
        default_factory=lambda: datetime.now().astimezone())
    filename: str
    thumbnail_data_url: str = ""
    features: FeatureSet
    candidates: List[Candidate] = []
    top_species: Candidate
    final_confidence: float
    local_confidence: float
    ai_confidence: float
    ai_agrees: bool
    ai_reasoning: str = ""
    ai_observed_features: List[str] = []
    ai_model: str = ""
    ai_species_label: str = ""
    out_of_catalog: bool = False
    local_engine: str = ""
    plant: Optional[Plant] = None
    disclaimer: str = (
        "Hasil bersifat indikatif botanis untuk keperluan edukasi. "
        "Konsumsi tanaman obat sebaiknya tetap dikonsultasikan dengan tenaga kesehatan."
    )
    processing_ms: int = 0


class IdentificationHistoryItem(BaseModel):
    id: str
    created_at: datetime
    filename: str
    thumbnail_data_url: str
    nama_indonesia: str
    nama_latin: str
    final_confidence: float
    local_confidence: float
    ai_confidence: float
    ai_agrees: bool


class IdentificationHistoryResponse(BaseModel):
    items: List[IdentificationHistoryItem] = []
    total: int = 0
    agreement_rate: float = 0.0
    avg_confidence: float = 0.0
