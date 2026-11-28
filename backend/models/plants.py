"""Pydantic models for the Tanaman Obat Nusantara catalog."""

from datetime import datetime
from typing import List, Optional
import uuid

from pydantic import BaseModel, Field


class LeafMorphology(BaseModel):
    """Deskripsi morfologi daun (untuk monograf + referensi klasifikasi lokal)."""

    bentuk: str
    tepi: str
    ujung: str
    pangkal: str
    pertulangan: str
    ukuran: str
    warna: str
    tekstur: str


class LeafProfile(BaseModel):
    """Vektor ciri morfologi ternormalisasi (0..1) — acuan klasifikasi lokal."""

    aspect_ratio: float
    eccentricity: float
    solidity: float
    green_ratio: float
    hue_mean: float
    saturation_mean: float
    texture_contrast: float
    texture_entropy: float


class Recipe(BaseModel):
    judul: str
    dosis: str
    langkah: List[str]


class Plant(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    slug: str
    nama_indonesia: str
    nama_latin: str
    famili: str
    nama_daerah: List[str] = []
    deskripsi: str
    habitat: str
    ciri_daun: LeafMorphology
    senyawa_aktif: List[str] = []
    khasiat: List[str] = []
    kategori_terapi: List[str] = []
    bagian_digunakan: List[str] = []
    organ_target: List[str] = []
    cara_pakai: List[Recipe] = []
    kontraindikasi: List[str] = []
    peringatan_keamanan: List[str] = []
    image_url: str = ""
    leaf_profile: LeafProfile
    created_at: datetime = Field(
        default_factory=lambda: datetime.now().astimezone())


class PlantListItem(BaseModel):
    id: str
    slug: str
    nama_indonesia: str
    nama_latin: str
    famili: str
    kategori_terapi: List[str] = []
    senyawa_aktif: List[str] = []
    bagian_digunakan: List[str] = []
    ringkasan_khasiat: str
    image_url: str


class CatalogFacets(BaseModel):
    famili: List[str] = []
    kategori_terapi: List[str] = []
    bagian_digunakan: List[str] = []


class CatalogResponse(BaseModel):
    items: List[PlantListItem] = []
    total: int = 0
    facets: CatalogFacets = CatalogFacets()


class PlantDetail(BaseModel):
    plant: Plant
    jumlah_chunk: int = 0
    dokumen_terkait: List[str] = []
    tetangga_famili: List[PlantListItem] = []
    kemiripan_morfologi: List[dict] = []
    id_opsional: Optional[str] = None
