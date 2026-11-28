"""Ingest dokumen ke basis pengetahuan RAG (dipakai router /knowledge dan seed.py)."""

from __future__ import annotations

from datetime import datetime
from typing import Optional
import uuid

from lib.db import db
from lib.rag import chunk_text

MIN_CHUNK_CHARS = 40


async def ingest_document(
    *,
    judul: str,
    sumber: str,
    teks: str,
    plant_id: Optional[str] = None,
    plant_nama: Optional[str] = None,
    jenis: str = "teks",
    document_id: Optional[str] = None,
    start_page: int = 1,
) -> dict:
    """Pecah `teks` menjadi chunk, simpan dokumen + chunk, kembalikan ringkasan dokumen."""
    pieces = [p for p in chunk_text(teks) if len(p) >= MIN_CHUNK_CHARS]
    if not pieces and teks.strip():
        pieces = [teks.strip()]
    doc_id = document_id or str(uuid.uuid4())
    now = datetime.now().astimezone()
    document = {
        "id": doc_id,
        "judul": judul,
        "sumber": sumber,
        "jenis": jenis,
        "plant_id": plant_id,
        "jumlah_chunk": len(pieces),
        "karakter": len(teks),
        "status": "terindeks",
        "created_at": now,
    }
    await db.documents.insert_one(document)
    if pieces:
        await db.chunks.insert_many(
            [
                {
                    "id": str(uuid.uuid4()),
                    "document_id": doc_id,
                    "plant_id": plant_id,
                    "plant_nama": plant_nama,
                    "teks": piece,
                    "sumber": sumber,
                    "halaman": start_page + index,
                    "created_at": now,
                }
                for index, piece in enumerate(pieces)
            ]
        )
    return document


async def delete_document(document_id: str) -> int:
    """Hapus dokumen beserta seluruh chunk-nya; kembalikan jumlah chunk terhapus."""
    result = await db.chunks.delete_many({"document_id": document_id})
    await db.documents.delete_one({"id": document_id})
    return int(result.deleted_count)


async def corpus_snapshot() -> tuple[list[dict], dict[str, str]]:
    """Ambil seluruh chunk + peta id dokumen -> judul untuk mesin retrieval."""
    chunks = await db.chunks.find({}).to_list(4000)
    documents = await db.documents.find({}, {"id": 1, "judul": 1}).to_list(4000)
    return chunks, {doc["id"]: doc["judul"] for doc in documents}
