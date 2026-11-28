"""Jembatan antara koleksi Mongo dan mesin retrieval BM25 (dipakai router RAG & knowledge)."""

from __future__ import annotations

import time
from typing import Optional

from lib.db import db
from lib.rag import build_index
from models.rag import RetrievedChunk


async def retrieve_chunks(
    query: str, top_k: int = 4, plant_id: Optional[str] = None
) -> tuple[list[RetrievedChunk], int]:
    """Ambil chunk paling relevan beserta skor ternormalisasi + waktu retrieval (ms)."""
    started = time.perf_counter()
    chunks = await db.chunks.find({}).to_list(4000)
    if not chunks:
        return [], 0
    documents = await db.documents.find({}, {"id": 1, "judul": 1}).to_list(4000)
    judul_map = {doc["id"]: doc["judul"] for doc in documents}

    index = build_index(
        [
            (
                chunk["id"],
                " ".join(
                    filter(
                        None,
                        [chunk["teks"], chunk.get(
                            "plant_nama") or "", chunk.get("sumber") or ""],
                    )
                ),
            )
            for chunk in chunks
        ]
    )
    by_id = {chunk["id"]: chunk for chunk in chunks}
    results: list[RetrievedChunk] = []
    for chunk_id, score, _ in index.search(query, top_k=top_k * 2):
        chunk = by_id[chunk_id]
        boosted = score
        if plant_id and chunk.get("plant_id") == plant_id:
            boosted = min(1.0, score * 1.3)
        results.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                document_id=chunk["document_id"],
                judul=judul_map.get(
                    chunk["document_id"], "Dokumen tidak dikenal"),
                sumber=chunk.get("sumber", "-"),
                teks=chunk["teks"],
                skor=round(float(boosted), 4),
                plant_nama=chunk.get("plant_nama"),
                halaman=chunk.get("halaman", 1),
            )
        )
    results.sort(key=lambda item: item.skor, reverse=True)
    return results[:top_k], int((time.perf_counter() - started) * 1000)


def build_citations(retrieved: list[RetrievedChunk]) -> list[dict]:
    return [
        {
            "penanda": index,
            "chunk_id": chunk.chunk_id,
            "judul": chunk.judul,
            "sumber": chunk.sumber,
            "halaman": chunk.halaman,
            "kutipan": chunk.teks[:280],
            "skor": chunk.skor,
        }
        for index, chunk in enumerate(retrieved, start=1)
    ]
