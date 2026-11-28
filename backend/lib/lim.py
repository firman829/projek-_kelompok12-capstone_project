"""LLM layer: Gemini (Emergent universal key) untuk verifikasi citra & generasi jawaban RAG.

Semua pemanggilan memakai `stream_message()` (streaming adalah default library) lalu
token dikumpulkan; untuk verifikasi citra hasilnya di-parse sebagai JSON terstruktur,
untuk RAG token diteruskan ke klien melalui SSE.
"""

from __future__ import annotations

import json
import os
import re
import uuid
from typing import AsyncIterator, Iterable, Sequence

from emergentintegrations.llm.chat import (
    ImageContent,
    LlmChat,
    StreamDone,
    TextDelta,
    UserMessage,
)

VISION_MODEL = os.environ.get("VISION_MODEL", "gemini-3.1-pro-preview")
RAG_MODEL = os.environ.get("RAG_MODEL", "gemini-3-flash-preview")
ENGINE_NAME = "BM25-lexical (local, auditable)"


class LlmNotConfigured(RuntimeError):
    """EMERGENT_LLM_KEY belum tersedia di backend/.env."""


def _api_key() -> str:
    key = os.environ.get("EMERGENT_LLM_KEY", "").strip()
    if not key:
        raise LlmNotConfigured("EMERGENT_LLM_KEY belum diset di backend/.env")
    return key


async def _collect(chat: LlmChat, message: UserMessage) -> str:
    text = ""
    async for event in chat.stream_message(message):
        if isinstance(event, TextDelta):
            text += event.content
        elif isinstance(event, StreamDone):
            break
    return text


def parse_json_block(raw: str) -> dict:
    """Ambil objek JSON pertama dari keluaran model (tahan terhadap code fence / prosa)."""
    cleaned = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.+?)```", cleaned, re.S)
    if fence:
        cleaned = fence.group(1).strip()
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("tidak ada objek JSON pada keluaran model")
    return json.loads(cleaned[start: end + 1])


VISION_SYSTEM = (
    "Anda adalah ahli botani etnomedisin Nusantara. Tugas Anda memverifikasi identifikasi "
    "spesies tanaman obat berdasarkan citra daun. Jawab HANYA dengan objek JSON valid, tanpa "
    "teks tambahan, dengan skema: "
    '{"spesies_teratas": {"nama_latin": str, "nama_indonesia": str, "keyakinan": angka 0-100}, '
    '"kandidat": [{"nama_latin": str, "nama_indonesia": str, "keyakinan": angka 0-100}], '
    '"ciri_teramati": [str], "alasan": str, "catatan_ketidakpastian": str}. '
    "Nilai keyakinan harus realistis: turunkan bila morfologi daun ambigu atau kualitas citra rendah. "
    "Utamakan spesies dari daftar kandidat bila cirinya sesuai."
)


def _vision_prompt(candidates: Sequence[str], features: dict, hint: str | None = None) -> str:
    feature_lines = "\n".join(
        f"- {key}: {round(float(value), 3) if isinstance(value, (int, float)) else value}"
        for key, value in features.items()
    )
    hint_line = f"\nPetunjuk pengguna: {hint}" if hint else ""
    return (
        "Analisis citra daun ini dan tentukan spesies tanaman obatnya.\n\n"
        "Ciri morfologi hasil ekstraksi lokal (tier-1, ternormalisasi 0..1):\n"
        f"{feature_lines}\n\n"
        "Kandidat dari klasifikasi lokal (tier-1) beserta skornya:\n"
        f"{chr(10).join(candidates) if candidates else '- (tidak ada kandidat)'}{hint_line}\n\n"
        "Balas dengan JSON sesuai skema. Sertakan minimal 3 ciri visual yang Anda amati langsung "
        "(bentuk, tepi, pertulangan, warna, tekstur) dan alasan pemilihan spesies."
    )


async def vision_identify(
    image_b64: str,
    candidate_lines: Sequence[str],
    features: dict,
    hint: str | None = None,
) -> dict:
    chat = (
        LlmChat(
            api_key=_api_key(),
            session_id=f"vision-{uuid.uuid4()}",
            system_message=VISION_SYSTEM,
        )
        .with_model("gemini", VISION_MODEL)
    )
    raw = await _collect(
        chat,
        UserMessage(
            text=_vision_prompt(candidate_lines, features, hint),
            file_contents=[ImageContent(image_base64=image_b64)],
        ),
    )
    parsed = parse_json_block(raw)
    parsed["_raw"] = raw
    return parsed


RAG_SYSTEM = (
    "Anda adalah asisten apoteker herbal Nusantara. Jawab pertanyaan pengguna HANYA berdasarkan "
    "kutipan sumber bernomor yang diberikan. Aturan wajib: (1) tulis dalam bahasa Indonesia yang "
    "jelas dan ringkas; (2) sertakan penanda sitasi [1], [2] tepat setelah setiap klaim yang "
    "berasal dari sumber; (3) jangan menambah klaim di luar sumber — bila sumber tidak memuat "
    "informasinya, katakan bahwa basis pengetahuan belum mencakup hal tersebut dan sarankan "
    "konsultasi tenaga kesehatan; (4) sebutkan kontraindikasi bila relevan; (5) tutup dengan satu "
    "kalimat pengingat bahwa informasi ini edukatif, bukan pengganti resep dokter."
)


def _rag_prompt(pertanyaan: str, retrieved: Iterable[dict]) -> str:
    blocks = []
    for index, chunk in enumerate(retrieved, start=1):
        blocks.append(
            f"[{index}] {chunk['judul']} — {chunk['sumber']} (skor {chunk['skor']})\n{chunk['teks']}")
    context = "\n\n".join(blocks) if blocks else "(tidak ada kutipan relevan)"
    return f"Kutipan sumber:\n{context}\n\nPertanyaan pengguna: {pertanyaan}\n\nJawaban:"


async def stream_rag_answer(pertanyaan: str, retrieved: Sequence[dict]) -> AsyncIterator[str]:
    """Teruskan token jawaban RAG satu per satu (dipakai SSE)."""
    chat = (
        LlmChat(
            api_key=_api_key(),
            session_id=f"rag-{uuid.uuid4()}",
            system_message=RAG_SYSTEM,
        )
        .with_model("gemini", RAG_MODEL)
    )
    async for event in chat.stream_message(UserMessage(text=_rag_prompt(pertanyaan, retrieved))):
        if isinstance(event, TextDelta):
            yield event.content
        elif isinstance(event, StreamDone):
            break
