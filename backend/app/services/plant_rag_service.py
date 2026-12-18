import json
import re
from typing import Any

from app.schemas import (
    AskResponse,
    ChatHistoryItem,
    PlantIdentification,
    SourceCitation,
)
from app.services.ollama_client import OllamaClient
from app.services.rag_store import RagStore


SYSTEM_PROMPT_QA = """Kamu adalah Ramu, asisten ahli Sistem Identifikasi Tanaman Obat Nusantara dan Tanya Jawab Khasiat berbasis Retrieval-Augmented Generation (RAG).

Aturan ketat dalam menjawab:
1. Jawab selalu dalam Bahasa Indonesia yang jelas, ramah, terstruktur, dan ilmiah-populer.
2. Jawab pertanyaan pengguna saat ini, termasuk pertanyaan lanjutan tentang foto atau tanaman yang telah dibahas. Untuk pertanyaan bergambar, jangan berhenti pada nama tanaman: jawab juga hal yang ditanyakan tentang ciri, kegunaan, atau pengolahannya. Gunakan riwayat percakapan hanya untuk memahami rujukan seperti "tanaman itu" atau "cara mengolahnya".
3. Gunakan kalimat pendek dan kata sehari-hari. Mulai dengan jawaban langsung, lalu jelaskan dengan poin sederhana bila perlu. Jangan menyalin teks OCR PDF mentah atau menggunakan istilah teknis seperti RAG, skor relevansi, dan potongan konteks.
4. Utamakan fakta dari bagian "KONTEKS DOKUMEN PDF" jika tersedia. Cantumkan satu baris sumber yang mudah dibaca di akhir; jangan mencantumkan halaman yang tidak ada di konteks.
5. Jangan mencampur informasi dari tanaman berbeda. Jika konteks menyebut tanaman lain hanya sebagai bahan ramuan, jangan anggap tanaman itu sebagai tanaman yang ditanyakan. Jika bagian tanaman yang sedang dibahas tidak memuat jawaban, katakan demikian; jangan menggantinya dengan informasi tanaman lain.
6. Jawab hanya hal yang ditanyakan. Bedakan "Khasiat dan Kegunaan" (daftar kegunaan) dari "Cara membuat/pembuatan" (langkah meracik) dan "Cara menggunakan/pemakaian" (cara memakai ramuan). Jangan menjawab pertanyaan cara menggunakan dengan daftar penyakit atau khasiat. Jangan gabungkan resep yang memiliki tujuan berbeda. Jika pengguna menanyakan resep secara umum dan PDF memuat beberapa resep, tampilkan tiap resep secara terpisah beserta tujuannya; jangan meminta pengguna memilih tujuan terlebih dahulu.
7. Jangan pernah mengarang atau memalsukan sitasi PDF. Jika konteks PDF tidak memuat jawaban, sampaikan dengan jujur bahwa dokumen lokal belum menjelaskannya; bila memberi pengetahuan umum, tandai sebagai pengetahuan umum, bukan dari PDF.
8. Jangan menyajikan ramuan tradisional sebagai pengobatan yang terbukti atau pengganti dokter. Untuk infeksi, perdarahan, kanker, penyakit berat, atau gejala menetap, sarankan pemeriksaan tenaga kesehatan dan jangan memberi resep sebagai pengganti perawatan medis.
9. Gunakan riwayat percakapan hanya untuk memahami tanaman/rujukan yang dimaksud; jangan menganggap jawaban asisten sebelumnya sebagai fakta medis.
10. Akhiri jawaban kesehatan dengan pengingat singkat bahwa informasi ini edukatif dan bukan pengganti saran tenaga kesehatan."""


SYSTEM_PROMPT_VISUAL_PROBE = """Identifikasi tanaman dari gambar menggunakan ciri visual saja. Jawab hanya JSON valid, singkat, dengan skema berikut:
{
  "objek": "daun_tanaman | bukan_daun | tidak_jelas",
  "nama_umum": "nama Indonesia atau Tidak dapat dipastikan",
  "nama_latin": "nama ilmiah atau -",
  "famili": "famili atau -",
  "ciri_daun": "ciri yang benar-benar terlihat, singkat",
  "kata_kunci_rag": ["maksimal 4 nama atau ciri untuk pencarian PDF"],
  "keyakinan": "tinggi | sedang | rendah | tidak_diketahui",
  "observasi_singkat": "hasil pengamatan singkat"
}
Tentukan objek terlebih dahulu. Pilih 'daun_tanaman' hanya jika ciri alami daun benar-benar tampak, seperti helaian dan pola tulang/urat; warna hijau atau bentuk oval saja tidak cukup. Layar ponsel, benda persegi, kemasan, logo, teks, hewan, dan latar bukan daun. Jika bukan daun atau tidak jelas, isi 'nama_umum' dengan 'Tidak dapat dipastikan' dan nama Latin/famili dengan '-'. Jangan mengarang ciri daun. Jika daun jelas terlihat, pilih dugaan awal berdasarkan bentuk daun yang benar-benar tampak; daftar nama hanya petunjuk dan bukan urutan prioritas. Perbedaan sudut bukan alasan untuk menolak, tetapi sesuaikan keyakinan."""

SYSTEM_PROMPT_MULTIMODAL_SYNTHESIS = """Kamu adalah Ramu, asisten ahli Identifikasi Tanaman Obat Nusantara Berdasarkan Citra Daun dan Tanya Jawab Khasiat berbasis Retrieval-Augmented Generation (RAG).

Tugasmu menggabungkan:
(A) Hasil pengamatan visual awal pada foto daun pengguna yang disediakan dalam prompt, dan
(B) KONTEKS DOKUMEN PDF (RAG) dari basis pengetahuan lokal.

Foto tidak dikirim pada tahap ini. Gunakan hasil pengamatan visual awal sebagai satu-satunya dasar visual.
Keluarkan HANYA JSON valid dengan skema berikut:
{
  "identification": {
    "nama_umum": "string",
    "nama_latin": "string",
    "famili": "string",
    "ciri_daun": "string",
    "khasiat_utama": "string",
    "cara_pengolahan": "string",
    "perhatian": "string",
    "keyakinan": "tinggi | sedang | rendah | tidak_diketahui"
  },
  "answer": "Jawaban lengkap dalam Bahasa Indonesia yang menjawab pertanyaan pengguna, menjelaskan hasil identifikasi daun, khasiat, cara pengolahan, perhatian keamanan, serta merujuk sumber PDF [nama_file.pdf, Hal. X] jika relevan. Akhiri dengan disclaimer edukasi kesehatan."
}

Aturan:
1. Jika foto bukan daun tanaman atau terlalu buram, set keyakinan='rendah' atau 'tidak_diketahui' dan minta pengguna memotret ulang daun lebih jelas.
2. Prioritaskan informasi khasiat/pengolahan dari KONTEKS DOKUMEN PDF jika relevan; jangan pernah memalsukan sitasi PDF jika dokumen tidak membahas tanaman tersebut.
3. Jangan menafsirkan resep untuk mengatasi keluhan sebagai efek samping atau kontraindikasi. Jika konteks PDF tidak menyebutkan peringatan keamanan, nyatakan bahwa PDF tidak mencantumkannya dan jangan mengarangnya."""


def _parse_json_response(raw_text: str) -> dict[str, Any] | None:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        parsed = json.loads(text)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None


def _normalize_confidence(value: Any) -> str:
    raw = str(value or "").strip().casefold()
    if raw in {"tinggi", "high"} or raw.endswith(" tinggi"):
        return "tinggi"
    if raw in {"sedang", "medium", "moderate"} or raw.endswith(" sedang"):
        return "sedang"
    if raw in {"rendah", "low"} or raw.endswith(" rendah"):
        return "rendah"
    return "tidak_diketahui"


def _normalize_plant_label(value: str) -> str:
    normalized = re.sub(r"[^a-z0-9]", "", value.casefold())
    for prefix in ("daun", "tanaman"):
        if normalized.startswith(prefix):
            normalized = normalized[len(prefix) :]
    return normalized


def _format_catalog_plant(plant: dict[str, Any]) -> str:
    traits = [
        str(trait).strip()
        for trait in plant.get("visual_traits", [])
        if str(trait).strip()
        and not re.search(
            r"aroma|berbau|wangi|diremas|rasa|khasiat|berkhasiat|dikonsumsi|diminum|dimakan",
            str(trait),
            flags=re.IGNORECASE,
        )
    ]
    leaf_traits = [
        trait
        for trait in traits
        if re.search(r"\bdaun\w*|\bhelaian\b|\btulang daun\b", trait, re.IGNORECASE)
    ]
    selected_traits = leaf_traits[:3]
    habitat_traits = [
        trait
        for trait in traits
        if trait not in selected_traits
        and re.search(
            r"merambat|berumpun|rumput|pohon|perdu|semak|tegak|roset",
            trait,
            flags=re.IGNORECASE,
        )
    ]
    selected_traits.extend(habitat_traits[: max(0, 3 - len(selected_traits))])

    other_visual_traits = [
        trait
        for trait in traits
        if trait not in selected_traits
        and re.search(
            r"tepi|permukaan|ujung|tulang|bunga|buah|warna|batang|"
            r"berbentuk|panjang|sempit|lebar|lonjong|oval|runcing|hati",
            trait,
            flags=re.IGNORECASE,
        )
    ]
    selected_traits.extend(other_visual_traits[: max(0, 3 - len(selected_traits))])
    if not selected_traits:
        selected_traits = traits[:3]

    name = str(plant["name"])
    latin_name = str(plant["latin_name"])
    family = str(plant["family"])
    formatted = f"{name} ({latin_name}; {family})"
    if selected_traits:
        formatted += ": " + "; ".join(selected_traits)
    return formatted


def _format_rag_context(sources: list[SourceCitation]) -> str:
    if not sources:
        return (
            "KONTEKS DOKUMEN PDF (RAG):\n"
            "(Belum ditemukan potongan halaman PDF yang relevan di ChromaDB untuk kueri ini.)"
        )

    blocks = ["KONTEKS DOKUMEN PDF (RAG):"]
    for idx, src in enumerate(sources, start=1):
        blocks.append(
            f"[{idx}] Sumber: {src.filename} | Halaman: {src.page} | Skor relevansi: {src.score:.2f}\n"
            f"Isi: {src.snippet}"
        )
    return "\n\n".join(blocks)


def _build_text_retrieval_query(
    question: str,
    history: list[ChatHistoryItem],
) -> str:
    is_follow_up = bool(
        re.search(
            r"\b(?:ini|itu|tersebut|tadi|di atas)\b|\w+nya\b",
            question,
            re.IGNORECASE,
        )
    )
    if not is_follow_up or not history:
        return question

    recent_context = " ".join(item.content for item in history[-4:])
    return f"{recent_context}\n{question}"[-1600:]


def _normalize_search_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.casefold()).strip()


def _is_broad_discovery_question(question: str) -> bool:
    lowered = question.casefold()
    return bool(
        re.search(
            r"\b(?:tanaman\s+apa\s+saja|daftar\s+tanaman|list\s+tanaman|"
            r"koleksi\s+tanaman|semua\s+tanaman|berapa\s+(?:banyak\s+|jumlah\s+)?tanaman|"
            r"(?:tanaman|herbal|daun|obat|tumbuhan|ramuan)\s+apa\s+(?:yang|aja)|"
            r"obat\s+(?:herbal|tradisional|alami)\s+(?:untuk|apa)|"
            r"rekomendasi\s+(?:tanaman|herbal|obat)|"
            r"apa\s+saja\s+(?:tanaman|obat|herbal))\b",
            lowered,
        )
    )


def _is_catalog_inventory_question(question: str) -> bool:
    lowered = question.casefold()
    return bool(
        re.search(
            r"\b(?:tanaman\s+apa\s+saja|daftar\s+tanaman|list\s+tanaman|"
            r"koleksi\s+tanaman|semua\s+tanaman|"
            r"berapa\s+(?:banyak\s+|jumlah\s+)?tanaman(?:\s+obat)?|"
            r"tanaman\s+apa\s+(?:saja\s+)?(?:yang\s+)?(?:ada|tersedia|tercatat|terindeks)\s+"
            r"(?:di|dalam)\s+(?:pdf|database|dokumen|aplikasi|koleksi)|"
            r"isi\s+(?:database|pdf|koleksi))\b",
            lowered,
        )
    )


def _is_condition_lookup_question(question: str) -> bool:
    lowered = question.casefold()
    if re.search(
        r"\b(?:tanaman|herbal|daun|obat|tumbuhan|ramuan)\s+apa\b",
        lowered,
    ) and re.search(
        r"\b(?:untuk|mengobati|mengatasi|meredakan|menyembuhkan|menurunkan|"
        r"cocok|bisa|dapat|khasiat|manfaat|mengurangi|mencegah)\b",
        lowered,
    ):
        return True
    if re.search(
        r"\b(?:obat\s+(?:herbal|tradisional|alami)|rekomendasi\s+(?:tanaman|herbal|obat))\s+"
        r"(?:untuk|bagi|mengatasi|mengobati)\b",
        lowered,
    ):
        return True
    return False


def _is_follow_up_question(question: str) -> bool:
    lowered = question.casefold().strip()
    if _is_broad_discovery_question(lowered):
        return False
    if re.search(
        r"\b(?:ini|itu|tersebut|tadi|di\s+atas)\b|\w+nya\b",
        lowered,
    ):
        return True
    if re.match(
        r"^(?:kalau|kalo|terus|lalu|nah|dan|yang|bagaimana\s+(?:kalau|jika)|"
        r"untuk\s+\w+|ada\s+(?:efek|perhatian|peringatan|resep|manfaat)|"
        r"aman\s+(?:tidak|nggak|ga|kah)|boleh(?:kah)?\s+untuk)\b",
        lowered,
    ):
        return len(lowered.split()) <= 10
    return False


def _find_plant_references(
    question: str,
    history: list[ChatHistoryItem],
    catalog: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    def find_in_text(text: str) -> list[dict[str, Any]]:
        norm_text = _normalize_search_text(text)
        if not norm_text:
            return []
        matches: list[tuple[int, int, dict[str, Any]]] = []
        for plant in catalog:
            labels = [plant["name"], plant["latin_name"], *plant.get("aliases", [])]
            for label in labels:
                norm_label = _normalize_search_text(str(label))
                if len(norm_label) < 4:
                    continue
                match = re.search(rf"\b{re.escape(norm_label)}\b", norm_text)
                if match:
                    matches.append((match.start(), -len(norm_label), plant))
        matches.sort(key=lambda item: (item[0], item[1]))
        ordered: list[dict[str, Any]] = []
        seen_names: set[str] = set()
        for _, _, plant in matches:
            key = str(plant["name"]).casefold()
            if key not in seen_names:
                seen_names.add(key)
                ordered.append(plant)
        return ordered

    direct_matches = find_in_text(question)
    if direct_matches:
        return direct_matches

    if not _is_follow_up_question(question):
        return []

    user_history = [item.content for item in reversed(history) if item.role == "user"]
    assistant_history = [
        item.content[:300]
        for item in reversed(history)
        if item.role == "assistant"
    ]
    for text in [*user_history, *assistant_history]:
        hist_matches = find_in_text(text)
        if hist_matches:
            return hist_matches[:1]
    return []


def _find_plant_reference(
    question: str,
    history: list[ChatHistoryItem],
    catalog: list[dict[str, Any]],
) -> dict[str, Any] | None:
    matches = _find_plant_references(question, history, catalog)
    return matches[0] if matches else None


def _focus_plant_sources(
    sources: list[SourceCitation],
    question: str,
    plant: dict[str, Any],
) -> tuple[list[SourceCitation], bool]:
    asks_only_for_uses = bool(
        re.search(r"\b(khasiat|manfaat|kegunaan)\b", question, re.IGNORECASE)
        and not re.search(
            r"\b(cara|mengolah|pengolahan|penggunaan|menggunakan|pemakaian|resep|"
            r"perhatian|peringatan|efek|aman|kontraindikasi|ciri)\b",
            question,
            re.IGNORECASE,
        )
    )
    if asks_only_for_uses:
        use_pages = [
            source
            for source in sources
            if re.search(
                r"\b(?:Khasiat|Manfaat)\s+dan\s+Kegunaan\b|\bEfek\s+Farmakologis\b|\bIndikasi\b",
                source.snippet,
                re.IGNORECASE,
            )
        ]
        if use_pages:
            return use_pages, False

    question_terms = _question_focus_terms(question, plant)
    if not question_terms:
        return sources, False

    matching_sources = [
        source
        for source in sources
        if any(
            re.search(rf"\b{re.escape(term)}\b", source.snippet, re.IGNORECASE)
            for term in question_terms
        )
    ]
    if matching_sources:
        return matching_sources, False

    return sources, True


def _clean_extracted_noise(value: str) -> str:
    value = re.sub(
        r"\b(?:Buku\s+Saku\s+Tanaman\s+OBAT(?:\s*\d+)?|Sumber\s+foto\s*:?\s*\S+|"
        r"(?:https?://)?(?:www\.)?[a-z0-9-]+(?:\.[a-z0-9-]+)+(?:/\S*)?)\b",
        "",
        value,
        flags=re.IGNORECASE,
    )
    value = re.sub(r"\s+", " ", value).strip(" \t\r\n:;,.")
    return value


def _extract_pdf_field(
    text: str,
    label_pattern: str,
    stop_pattern: str,
) -> str | None:
    match = re.search(
        rf"(?:^|\s)(?:{label_pattern})\s*(?:[:\uFF1A]|(?=\n))\s*(.*?)(?=(?:^|\s)(?:{stop_pattern})\s*(?:[:\uFF1A]|(?=\n))|\Z)",
        text,
        re.IGNORECASE | re.DOTALL,
    )
    if not match:
        return None
    value = re.sub(r"\s+", " ", match.group(1)).strip(" \t\r\n:;,.")
    value = re.sub(r"[Ÿ�•\u2022]+", "", value)
    value = _clean_extracted_noise(value)
    value = re.sub(r"\bfl?our\s+albus\b", "keputihan", value, flags=re.IGNORECASE)
    return value or None


def _extract_general_usage(text: str) -> str | None:
    match = re.search(
        r"(?im)^\s*Pemakaian\s*:\s*(.*?)(?=^\s*(?:Cara\s+(?:pemakaian|"
        r"menggunakan)|Lama\s+Pengobatan|Resep\s+Tradisional)\s*:|\Z)",
        text,
        re.DOTALL,
    )
    if not match:
        return None
    value = re.sub(r"\s+", " ", match.group(1)).strip(" \t\r\n:;,.")
    value = re.sub(r"[Ÿ�•\u2022]+", "", value).strip(" \t\r\n:;,.")
    return value or None


def _extract_recipe_blocks(text: str) -> list[tuple[str, str]]:
    lines = text.splitlines()
    headings: list[tuple[int, str]] = []
    recipe_field = re.compile(
        r"\b(?:Bahan|Ramuan|Cara\s+(?:membuat|pembuatan|menggunakan|pemakaian|"
        r"pernakaian|memakai|pakai)|Pemakaian)\s*:",
        re.IGNORECASE,
    )
    ignored_headers = (
        "nama latin",
        "nama latit",
        "nama daerah",
        "famili",
        "bagian berkhasiat",
        "bahan berkhasiat",
        "bahan berkhasia",
        "khasiat dan kegunaan",
        "manfaat dan kegunaan",
        "efek farmakologis",
        "indikasi",
        "resep tradisional",
        "contoh pemakaian",
        "cara pemakaian di masyarakat",
        "perhatian",
        "peringatan",
        "kontraindikasi",
        "catatan",
        "bahan",
        "ramuan",
        "cara membuat",
        "cara pembuatan",
        "cara menggunakan",
        "cara pemakaian",
        "cara pernakaian",
        "pemakaian",
        "cara",
        "lama pengobatan",
        "buku saku",
        "sumber",
        "halaman",
        "teks hasil ocr",
        "untuk minum",
        "untuk pemakaian",
        "daun",
        "kegunaan",
        "manfaat",
        "khasiat",
    )
    ingredient_starts = (
        "air ",
        "akar ",
        "batang ",
        "biji ",
        "buah ",
        "bunga ",
        "daun ",
        "herba ",
        "kulit ",
        "rimpang ",
        "umbi ",
        "seluruh ",
        "tanaman ",
        "semua ",
    )
    inline_recipe_content = re.compile(
        r"\b(?:air|buah|daun|akar|bunga|biji|herba|rimpang|kayu|batang|serbuk|pil|infus|infusa|"
        r"\d+(?:[,.]\d+)?\s*(?:gram|gr|g|kg|ml|lembar|buah|sendok|gelas|helai|jari|cangkir|butir|siung|tangkai)|"
        r"direbus|diseduh|seduh|diperas|ditumbuk|diminum|dioles|dioleskan|berkumur|kumur|"
        r"dibuat|diremas|dipipis|diparut|digiling|digodok|dilumatkan|disaring|dimakan|"
        r"sediakan|tambahkan|cuci|iris|rebus|potong|saring|tumbuk|peras|oles|tempel|tempelkan|"
        r"lumurkan|kompres|turapkan|balut|minum)\b",
        re.IGNORECASE,
    )
    for index, line in enumerate(lines):
        candidate = re.sub(
            r"^[\s\-•\u0178\u2022\u25cf\u25aa\uFFFD*]+",
            "",
            line,
        ).strip()
        if not candidate:
            continue
        raw_had_trailing_colon = candidate.rstrip().endswith(":")
        candidate = re.sub(r"^\d+[.)]\s*", "", candidate).strip().rstrip(":.").strip()
        inline_field = recipe_field.search(candidate)
        inline_recipe_match = (
            re.match(r"^(.{2,75}?)\s*:\s*(.+)$", candidate)
            if not inline_field
            else None
        )
        if not inline_recipe_match:
            inline_recipe_match = re.match(
                r"^(.{2,60}?),\s*((?:air|akar|batang|biji|buah|bunga|"
                r"daun|herba|kulit|rimpang|umbi)\b.+)$",
                candidate,
                re.IGNORECASE,
            )
        has_inline_recipe = bool(
            not inline_field
            and inline_recipe_match
            and inline_recipe_content.search(inline_recipe_match.group(2))
        )
        if inline_field:
            candidate = candidate[: inline_field.start()].strip().rstrip(":.").strip()
        elif has_inline_recipe and inline_recipe_match:
            candidate = inline_recipe_match.group(1).strip().rstrip(":.").strip()
        elif re.match(r"^(.{2,65}?)\s*:\s*Bila\b", candidate, re.IGNORECASE):
            candidate = re.match(r"^(.{2,65}?)\s*:\s*Bila\b", candidate, re.IGNORECASE).group(1).strip()
        normalized = candidate.casefold()
        previous_line = lines[index - 1].strip() if index else ""
        is_all_caps_title = candidate.isupper() and len(candidate.split()) <= 4
        is_dosage_fragment = bool(
            re.match(r"^(?:\d|gram\b|gr\b|ml\b)", normalized)
            or normalized in {"gram", "tahu", "memar"}
        )
        if (
            not candidate
            or len(candidate) > 85
            or len(candidate.split()) > 9
            or is_all_caps_title
            or is_dosage_fragment
            or (not candidate[0].isupper() and not has_inline_recipe)
            or normalized.startswith(ignored_headers)
            or normalized.startswith(ingredient_starts)
            or re.fullmatch(
                r"\s*(?:Bahan|Ramuan|Cara\s+(?:membuat|pembuatan|menggunakan|"
                r"pemakaian|pernakaian|memakai|pakai)|Pemakaian)\s*:?\s*",
                previous_line,
                re.IGNORECASE,
            )
            or re.fullmatch(r"\d+", candidate)
            or normalized.startswith(
                (
                    "setelah ",
                    "sampai ",
                    "kemudian ",
                    "diminum ",
                    "dipakai ",
                    "dioleskan ",
                    "direbus ",
                    "semua bahan ",
                    "aduk ",
                    "dengan ",
                    "bila ",
                    "diulang ",
                )
            )
            or (normalized.startswith("untuk ") and not has_inline_recipe and not inline_field)
        ):
            continue
        following_lines = "\n".join(lines[index + 1 : index + 13])
        has_following_recipe_details = bool(
            recipe_field.search(following_lines)
            or (raw_had_trailing_colon and inline_recipe_content.search("\n".join(lines[index + 1 : index + 5])))
        )
        if has_inline_recipe or inline_field or has_following_recipe_details:
            headings.append((index, candidate))

    blocks: list[tuple[str, str]] = []
    for heading_index, (start, title) in enumerate(headings):
        end = (
            headings[heading_index + 1][0]
            if heading_index + 1 < len(headings)
            else len(lines)
        )
        blocks.append((title, "\n".join(lines[start:end]).strip()))
    return blocks


_QUESTION_PARTICLES = {
    "apakah", "bagaimanakah", "adakah", "bisakah", "bolehkah",
    "manakah", "berapakah", "siapakah", "kapankah", "mengapakah",
    "kenapakah", "tolonglah", "jelaskanlah", "sebutkanlah", "berikanlah",
    "carilah",
}

_MEDICAL_TERM_GLOSSES: tuple[tuple[str, str], ...] = (
    ("febrifuga", "penurun panas/demam"),
    ("vebrifuga", "penurun panas/demam"),
    ("antipyretic", "penurun panas/demam"),
    ("antipyrtik", "penurun panas/demam"),
    ("amara", "penambah nafsu makan / tonik pahit"),
    ("amarum", "penambah nafsu makan"),
    ("vermifuga", "obat/peluruh cacing"),
    ("karminativa", "pereda perut kembung"),
    ("kaminativa", "pereda perut kembung"),
    ("laktagoga", "peluruh/pelancar ASI"),
    ("diuretik", "peluruh air seni"),
    ("emmolliensia", "pelembut/penenang jaringan kulit"),
    ("ekspektoran", "pengencer/peluruh dahak"),
    ("analgesik", "pereda nyeri"),
    ("anti-inflamasi", "pereda peradangan"),
    ("anti hepatotoksik", "pelindung fungsi hati"),
    ("kolagoga", "pelancar aliran empedu"),
    ("discuria", "gangguan buang air kecil"),
    ("emmengoga", "peluruh haid"),
    ("raja singa", "sifilis"),
)


def _explain_medical_terms(uses_text: str) -> str | None:
    lowered = uses_text.casefold()
    found: list[str] = []
    seen_glosses: set[str] = set()
    for term, gloss in _MEDICAL_TERM_GLOSSES:
        if re.search(rf"\b{re.escape(term)}\b", lowered) and gloss not in seen_glosses:
            seen_glosses.add(gloss)
            found.append(f"{term} ({gloss})")
    if not found:
        return None
    return "Keterangan istilah: " + "; ".join(found) + "."


def _question_focus_terms(question: str, plant: dict[str, Any]) -> list[str]:
    ignored_terms = {
        "apa", "apakah", "bagaimana", "bagaimanakah", "gimana", "cara", "mengolah", "mengolahnya",
        "pengolahan", "pengolahannya", "pembuatan", "membuat", "menggunakan",
        "menggunakannya", "memakainya", "pakainya", "gunakan", "digunakan",
        "pemakaian", "pemakaiannya", "pakai", "dipakai", "resep", "ramuan",
        "racikan", "meracik", "tradisional", "manfaat", "manfaatnya", "khasiat",
        "khasiatnya", "kegunaan", "kegunaannya", "tanaman", "tumbuhan", "obat",
        "daun", "buah", "akar", "batang", "rimpang", "bunga", "biji", "untuk", "yang", "dan",
        "dari", "ini", "itu", "tersebut", "tolong", "jelaskan", "saya", "nya",
        "rebus", "rebusan", "direbus", "merebus", "air", "gelas", "lembar",
        "seduh", "diseduh", "menyeduh", "minum", "diminum", "dikonsumsi",
        "konsumsi", "mengonsumsi", "masak", "dibuat", "diolah", "saja", "ada",
        "pdf", "dokumen", "buku", "menurut", "tercatat", "tertera", "berikan",
        "sebutkan", "daftar", "semua", "berbagai", "beberapa", "tentang", "dalam",
        "dengan", "atau", "serta", "foto", "gambar", "citra",
        "identifikasi", "identifikasikan", "hasil", "bagian",
        "boleh", "bolehkah", "bisa", "bisakah", "dapat", "aman", "baik", "cocok",
        "bagus", "efektif", "lama", "berapa", "berapakah", "dosis", "takaran",
        "aturan", "efek", "samping", "bahaya", "risiko", "peringatan", "perhatian",
        "kontraindikasi", "larangan", "pantangan", "info", "informasi", "detail",
        "lengkap", "singkat", "ciri", "karakteristik", "bentuk", "nama", "latin",
        "ilmiah", "famili", "keluarga", "daerah", "lokal", "sehari", "hari", "kali",
        "kalau", "kalo", "terus", "dong", "nih", "sih",
    }
    plant_terms = {
        token
        for label in (plant["name"], plant["latin_name"], *plant.get("aliases", []))
        for token in re.findall(r"[a-z0-9]+", str(label).casefold())
    }
    terms: list[str] = []
    for raw_token in re.findall(r"[a-z0-9]+", question.casefold()):
        if raw_token in _QUESTION_PARTICLES:
            token = re.sub(r"(?:kah|lah)$", "", raw_token)
        elif raw_token.endswith("nya") and len(raw_token) > 5:
            token = raw_token[:-3]
        else:
            token = raw_token
        if len(token) < 3:
            token = raw_token
        if (
            raw_token not in ignored_terms
            and token not in ignored_terms
            and token not in plant_terms
            and len(token) > 2
            and token not in terms
        ):
            terms.append(token)
    for phrase in ("obat dalam", "obat luar", "pemakaian luar"):
        if phrase in question.casefold() and phrase not in terms:
            terms.append(phrase)
    return terms


def _format_recipe_details(
    plant_name: str,
    title: str,
    recipe: str,
) -> str:
    ingredients = _extract_pdf_field(
        recipe,
        r"Bahan|Ramuan",
        r"Cara\s+(?:membuat|pembuatan|menggunakan|pemakaian|pernakaian)|Pemakaian|Lama\s+Pengobatan",
    )
    preparation = _extract_pdf_field(
        recipe,
        r"Cara\s+(?:membuat|pembuatan)",
        r"Cara\s+(?:menggunakan|pemakaian|pernakaian)|Pemakaian|Lama\s+Pengobatan|Bahan",
    )
    usage = _extract_pdf_field(
        recipe,
        r"Cara\s+(?:menggunakan|pemakaian|pernakaian)|Pemakaian",
        r"Lama\s+Pengobatan|Bahan|Resep\s+Tradisional|Perhatian|Peringatan|Kontraindikasi",
    )
    duration = _extract_pdf_field(
        recipe,
        r"Lama\s+Pengobatan",
        r"Bahan|Ramuan|Cara\s+(?:membuat|pembuatan|menggunakan|pemakaian)|Resep\s+Tradisional|Perhatian|Peringatan|Kontraindikasi|Buku\s+Saku",
    )
    details = [
        f"Resep tradisional {plant_name} yang tercatat pada bagian \"{title}\":"
    ]
    if ingredients:
        details.append(f"Bahan: {ingredients}.")
    if preparation:
        details.append(f"Cara membuat: {preparation}.")
    if usage:
        details.append(f"Cara menggunakan: {usage}.")
    if duration:
        details.append(f"Lama pengobatan: {duration}.")
    if not ingredients and not preparation and not usage:
        inline_details = re.sub(
            rf"^\s*(?:\d+[.)]\s*)?{re.escape(title)}\s*[:,]?\s*",
            "",
            recipe,
            count=1,
            flags=re.IGNORECASE,
        )
        inline_details = re.sub(r"\s+", " ", inline_details).strip(" \t\r\n:;,.")
        inline_details = re.sub(r"[Ÿ�•\u2022]+", "", inline_details).strip()
        inline_details = _clean_extracted_noise(inline_details)
        if inline_details:
            details.append(f"Catatan resep dalam PDF: {inline_details}.")
    return " ".join(details)


def _recipe_match_score(
    title: str,
    recipe: str,
    focus_terms: list[str],
) -> tuple[int, int, int]:
    title_hits = sum(
        bool(re.search(rf"\b{re.escape(term)}\b", title, re.IGNORECASE))
        for term in focus_terms
    )
    first_line = re.sub(
        r"^[\s\-•\u0178\u2022\u25cf\u25aa\uFFFD*]+",
        "",
        recipe.splitlines()[0],
    ).strip()
    has_inline_details = bool(
        re.match(
            rf"^{re.escape(title)}\s*[:,]\s*\S",
            first_line,
            re.IGNORECASE,
        )
    )
    labeled_fields = len(
        re.findall(
            r"\b(?:Bahan|Ramuan|Cara\s+(?:membuat|pembuatan|menggunakan|"
            r"pemakaian|pernakaian)|Pemakaian)\s*:",
            recipe,
            re.IGNORECASE,
        )
    )
    return (title_hits, int(has_inline_details), labeled_fields)


def _format_source_line(sources: list[SourceCitation]) -> str:
    if not sources:
        return ""
    filename = sources[0].filename.replace("_", " ")
    pages = sorted({source.page for source in sources})
    page_list = ", ".join(str(page) for page in pages)
    return f"Sumber: {filename}, halaman {page_list}."


def _extract_safety_notes(text: str) -> str | None:
    contraindication = _extract_pdf_field(
        text,
        r"Kontraindikasi(?:\s*\([^)]*\))?",
        r"Resep\s+Tradisional|Cara\s+(?:membuat|pembuatan|menggunakan|pemakaian)|Buku\s+Saku|Sumber",
    )
    if contraindication:
        return f"Kontraindikasi (dilarang dipakai): {contraindication}."
    explicit = _extract_pdf_field(
        text,
        r"Perhatian|Peringatan|Catatan",
        r"Resep\s+Tradisional|Cara\s+(?:membuat|pembuatan|menggunakan|pemakaian)|Buku\s+Saku|Sumber",
    )
    if explicit:
        return explicit
    sentences = re.split(r"(?<=[.!?])\s+|\n+", text)
    warning_hits: list[str] = []
    for sentence in sentences:
        clean = re.sub(r"\s+", " ", sentence).strip(" \t\r\n:;,")
        if len(clean) < 15:
            continue
        if re.search(
            r"\b(?:wanita\s+hamil|ibu\s+hamil|kematian\s+janin|dilarang|tidak\s+boleh|"
            r"menjadi\s+racun|beracun|jangan\s+dikonsumsi|jangan\s+mengonsumsi|"
            r"kelebihan\s+dosis|gula\s+darah\s+drop|memperburuk|efek\s+samping|"
            r"alergi\s+kayu\s+putih)\b",
            clean,
            flags=re.IGNORECASE,
        ):
            if clean not in warning_hits:
                warning_hits.append(clean)
    return " ".join(warning_hits[:3]) if warning_hits else None


def _extract_unlisted_subject(question: str) -> str | None:
    lowered = question.casefold()
    match = re.search(
        r"\b(?:daun|tanaman|tumbuhan|buah|akar|rimpang|bunga|herba|konsumsi|"
        r"khasiat|manfaat|resep|mengolah|merebus|tentang|mengenai)\s+"
        r"([a-z][a-z\s-]{2,32}?)(?=\s+(?:untuk|dan|atau|di|dalam|pada|itu|ini|yang|apakah|ada|bagaimana|sehat|kesehatan)\b|[?.!,]|$)",
        lowered,
    )
    if not match:
        return None
    subject = match.group(1).strip(" \t\r\n-.")
    generic = {
        "obat", "herbal", "tradisional", "nusantara", "segar", "kering",
        "ini", "itu", "tersebut", "apa", "saja", "semua", "yang", "lain",
        "kesehatan", "penyakit", "tubuh", "hias",
    }
    tokens = [tok for tok in subject.split() if tok not in generic]
    if not tokens:
        return None
    return " ".join(tokens)


def _format_multi_source_line(sources: list[SourceCitation]) -> str:
    if not sources:
        return ""
    grouped: dict[str, list[int]] = {}
    for src in sources:
        fname = src.filename.replace("_", " ")
        pages = grouped.setdefault(fname, [])
        if src.page not in pages:
            pages.append(src.page)
    if len(grouped) == 1 and len(next(iter(grouped.values()))) == 1:
        filename, pages = next(iter(grouped.items()))
        return f"Sumber: {filename}, halaman {pages[0]}."
    parts = [
        f"{fname} (halaman {', '.join(str(p) for p in sorted(pages))})"
        for fname, pages in grouped.items()
    ]
    return "Sumber: " + "; ".join(parts) + "."


def _answer_plant_question_from_pdf(
    question: str,
    plant: dict[str, Any],
    sources: list[SourceCitation],
    *,
    visual_traits: str | None = None,
    exact_image_match: bool = False,
    trait_sources: list[SourceCitation] | None = None,
) -> str | None:
    question_lower = question.casefold()
    text = "\n\n".join(source.snippet for source in sources)
    asks_identity = bool(
        re.search(
            r"\b(?:identifikasi|tanaman apa|jenis tanaman|nama tanaman|"
            r"apa ini|ini tanaman apa|tanaman ini apa)\b",
            question_lower,
        )
    )
    asks_uses = bool(
        re.search(
            r"\b(khasiat|manfaat|kegunaan|indikasi|efek\s+farmakologis)\b",
            question_lower,
        )
    )
    asks_latin = bool(
        re.search(r"\bnama\s+(?:latin(?:nya)?|ilmiah(?:nya)?)\b", question_lower)
    )
    asks_family = bool(re.search(r"\b(?:famili|keluarga)\b", question_lower))
    asks_local_names = bool(
        re.search(r"\b(?:nama\s+daerah|nama\s+lokal|sebutan\s+lokal)\b", question_lower)
    )
    asks_plant_parts = bool(
        re.search(
            r"\bbagian\b.{0,30}\b(?:berkhasiat|digunakan|dimanfaatkan|dipakai)\b|"
            r"\bbagian\s+berkhasiat\b",
            question_lower,
        )
    )
    asks_safety = bool(
        re.search(
            r"\b(?:efek\s+samping|bahaya|risiko|aman|boleh(?:kah)?|"
            r"perhatian|peringatan|kontraindikasi|larangan|pantangan|dilarang|"
            r"ibu\s+hamil|wanita\s+hamil|hamil|menyusui|keracunan|toksik|beracun|"
            r"dosis\s+berlebih|kelebihan\s+dosis)\b",
            question_lower,
        )
    )
    asks_duration = bool(
        re.search(r"\b(?:berapa\s+lama|lama\s+pengobatan|durasi)\b", question_lower)
    )
    asks_traits = bool(
        re.search(
            r"\bciri(?:-ciri)?\b|\bkarakteristik\b|\bbentuk\s+daun\b|"
            r"\bdaunnya\s+seperti\s+apa\b",
            question_lower,
        )
    )
    asks_method = bool(
        re.search(
            r"\b(?:pengolahan|pengolahannya|diolah|olahan|mengolah|mengolahnya|"
            r"pembuatan|membuat|dibuat|meracik|racikan|resep|ramuan|pemakaian|"
            r"pemakaiannya|menggunakan|digunakan|menggunakannya|memakainya|"
            r"merebus|direbus|rebusan|menyeduh|diseduh|seduhan|dikonsumsi|"
            r"mengonsumsi|konsumsi|diminum|dimakan|dioleskan|dosis|takaran|"
            r"aturan\s+(?:minum|pakai)|cara\s+(?:mengolah|mengolahnya|"
            r"pengolahan|membuat|pembuatan|menggunakan|menggunakannya|"
            r"memakai|memakainya|pakai|pakainya|minum|konsumsi|mengonsumsi|"
            r"pemakaian|meracik|merebus|menyeduh))\b",
            question_lower,
        )
    )
    serious_match = re.search(
        r"\binfeksi(?:\s+saluran\s+kemih)?\b|\bsifilis\b|\bkanker\b|"
        r"\bdiabetes\b|\bhipertensi\b|\btekanan\s+darah\s+tinggi\b|"
        r"\bkencing\s+darah\b|"
        r"\bmuntah\s+darah\b|\bstroke\b|\bjantung\b|"
        r"\bbatu\s+(?:ginjal|kandung\s+kemih)\b",
        question_lower,
    )
    plant_labels = {
        _normalize_plant_label(str(plant["name"])),
        _normalize_plant_label(str(plant["latin_name"])),
        *(_normalize_plant_label(str(a)) for a in plant.get("aliases", [])),
    }
    recipe_blocks = [
        (title, block)
        for title, block in _extract_recipe_blocks(text)
        if _normalize_plant_label(title) not in plant_labels
    ]
    focus_terms = _question_focus_terms(question, plant)
    matched_blocks = [
        (title, block)
        for title, block in recipe_blocks
        if focus_terms
        and any(
            re.search(rf"\b{re.escape(term)}\b", block, re.IGNORECASE)
            for term in focus_terms
        )
    ]
    if not asks_method and matched_blocks and not asks_safety and not asks_uses:
        asks_method = True

    asks_overview = bool(
        not any(
            (
                asks_identity,
                asks_uses,
                asks_latin,
                asks_family,
                asks_local_names,
                asks_plant_parts,
                asks_method,
                asks_safety,
                asks_duration,
                asks_traits,
                exact_image_match,
                serious_match,
            )
        )
        and re.search(
            r"\b(?:jelaskan|ceritakan|info(?:rmasi)?|tentang|mengenai|"
            r"apa\s+itu|apakah\s+.{1,40}\s+(?:ada|tersedia|tercatat))\b",
            question_lower,
        )
    )

    if not any(
        (
            asks_identity,
            asks_uses,
            asks_latin,
            asks_family,
            asks_local_names,
            asks_plant_parts,
            asks_method,
            asks_safety,
            asks_duration,
            asks_traits,
            asks_overview,
            exact_image_match,
            serious_match,
        )
    ):
        return None

    answer_parts: list[str] = []
    if not sources:
        if serious_match:
            answer_parts.append(
                f"PDF lokal belum mencatat penggunaan {plant['name']} untuk "
                f"{serious_match.group(0)}. Untuk kondisi ini, konsultasikan dengan tenaga kesehatan."
            )
        if asks_identity or exact_image_match:
            answer_parts.append(
                f"Foto cocok dengan ilustrasi {plant['name']} ({plant['latin_name']}) di PDF."
                if exact_image_match
                else f"Tanaman yang dimaksud adalah {plant['name']} ({plant['latin_name']})."
            )
            if visual_traits and visual_traits != "-":
                answer_parts.append(
                    f"Ciri yang terlihat: {visual_traits.rstrip('. ')}."
                )
        if asks_latin:
            answer_parts.append(
                f"Nama Latin {plant['name']}: {plant['latin_name']}."
            )
        if asks_family and plant.get("family") and plant["family"] != "-":
            answer_parts.append(
                f"Famili {plant['name']}: {plant['family']}."
            )
        if asks_local_names:
            answer_parts.append(
                f"PDF lokal belum mencantumkan nama daerah untuk {plant['name']}."
            )
        if asks_plant_parts:
            answer_parts.append(
                f"PDF lokal belum mencantumkan bagian berkhasiat {plant['name']}."
            )
        if asks_safety:
            answer_parts.append(
                f"PDF lokal belum mencantumkan catatan efek samping atau perhatian khusus untuk {plant['name']}. "
                "Konsultasikan dengan tenaga kesehatan terutama bila sedang hamil, menyusui, atau mengonsumsi obat dokter."
            )
        if asks_uses and not serious_match:
            answer_parts.append(
                f"PDF lokal belum mencantumkan kegunaan {plant['name']}."
            )
        if asks_method and not serious_match:
            answer_parts.append(
                f"PDF lokal belum menyediakan cara penggunaan {plant['name']} yang bisa saya pastikan."
            )
        return "\n\n".join(answer_parts) or None

    if asks_identity or exact_image_match:
        if exact_image_match:
            identity = (
                f"Foto cocok dengan ilustrasi {plant['name']} ({plant['latin_name']}) "
                "yang tersimpan di PDF."
            )
        else:
            identity = (
                f"Hasil identifikasi: {plant['name']} ({plant['latin_name']})."
            )
        answer_parts.append(identity)
        if visual_traits and visual_traits != "-":
            answer_parts.append(f"Ciri yang terlihat: {visual_traits.rstrip('. ')}.")

    if asks_overview:
        overview_lines = [
            f"{plant['name']} ({plant['latin_name']}) tercatat pada koleksi PDF lokal"
            + (f" (Famili: {plant['family']})" if plant.get("family") and plant["family"] != "-" else "")
            + "."
        ]
        parts_val = _extract_pdf_field(
            text,
            r"(?:Bagian|Bahan)\s+Ber(?:khasiat|manfaat)",
            r"(?:Khasiat|Manfaat)\s+dan\s+Kegunaan|Resep\s+Tradisional|Buku\s+Saku|Sumber",
        )
        if parts_val:
            overview_lines.append(f"Bagian berkhasiat: {parts_val}.")
        uses_val = _extract_pdf_field(
            text,
            r"(?:Khasiat|Manfaat)\s+dan\s+Kegunaan|Indikasi",
            r"Resep\s+Tradisional|Cara\s+(?:pemakaian|menggunakan|membuat|pembuatan)|Pemakaian|Efek\s+Farmakologis|Perhatian|Peringatan|Kontraindikasi|Buku\s+Saku|Sumber",
        )
        if uses_val:
            overview_lines.append(f"Kegunaan tradisional: {uses_val}.")
            gloss = _explain_medical_terms(uses_val)
            if gloss:
                overview_lines.append(gloss)
        recipe_titles = list(dict.fromkeys(title for title, _ in recipe_blocks))
        if recipe_titles:
            overview_lines.append(
                f"Resep yang tercatat untuk: {'; '.join(recipe_titles)}."
            )
        safety_val = _extract_safety_notes(text)
        if safety_val:
            overview_lines.append(f"Perhatian: {safety_val}")
        answer_parts.append("\n".join(overview_lines))

    if asks_traits:
        traits = [
            str(trait).strip()
            for trait in plant.get("visual_traits", [])
            if str(trait).strip()
        ]
        if traits:
            answer_parts.append(
                f"Ciri-ciri {plant['name']} yang tercatat di PDF:\n"
                + "\n".join(f"- {trait}" for trait in traits)
            )

    if asks_latin:
        latin_name = str(plant.get("latin_name") or "-").strip()
        answer_parts.append(f"Nama Latin {plant['name']}: {latin_name}.")

    if asks_family:
        family = str(plant.get("family") or "-").strip()
        if family == "-":
            family = _extract_pdf_field(text, r"Famili", r"Bagian|Bahan|Khasiat|Manfaat")
        answer_parts.append(
            f"Famili {plant['name']}: {family}."
            if family and family != "-"
            else f"PDF tidak mencantumkan famili {plant['name']}."
        )

    if asks_local_names:
        local_names = _extract_pdf_field(
            text,
            r"Nama\s+Daerah",
            r"Famili|Bagian\s+Ber(?:khasiat|manfaat)|"
            r"Bahan\s+Ber(?:khasiat|manfaat)|(?:Khasiat|Manfaat)\s+dan\s+Kegunaan",
        )
        answer_parts.append(
            f"Nama daerah {plant['name']} yang tercatat di PDF: {local_names}."
            if local_names
            else f"PDF yang ditemukan tidak mencantumkan nama daerah {plant['name']}."
        )

    if asks_plant_parts:
        plant_parts = _extract_pdf_field(
            text,
            r"(?:Bagian|Bahan)\s+Ber(?:khasiat|manfaat)",
            r"(?:Khasiat|Manfaat)\s+dan\s+Kegunaan|Resep\s+Tradisional|Buku\s+Saku|Sumber",
        )
        answer_parts.append(
            f"Bagian {plant['name']} yang dicatat berkhasiat: {plant_parts}."
            if plant_parts
            else f"PDF yang ditemukan tidak mencantumkan bagian berkhasiat {plant['name']}."
        )

    if asks_uses:
        uses = _extract_pdf_field(
            text,
            r"(?:Khasiat|Manfaat)\s+dan\s+Kegunaan|Indikasi",
            r"Resep\s+Tradisional|Cara\s+(?:pemakaian|menggunakan|membuat|pembuatan)|Pemakaian|Efek\s+Farmakologis|Perhatian|Peringatan|Kontraindikasi|Buku\s+Saku|Sumber",
        )
        pharma = _extract_pdf_field(
            text,
            r"Efek\s+Farmakologis",
            r"Resep\s+Tradisional|Bagian\s+tanaman|Buku\s+Saku|Sumber",
        )
        if uses:
            use_msg = (
                f"PDF mencatat kegunaan tradisional {plant['name']}: {uses}. "
                "Catatan tersebut bukan bukti bahwa tanaman ini dapat menyembuhkan penyakit."
            )
            gloss = _explain_medical_terms(uses)
            if gloss:
                use_msg += f" {gloss}"
            if pharma:
                use_msg += f" Efek farmakologis yang tercatat: {pharma}."
            answer_parts.append(use_msg)
        elif pharma:
            answer_parts.append(
                f"PDF mencatat efek farmakologis {plant['name']}: {pharma}."
            )
        else:
            answer_parts.append(
                f"PDF yang ditemukan tidak mencantumkan khasiat {plant['name']}."
            )

    if asks_safety:
        safety_note = _extract_safety_notes(text)
        if safety_note:
            answer_parts.append(
                f"Catatan keamanan / perhatian {plant['name']} dalam PDF: {safety_note} "
                "Konsultasikan dengan tenaga kesehatan sebelum menggunakan ramuan ini."
            )
        else:
            answer_parts.append(
                f"PDF lokal belum mencantumkan catatan efek samping atau kontraindikasi khusus untuk {plant['name']}. "
                "Tetap berhati-hati dan konsultasikan dengan tenaga kesehatan terutama bila sedang hamil, menyusui, memiliki penyakit kronis, atau mengonsumsi obat dokter."
            )

    if asks_duration and not asks_method:
        duration_val = _extract_pdf_field(
            text,
            r"Lama\s+Pengobatan",
            r"Bahan|Ramuan|Cara\s+(?:membuat|pembuatan|menggunakan|pemakaian)|Resep\s+Tradisional|Perhatian|Peringatan|Kontraindikasi|Buku\s+Saku",
        )
        if duration_val:
            answer_parts.append(
                f"Lama pengobatan {plant['name']} yang tercatat dalam PDF: {duration_val}."
            )
        else:
            answer_parts.append(
                f"PDF lokal tidak mencantumkan durasi/lama pengobatan spesifik untuk {plant['name']}. "
                "Hentikan pemakaian dan konsultasikan ke tenaga kesehatan bila gejala menetap."
            )

    if serious_match:
        condition = serious_match.group(0)
        condition_is_documented = any(
            re.search(rf"\b{re.escape(condition)}\b", source.snippet, re.IGNORECASE)
            for source in sources
        )
        if condition_is_documented:
            answer_parts.append(
                f"PDF memang memuat catatan tradisional terkait {condition}, tetapi "
                "catatan itu bukan pengobatan yang terbukti. Jangan mengganti pemeriksaan "
                "atau obat dokter dengan ramuan; konsultasikan dengan tenaga kesehatan."
            )
        else:
            answer_parts.append(
                f"PDF tidak mencatat penggunaan {plant['name']} untuk {condition}. "
                "Untuk kondisi ini, konsultasikan dengan tenaga kesehatan."
            )
    elif asks_method:
        if not focus_terms:
            recipe_titles = list(dict.fromkeys(title for title, _ in recipe_blocks))
            if not recipe_titles:
                general_usage = _extract_general_usage(text)
                if not general_usage:
                    return None
                answer_parts.append(
                    f"PDF mencatat pemakaian umum {plant['name']}: {general_usage}."
                )
            elif len(recipe_titles) == 1:
                only_title, only_recipe = recipe_blocks[0]
                answer_parts.append(
                    _format_recipe_details(plant["name"], only_title, only_recipe)
                    + " Ini hanya catatan penggunaan tradisional dalam PDF, bukan pengganti "
                    "perawatan atau saran tenaga kesehatan."
                )
            else:
                distinct_blocks: list[tuple[str, str]] = []
                seen_recipe_titles: set[str] = set()
                for title, recipe in recipe_blocks:
                    title_key = _normalize_plant_label(title)
                    if title_key in seen_recipe_titles:
                        continue
                    seen_recipe_titles.add(title_key)
                    distinct_blocks.append((title, recipe))

                recipe_details = "\n".join(
                    f"- {_format_recipe_details(plant['name'], title, recipe)}"
                    for title, recipe in distinct_blocks
                )
                answer_parts.append(
                    f"PDF memuat beberapa resep tradisional {plant['name']} dengan tujuan berbeda:\n"
                    f"{recipe_details}\n\n"
                    "Resep ini dicatat sebagai penggunaan tradisional dalam PDF, bukan bukti "
                    "pengobatan atau pengganti saran tenaga kesehatan. Konsultasikan dahulu, "
                    "terutama sebelum digunakan untuk bayi atau anak."
                )
        elif not matched_blocks:
            if any(
                re.search(rf"\b{re.escape(term)}\b", text, re.IGNORECASE)
                for term in focus_terms
            ):
                return None
            requested_use = " ".join(focus_terms)
            answer_parts.append(
                f"PDF tidak mencatat resep {plant['name']} untuk {requested_use}. "
                "Saya tidak akan menggantinya dengan resep tanaman lain."
            )
        else:
            title, recipe = max(
                matched_blocks,
                key=lambda item: _recipe_match_score(
                    item[0],
                    item[1],
                    focus_terms,
                ),
            )
            answer_parts.append(
                _format_recipe_details(plant["name"], title, recipe)
                + " Ini hanya catatan penggunaan tradisional dalam PDF, bukan pengganti "
                "perawatan atau saran tenaga kesehatan."
            )

    all_sources = list(sources)
    if trait_sources:
        existing_keys = {(s.document_id, s.page) for s in all_sources}
        for ts in trait_sources:
            if (ts.document_id, ts.page) not in existing_keys:
                all_sources.append(ts)
    citation = _format_multi_source_line(all_sources)
    if citation:
        answer_parts.append(citation)
    return "\n\n".join(answer_parts)


class PlantRagService:
    def __init__(self, rag_store: RagStore, ollama_client: OllamaClient, default_top_k: int = 5, max_distance: float = 1.85):
        self.rag_store = rag_store
        self.ollama_client = ollama_client
        self.default_top_k = default_top_k
        self.max_distance = max_distance

    async def answer_question(
        self,
        *,
        question: str,
        image_base64: str | None = None,
        history: list[ChatHistoryItem] | None = None,
        top_k: int | None = None,
    ) -> AskResponse:
        k = top_k or self.default_top_k
        history_items = (history or [])[-6:]

        if image_base64:
            return await self._handle_multimodal_identify_and_qa(
                question=question,
                image_base64=image_base64,
                history=history_items,
            )

        return await self._handle_text_qa(
            question=question,
            history=history_items,
            top_k=k,
        )

    async def _handle_text_qa(
        self,
        *,
        question: str,
        history: list[ChatHistoryItem],
        top_k: int,
    ) -> AskResponse:
        retrieval_query = _build_text_retrieval_query(question, history)
        catalog = self.rag_store.get_plant_catalog()
        plants = _find_plant_references(question, history, catalog)
        asks_plant_traits = bool(
            re.search(
                r"\bciri(?:-ciri)?\b|\bkarakteristik\b|\bbentuk\s+daun\b|"
                r"\bdaunnya\s+seperti\s+apa\b",
                question,
                re.IGNORECASE,
            )
        )
        asks_other_plant_facts = bool(
            re.search(
                r"\b(?:khasiat|manfaat|kegunaan|indikasi|efek\s+farmakologis|"
                r"resep|ramuan|pengolahan|mengolah|menggunakan|pembuatan|"
                r"pemakaian|dosis|takaran|berapa\s+lama|lama\s+pengobatan|"
                r"nama\s+latin|nama\s+ilmiah|famili|keluarga|nama\s+daerah|"
                r"bagian\s+berkhasiat|efek\s+samping|bahaya|aman|boleh(?:kah)?|"
                r"perhatian|peringatan|kontraindikasi|hamil|jelaskan|tentang|apa\s+itu)\b",
                question,
                re.IGNORECASE,
            )
        )

        if len(plants) >= 2:
            combined_sources: list[SourceCitation] = []
            seen_keys: set[tuple[str, int]] = set()
            plant_blocks: list[str] = []
            for target_plant in plants[:3]:
                p_secs = self.rag_store.search_plant_section(
                    str(target_plant["name"]),
                    str(target_plant["latin_name"]),
                    retrieval_query,
                )
                if asks_plant_traits:
                    p_traits = self.rag_store.search_plant_traits(
                        str(target_plant["name"]),
                        str(target_plant["latin_name"]),
                    )
                    p_secs = [*p_secs, *p_traits]
                for src in p_secs:
                    key = (src.document_id, src.page)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        combined_sources.append(src)
                pages_label = ", ".join(str(s.page) for s in p_secs) or "tidak ditemukan"
                plant_blocks.append(
                    f"- {target_plant['name']} ({target_plant['latin_name']}): halaman {pages_label}"
                )
            extra_context = (
                "PERTANYAAN MULTI-TANAMAN / PERBANDINGAN.\n"
                "Tanaman target yang terdeteksi dari PDF:\n"
                + "\n".join(plant_blocks)
                + "\nBandingkan atau jawab menggunakan fakta masing-masing tanaman di konteks PDF tanpa mencampuradukkannya."
            )
            answer, active_model = await self._generate_qa_answer(
                question=question,
                sources=combined_sources,
                history=history,
                extra_context=extra_context,
            )
            return AskResponse(
                answer=answer,
                mode="qa",
                model=active_model,
                rag_used=bool(combined_sources),
                identification=None,
                sources=combined_sources,
                warning=(
                    None
                    if combined_sources
                    else "Belum ditemukan entri PDF yang cocok untuk tanaman yang dibandingkan."
                ),
            )

        plant = plants[0] if plants else None
        trait_sources: list[SourceCitation] = []
        if plant and asks_plant_traits:
            trait_sources = self.rag_store.search_plant_traits(
                str(plant["name"]),
                str(plant["latin_name"]),
            )
            traits = [
                str(trait).strip()
                for trait in plant.get("visual_traits", [])
                if str(trait).strip()
            ]
            if not asks_other_plant_facts and trait_sources and traits:
                answer = (
                    f"Ciri-ciri {plant['name']} yang tercatat di PDF:\n"
                    + "\n".join(f"- {trait}" for trait in traits)
                    + "\n\n"
                    + _format_source_line(trait_sources)
                )
                return AskResponse(
                    answer=answer,
                    mode="qa",
                    model="PDF grounded",
                    rag_used=True,
                    identification=None,
                    sources=trait_sources,
                )

        if not plant and _is_catalog_inventory_question(question):
            if not catalog:
                return AskResponse(
                    answer="Belum ada tanaman obat yang terindeks pada basis pengetahuan PDF lokal.",
                    mode="qa",
                    model="PDF grounded",
                    rag_used=False,
                    identification=None,
                    sources=[],
                    warning="Koleksi PDF lokal masih kosong.",
                )
            plant_lines = [
                f"{idx}. {item['name']} ({item['latin_name']})"
                for idx, item in enumerate(catalog, start=1)
            ]
            first_plant = catalog[0]
            ref_sources = self.rag_store.search_plant_section(
                str(first_plant["name"]),
                str(first_plant["latin_name"]),
                "",
            )[:1]
            trait_ref = self.rag_store.search_plant_traits(
                str(first_plant["name"]),
                str(first_plant["latin_name"]),
            )[:1]
            inv_sources = [*ref_sources, *trait_ref]
            answer = (
                f"Koleksi PDF lokal saat ini memuat {len(catalog)} tanaman obat Nusantara:\n"
                + "\n".join(plant_lines)
                + "\n\nAnda dapat menanyakan khasiat, ciri-ciri daun, cara pengolahan, atau perhatian keamanan dari tanaman mana pun di daftar ini."
            )
            citation = _format_multi_source_line(inv_sources)
            if citation:
                answer += f"\n\n{citation}"
            return AskResponse(
                answer=answer,
                mode="qa",
                model="PDF grounded",
                rag_used=bool(inv_sources),
                identification=None,
                sources=inv_sources,
            )

        if not plant and _is_condition_lookup_question(question):
            condition_matches = self.rag_store.search_plants_by_condition(
                question,
                limit=10,
            )
            if condition_matches:
                lines: list[str] = []
                cond_sources: list[SourceCitation] = []
                seen_src: set[tuple[str, int]] = set()
                for item in condition_matches:
                    m_plant = item["plant"]
                    m_srcs = item["sources"]
                    uses_text = item["uses_summary"]
                    first_src = m_srcs[0]
                    for src in m_srcs:
                        key = (src.document_id, src.page)
                        if key not in seen_src and len(cond_sources) < 8:
                            seen_src.add(key)
                            cond_sources.append(src)
                    detail = f" — Khasiat tercatat: {uses_text}" if uses_text else ""
                    lines.append(
                        f"- {m_plant['name']} ({m_plant['latin_name']}){detail} [hal. {first_src.page}]"
                    )
                serious_match = re.search(
                    r"\binfeksi(?:\s+saluran\s+kemih)?\b|\bsifilis\b|\bkanker\b|"
                    r"\bdiabetes\b|\bkencing\s+manis\b|\bhipertensi\b|\bdarah\s+tinggi\b|"
                    r"\bkencing\s+darah\b|\bmuntah\s+darah\b|\bstroke\b|\bjantung\b|"
                    r"\bbatu\s+(?:ginjal|kandung\s+kemih)\b|\btbc\b",
                    question,
                    re.IGNORECASE,
                )
                disclaimer = (
                    "Catatan ini merupakan penggunaan tradisional dalam PDF, bukan pengobatan medis yang terbukti; untuk kondisi ini, tetap konsultasikan dengan tenaga kesehatan."
                    if serious_match
                    else "Informasi ini bersifat edukatif dari koleksi PDF lokal dan bukan pengganti saran tenaga kesehatan. Sebutkan nama tanaman jika ingin melihat resep atau cara pengolahannya."
                )
                answer = (
                    "Berdasarkan koleksi PDF lokal, berikut tanaman obat yang tercatat terkait keluhan tersebut:\n"
                    + "\n".join(lines)
                    + f"\n\n{disclaimer}\n\n"
                    + _format_multi_source_line(cond_sources)
                )
                return AskResponse(
                    answer=answer,
                    mode="qa",
                    model="PDF grounded",
                    rag_used=True,
                    identification=None,
                    sources=cond_sources,
                )

        all_plant_sources: list[SourceCitation] = []
        sources: list[SourceCitation] = []
        extra_context = None
        no_specific_match = False
        if plant:
            all_plant_sources = self.rag_store.search_plant_section(
                str(plant["name"]),
                str(plant["latin_name"]),
                retrieval_query,
            )
            if all_plant_sources:
                sources, no_specific_match = _focus_plant_sources(
                    all_plant_sources,
                    question,
                    plant,
                )
                extra_context = (
                    f"TARGET TANAMAN: {plant['name']} ({plant['latin_name']}).\n"
                    "Halaman yang diberikan berasal dari entri tanaman ini. Jangan memakai "
                    "khasiat atau resep milik tanaman lain; tanaman lain yang disebut sebagai "
                    "bahan ramuan bukan target pertanyaan."
                )
        else:
            sources = self.rag_store.search(
                retrieval_query,
                top_k=max(top_k, 5),
                max_distance=self.max_distance,
            )
            unlisted_subject = _extract_unlisted_subject(question)
            if unlisted_subject:
                subj_tokens = [tok for tok in unlisted_subject.split() if len(tok) >= 3]
                if subj_tokens:
                    matching = [
                        src
                        for src in sources
                        if all(
                            re.search(rf"\b{re.escape(tok)}\b", src.snippet, re.IGNORECASE)
                            for tok in subj_tokens
                        )
                    ]
                    if not matching:
                        sources = []
                        extra_context = (
                            f"CATATAN KATALOG: '{unlisted_subject}' tidak ditemukan dalam koleksi PDF lokal "
                            "(koleksi PDF berisi 54 tanaman obat tertentu dan belum memuat entri khusus untuk tanaman tersebut). "
                            "Sampaikan dengan jujur bahwa PDF lokal belum memiliki informasinya; jika memberikan "
                            "pengetahuan umum atau perhatian keamanan, tandai jelas sebagai pengetahuan umum, bukan dari PDF."
                        )
                    else:
                        sources = []
                        extra_context = (
                            f"CATATAN KATALOG: '{unlisted_subject}' tidak tercantum sebagai entri tanaman utama pada koleksi PDF lokal "
                            "(hanya muncul sekilas sebagai bahan campuran pada resep tanaman lain, bukan pembahasan khusus tentang "
                            f"'{unlisted_subject}'). Sampaikan dengan jujur bahwa PDF lokal belum memiliki entri khusus untuk "
                            f"'{unlisted_subject}'; jika memberikan informasi atau perhatian keamanan secara umum, tandai jelas "
                            "sebagai pengetahuan umum, bukan dari PDF."
                        )
        if plant and not all_plant_sources:
            extra_context = (
                f"TARGET TANAMAN: {plant['name']} ({plant['latin_name']}).\n"
                "Tidak ditemukan entri PDF khusus untuk tanaman ini. Jangan memakai resep "
                "tanaman lain sebagai pengganti; jelaskan bahwa sumber lokal belum memuatnya."
            )
        if plant and no_specific_match:
            extra_context = (
                f"{extra_context}\n\n"
                "Istilah atau tujuan khusus dalam pertanyaan tidak ditemukan pada entri tanaman "
                "ini. Katakan bahwa PDF tidak mencatatnya. Jangan mengganti dengan informasi "
                "tanaman lain atau mengarang cara pengolahan."
            )
        if plant:
            grounded_answer = _answer_plant_question_from_pdf(
                question,
                plant,
                sources,
                trait_sources=trait_sources if asks_plant_traits else None,
            )
            if grounded_answer is not None:
                merged_sources = list(sources)
                if trait_sources:
                    seen_merged = {(s.document_id, s.page) for s in merged_sources}
                    for ts in trait_sources:
                        if (ts.document_id, ts.page) not in seen_merged:
                            merged_sources.append(ts)
                return AskResponse(
                    answer=grounded_answer,
                    mode="qa",
                    model="PDF grounded",
                    rag_used=bool(merged_sources),
                    identification=None,
                    sources=merged_sources,
                    warning=(
                        None
                        if merged_sources
                        else "PDF lokal belum memiliki entri yang dapat dirujuk untuk tanaman ini."
                    ),
                )
            if all_plant_sources or trait_sources:
                llm_sources = list(all_plant_sources)
                seen_llm = {(s.document_id, s.page) for s in llm_sources}
                for ts in trait_sources:
                    if (ts.document_id, ts.page) not in seen_llm:
                        llm_sources.append(ts)
                sources = llm_sources

        answer, active_model = await self._generate_qa_answer(
            question=question,
            sources=sources,
            history=history,
            extra_context=extra_context,
        )
        warning = (
            None
            if sources
            else "Belum ada potongan PDF di ChromaDB yang cocok langsung dengan pertanyaan ini; jawaban menggunakan pengetahuan model."
        )
        return AskResponse(
            answer=answer,
            mode="qa",
            model=active_model,
            rag_used=bool(sources),
            identification=None,
            sources=sources,
            warning=warning,
        )

    async def _generate_qa_answer(
        self,
        *,
        question: str,
        sources: list[SourceCitation],
        history: list[ChatHistoryItem],
        extra_context: str | None = None,
    ) -> tuple[str, str]:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT_QA}
        ]
        for item in history:
            messages.append({"role": item.role, "content": item.content})

        prompt_parts = [_format_rag_context(sources)]
        if extra_context:
            prompt_parts.append(extra_context)
        prompt_parts.extend(
            [
                f"PERTANYAAN PENGGUNA SAAT INI:\n{question}",
                "Jawab pertanyaan saat ini secara langsung. Gunakan hasil foto dan konteks PDF yang relevan; "
                "jika pertanyaan meminta informasi di luar konteks, jelaskan batas informasinya dengan jujur.",
            ]
        )
        messages.append({"role": "user", "content": "\n\n".join(prompt_parts)})
        return await self.ollama_client.chat(messages, temperature=0.2)

    async def _handle_multimodal_identify_and_qa(
        self,
        *,
        question: str,
        image_base64: str,
        history: list[ChatHistoryItem],
    ) -> AskResponse:
        indexed_match = self.rag_store.find_matching_plant_image(image_base64)
        if indexed_match:
            page_content = str(indexed_match["page_content"])
            plant_match = re.search(
                r"(?m)^\s*\d+\s+([A-Z][A-Z ]{1,40}?)\s+Nama\s+Lat(?:in|it)\s*:\s*"
                r"([A-Za-z][A-Za-z.-]*(?:\s+[A-Za-z][A-Za-z.-]*)?)",
                page_content,
                flags=re.IGNORECASE,
            )
            if plant_match:
                plant_name = plant_match.group(1).title()
                latin_name = plant_match.group(2).strip()
                family_match = re.search(
                    r"\bFamili\s*:\s*([A-Za-z-]+)",
                    page_content,
                    flags=re.IGNORECASE,
                )
                family = family_match.group(1) if family_match else "-"
                all_exact_sources = self.rag_store.search_plant_section(
                    plant_name,
                    latin_name,
                    question,
                )
                plant_reference = next(
                    (
                        item
                        for item in self.rag_store.get_plant_catalog()
                        if _normalize_plant_label(item["name"])
                        == _normalize_plant_label(plant_name)
                    ),
                    {
                        "name": plant_name,
                        "latin_name": latin_name,
                    },
                )
                if all_exact_sources:
                    sources, no_specific_match = _focus_plant_sources(
                        all_exact_sources,
                        question,
                        plant_reference,
                    )
                else:
                    sources = []
                    no_specific_match = False
                full_exact_text = "\n\n".join(s.snippet for s in all_exact_sources)
                exact_uses = _extract_pdf_field(
                    full_exact_text,
                    r"(?:Khasiat|Manfaat)\s+dan\s+Kegunaan|Indikasi",
                    r"Resep\s+Tradisional|Cara\s+(?:pemakaian|menggunakan|membuat|pembuatan)|Pemakaian|Efek\s+Farmakologis|Perhatian|Peringatan|Kontraindikasi|Buku\s+Saku|Sumber",
                )
                exact_safety = _extract_safety_notes(full_exact_text)
                filename = str(indexed_match.get("filename") or "Dokumen PDF")
                page = int(indexed_match["page"])
                identification = PlantIdentification(
                    nama_umum=plant_name,
                    nama_latin=latin_name,
                    famili=family,
                    khasiat_utama=(exact_uses[:240] if exact_uses else "-"),
                    perhatian=(exact_safety[:240] if exact_safety else "-"),
                    keyakinan="tinggi",
                )
                exact_context = (
                        "HASIL IDENTIFIKASI GAMBAR DARI PDF:\n"
                        f"Nama tanaman: {plant_name} ({latin_name}); keluarga: {family}.\n"
                        f"Gambar cocok dengan halaman {page} dari {filename}.\n"
                        f"Teks halaman terkait:\n{page_content[:2500]}\n\n"
                        f"BATASAN TANAMAN: gunakan hanya informasi tentang {plant_name}. "
                        "Jangan menganggap tanaman lain yang disebut di dokumen sebagai target."
                        + (
                            f"\nIstilah khusus yang diminta tidak tercatat pada bagian "
                            f"{plant_name}; katakan bahwa PDF tidak mencatatnya."
                            if no_specific_match
                            else ""
                        )
                    )
                answer_text = _answer_plant_question_from_pdf(
                    question,
                    plant_reference,
                    sources,
                    exact_image_match=True,
                )
                answer_model = "PDF grounded"
                if answer_text is None:
                    answer_text, answer_model = await self._generate_qa_answer(
                        question=question,
                        sources=sources,
                        history=history,
                        extra_context=exact_context,
                    )
                if sources:
                    warning = None
                else:
                    warning = (
                        "Gambar cocok dengan PDF, tetapi halaman belum ditemukan pada pencarian teks RAG."
                    )
                return AskResponse(
                    answer=answer_text,
                    mode="identify_and_qa",
                    model=answer_model,
                    rag_used=bool(sources),
                    identification=identification,
                    visual_observation=(
                        f"Gambar cocok dengan citra tanaman pada halaman {page} PDF."
                    ),
                    sources=sources,
                    warning=warning,
                )

        plant_catalog = self.rag_store.get_plant_catalog()
        catalog_text = "; ".join(
            f"{plant['name']} ({plant['latin_name']})"
            for plant in plant_catalog
        )
        probe_prompt = (
            f"Pertanyaan pengguna terkait foto ini: \"{question}\"\n"
            f"Nama kandidat pada katalog PDF: {catalog_text or '(katalog kosong)'}.\n"
            "Keluarkan nilai objek 'daun_tanaman', 'bukan_daun', atau 'tidak_jelas'. "
            "Jangan anggap layar, permukaan oval, atau warna hijau sebagai daun tanpa pola alami. "
            "Jika bukan daun, gunakan 'Tidak dapat dipastikan' dan jangan memilih kandidat hanya "
            "karena tercantum di katalog. "
            "Jika tampak tanaman, catat bentuk, lebar, tepi, ujung, permukaan, dan pola tulang "
            "daun yang benar-benar terlihat. Buat dugaan awal tanpa mengarang ciri yang tertutup "
            "atau tidak tampak. Keluarkan JSON sesuai format."
        )
        probe_messages = [
            {"role": "system", "content": SYSTEM_PROMPT_VISUAL_PROBE},
            {
                "role": "user",
                "content": probe_prompt,
                "images": [image_base64],
            },
        ]
        probe_raw, active_model = await self.ollama_client.chat(
            probe_messages,
            temperature=0.1,
            json_format=True,
            num_ctx=2048,
            num_predict=256,
        )
        probe_data = _parse_json_response(probe_raw) or {}

        object_type = re.sub(
            r"[^a-z]",
            "",
            str(probe_data.get("objek") or "").casefold(),
        )
        is_leaf_object = object_type in {"dauntanaman", "daun", "tanaman", "leaf"}
        candidate_name = str(probe_data.get("nama_umum") or "").strip()
        candidate_latin_hint = str(probe_data.get("nama_latin") or "").strip()
        if (
            is_leaf_object
            and (
                _normalize_plant_label(candidate_name)
                in {"alangalang", "imperatacylindrica"}
                or _normalize_plant_label(candidate_latin_hint)
                == "imperatacylindrica"
            )
        ):
            plants_by_name = {
                _normalize_plant_label(plant["name"]): plant
                for plant in plant_catalog
            }
            alang_entry = plants_by_name.get("alangalang")
            sirih_entry = plants_by_name.get("sirih")
            if (
                alang_entry
                and sirih_entry
                and alang_entry.get("visual_traits")
                and sirih_entry.get("visual_traits")
            ):
                visual_clues = "; ".join(
                    part
                    for part in [
                        str(probe_data.get("ciri_daun") or "").strip(),
                        str(probe_data.get("observasi_singkat") or "").strip(),
                        ", ".join(
                            str(item)
                            for item in probe_data.get("kata_kunci_rag", [])
                            if str(item).strip()
                        ),
                    ]
                    if part
                )
                comparison_prompt = (
                    "Verifikasi dugaan awal Alang-Alang. Pengamatan visual awal dari foto: "
                    f"{visual_clues or '(belum jelas)'}. Utamakan kembali pemeriksaan foto "
                    "dan cocokkan dengan dua deskripsi ciri fisik dari PDF.\n"
                    f"- {_format_catalog_plant(sirih_entry)}\n"
                    f"- {_format_catalog_plant(alang_entry)}\n"
                    "Pilih satu nama yang paling cocok. Daun yang relatif lebar dan mengilap "
                    "lebih cocok dengan Sirih; Alang-Alang harus tampak seperti rumput dengan "
                    "helaian panjang-sempit dan tepi kasar. Jangan memilih Alang-Alang jika ciri "
                    "rumput panjang-sempit tidak terlihat. Jika ciri Sirih lebih cocok, pilih "
                    "Sirih dengan keyakinan sedang atau rendah, bukan tidak pasti hanya karena "
                    "sudut foto berbeda. Nama harus tepat 'Sirih' atau 'Alang-Alang'. Jawab JSON "
                    "singkat dengan kunci nama_umum dan keyakinan."
                )
                comparison_raw, active_model = await self.ollama_client.chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Bandingkan morfologi tanaman pada gambar dengan ciri PDF. "
                                "Jangan mengandalkan dugaan awal atau urutan kandidat; pilih "
                                "berdasarkan bentuk dan lebar helaian yang benar-benar terlihat."
                            ),
                        },
                        {
                            "role": "user",
                            "content": comparison_prompt,
                            "images": [image_base64],
                        },
                    ],
                    temperature=0.1,
                    json_format=True,
                    num_ctx=2048,
                    num_predict=96,
                )
                comparison = _parse_json_response(comparison_raw) or {}
                comparison_name = str(comparison.get("nama_umum") or "").strip()
                normalized_name = _normalize_plant_label(comparison_name)
                normalized_latin = _normalize_plant_label(
                    str(comparison.get("nama_latin") or "")
                )
                if (
                    normalized_name.startswith("sirih")
                    or normalized_latin == "piperbetle"
                ):
                    probe_data.update(comparison)
                    probe_data["nama_umum"] = sirih_entry["name"]
                    probe_data["nama_latin"] = sirih_entry["latin_name"]
                    probe_data["famili"] = sirih_entry["family"]
                    probe_data["keyakinan"] = comparison.get(
                        "keyakinan",
                        probe_data.get("keyakinan"),
                    )
                elif (
                    normalized_name.startswith("alangalang")
                    or normalized_latin == "imperatacylindrica"
                ):
                    probe_data.update(comparison)
                    probe_data["nama_umum"] = alang_entry["name"]
                    probe_data["nama_latin"] = alang_entry["latin_name"]
                    probe_data["famili"] = alang_entry["family"]
                    probe_data["keyakinan"] = comparison.get(
                        "keyakinan",
                        probe_data.get("keyakinan"),
                    )
                else:
                    probe_data.update(
                        {
                            "nama_umum": "Tidak dapat dipastikan",
                            "nama_latin": "-",
                            "famili": "-",
                            "keyakinan": "tidak_diketahui",
                        }
                    )

        candidate_name = str(probe_data.get("nama_umum") or "").strip()
        candidate_latin = str(probe_data.get("nama_latin") or "").strip()
        catalog_by_label = {
            _normalize_plant_label(label): plant
            for plant in plant_catalog
            for label in (plant["name"], plant["latin_name"], *plant.get("aliases", []))
        }
        catalog_match = (
            (
                catalog_by_label.get(_normalize_plant_label(candidate_name))
                or catalog_by_label.get(_normalize_plant_label(candidate_latin))
            )
            if is_leaf_object
            else None
        )
        if catalog_match:
            candidate_name = catalog_match["name"]
            candidate_latin = catalog_match["latin_name"]
            candidate_family = catalog_match["family"]
        elif not is_leaf_object:
            candidate_name = "Tidak dapat dipastikan"
            candidate_latin = "-"
            candidate_family = "-"
        else:
            candidate_family = str(probe_data.get("famili") or "-")
        candidate_is_identified = bool(
            is_leaf_object
            and candidate_name
            and candidate_name != "-"
            and "tidak" not in candidate_name.casefold()
        )
        ciri_daun = (
            str(probe_data.get("ciri_daun") or "").strip()
            if is_leaf_object
            else "-"
        )
        observasi = (
            str(probe_data.get("observasi_singkat") or "").strip()
            if is_leaf_object
            else "Objek gambar tidak dapat dipastikan sebagai daun tanaman."
        )
        probe_confidence = (
            _normalize_confidence(probe_data.get("keyakinan"))
            if is_leaf_object
            else "tidak_diketahui"
        )

        all_ident_sources: list[SourceCitation] = []
        sources: list[SourceCitation] = []
        no_specific_match = False
        if candidate_is_identified:
            all_ident_sources = self.rag_store.search_plant_section(
                candidate_name,
                candidate_latin,
                question,
            )
            if all_ident_sources:
                focus_plant = catalog_match or {
                    "name": candidate_name,
                    "latin_name": candidate_latin,
                }
                sources, no_specific_match = _focus_plant_sources(
                    all_ident_sources,
                    question,
                    focus_plant,
                )

        full_ident_text = "\n\n".join(s.snippet for s in all_ident_sources)
        ident_uses = (
            _extract_pdf_field(
                full_ident_text,
                r"(?:Khasiat|Manfaat)\s+dan\s+Kegunaan|Indikasi",
                r"Resep\s+Tradisional|Cara\s+(?:pemakaian|menggunakan|membuat|pembuatan)|Pemakaian|Efek\s+Farmakologis|Perhatian|Peringatan|Kontraindikasi|Buku\s+Saku|Sumber",
            )
            if full_ident_text
            else None
        )
        ident_safety = _extract_safety_notes(full_ident_text) if full_ident_text else None
        identification = PlantIdentification(
            nama_umum=candidate_name or "Tidak teridentifikasi pasti",
            nama_latin=candidate_latin or "-",
            famili=candidate_family,
            ciri_daun=ciri_daun or "-",
            khasiat_utama=(ident_uses[:240] if ident_uses else "-"),
            perhatian=(ident_safety[:240] if ident_safety else "-"),
            keyakinan=probe_confidence,
        )
        if candidate_is_identified:
            plant_label = identification.nama_umum
            if identification.nama_latin != "-":
                plant_label += f" ({identification.nama_latin})"
            plant_context = (
                "HASIL PEMERIKSAAN FOTO:\n"
                f"Tanaman yang paling sesuai: {plant_label}.\n"
                f"Tingkat keyakinan visual: {probe_confidence}.\n"
                f"Ciri yang tampak: {ciri_daun or 'belum cukup jelas'}.\n"
                f"Pengamatan singkat: {observasi or 'tidak tersedia'}.\n"
                f"TARGET TANAMAN: gunakan hanya informasi tentang {plant_label}. "
                "Jangan memakai informasi dari tanaman lain yang disebut sebagai bahan.\n"
            )
            if not sources:
                plant_context += (
                    "Tidak ditemukan bagian PDF khusus untuk tanaman ini. Jangan memakai resep "
                    "tanaman lain sebagai pengganti.\n"
                )
            if no_specific_match:
                plant_context += (
                    f"Permintaan khusus tidak tercatat pada entri {plant_label}; "
                    "katakan jika PDF tidak mencatatnya.\n"
                )
            plant_context += (
                "Jawab pertanyaan pengguna tentang foto ini, bukan hanya mengulang nama tanaman. "
                "Jika pertanyaan meminta identifikasi, sebutkan nama tanaman dan jelaskan alasan "
                "singkat berdasarkan ciri yang tampak. Jika keyakinan rendah, nyatakan bahwa "
                "identifikasi masih perkiraan."
            )
            answer_text = _answer_plant_question_from_pdf(
                question,
                catalog_match or {
                    "name": identification.nama_umum,
                    "latin_name": identification.nama_latin,
                },
                sources,
                visual_traits=ciri_daun,
            )
            answer_model = "PDF grounded"
            if answer_text is None:
                answer_text, answer_model = await self._generate_qa_answer(
                    question=question,
                    sources=sources,
                    history=history,
                    extra_context=plant_context,
                )
            warning = (
                None
                if sources
                else "Belum ada potongan PDF yang cocok dengan hasil identifikasi ini."
            )
        else:
            answer_text = (
                "Saya belum bisa memastikan nama tanaman dari foto ini.\n\n"
                "Coba unggah foto satu daun dengan pencahayaan cukup dan bentuk daunnya terlihat jelas."
                "\n\nInformasi ini bersifat edukatif, bukan pengganti saran tenaga kesehatan."
            )
            warning = "Identifikasi visual belum cukup pasti; coba unggah foto daun yang lebih jelas."

        return AskResponse(
            answer=answer_text,
            mode="identify_and_qa",
            model=answer_model if candidate_is_identified else active_model,
            rag_used=bool(sources),
            identification=identification,
            visual_observation=observasi or ciri_daun or None,
            sources=sources,
            warning=warning,
        )
