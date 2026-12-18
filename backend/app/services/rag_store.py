import base64
from io import BytesIO
import logging
from pathlib import Path
import re
from typing import Any

import chromadb
from PIL import Image, ImageOps

from app.schemas import DocumentInfo, SourceCitation


_STOPWORDS_ID = {
    "apa",
    "apakah",
    "bagaimana",
    "cara",
    "untuk",
    "yang",
    "dan",
    "atau",
    "dari",
    "pada",
    "dengan",
    "adalah",
    "khasiat",
    "khasiatnya",
    "manfaat",
    "manfaatnya",
    "kegunaan",
    "kegunaannya",
    "tanaman",
    "obat",
    "tumbuhan",
    "herbal",
    "nusantara",
    "daun",
    "buah",
    "akar",
    "batang",
    "rimpang",
    "ini",
    "itu",
    "saya",
    "aku",
    "tolong",
    "jelaskan",
    "sebutkan",
    "aman",
    "jika",
    "dalam",
    "pengolahan",
    "pengolahannya",
    "mengolah",
    "mengolahnya",
    "memakai",
    "menggunakan",
    "buku",
    "saku",
    "dokumen",
    "pdf",
    "menurut",
    "tentang",
    "seputar",
    "identifikasi",
    "identifikasikan",
    "berdasarkan",
    "foto",
    "gambar",
    "citra",
    "sehat",
    "kesehatan",
    "tradisional",
    "resep",
    "mengobati",
    "mengatasi",
    "meredakan",
    "menyembuhkan",
    "menurunkan",
    "cocok",
    "bisa",
    "dapat",
    "penyakit",
    "keluhan",
    "masalah",
    "gangguan",
    "manfaatnya",
    "khasiatnya",
    "ramuan",
    "herba",
}

_QUESTION_PARTICLES = {
    "apakah",
    "bagaimanakah",
    "adakah",
    "bisakah",
    "bolehkah",
    "manakah",
    "berapakah",
    "siapakah",
    "kapankah",
    "mengapakah",
    "kenapakah",
    "tolonglah",
    "jelaskanlah",
    "sebutkanlah",
    "berikanlah",
    "carilah",
}

_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("diabetes", "kencing manis", "diabetes mellitus", "diabetes melitus", "gula darah"),
    ("hipertensi", "darah tinggi", "tekanan darah tinggi"),
    ("diare", "mencret", "disentri"),
    ("keputihan", "flour albus", "fluor albus", "leukore", "leucorrhoe"),
    ("demam", "panas", "antipyretic", "antipyrtik", "febrifuga", "vebrifuga"),
    ("cacingan", "obat cacing", "vermifuga", "peluruh cacing"),
    ("nafsu makan", "amara", "amarum"),
    ("batu ginjal", "batu kandung kemih", "batu saluran kencing", "kencing batu"),
    ("susah kencing", "kencing sedikit", "peluruh air seni", "diuretik", "anyang-anyangan"),
    ("sakit kuning", "hepatitis", "liver"),
    ("asi", "air susu", "peluruh asi", "laktagoga"),
    ("bau mulut", "napas bau", "nafas bau"),
    ("masuk angin", "kembung", "perut kembung", "karminativa", "kaminativa"),
    ("sembelit", "pencahar", "susah buang air besar"),
    ("asma", "asthma", "sesak napas"),
    ("rematik", "rheumatik", "nyeri sendi", "encok"),
    ("kanker", "tumor"),
    ("sakit tenggorokan", "radang tenggorokan", "radang tenggorok", "amandel"),
)

_LOGGER = logging.getLogger(__name__)


def _difference_hash(image_bytes: bytes) -> int:
    with Image.open(BytesIO(image_bytes)) as image:
        pixels = ImageOps.fit(image.convert("L"), (9, 8)).tobytes()
    return sum(
        (pixels[row * 9 + column] > pixels[row * 9 + column + 1]) << (row * 8 + column)
        for row in range(8)
        for column in range(8)
    )


def _strip_indonesian_particle(raw_token: str) -> str:
    if raw_token in _QUESTION_PARTICLES:
        return re.sub(r"(?:kah|lah)$", "", raw_token)
    if raw_token.endswith("nya") and len(raw_token) > 5:
        return raw_token[:-3]
    return raw_token


def _expand_synonym_terms(text: str, keywords: list[str]) -> list[str]:
    lowered = text.casefold()
    expanded = list(keywords)
    for group in _SYNONYM_GROUPS:
        if any(
            re.search(rf"\b{re.escape(term)}\b", lowered) or term in keywords
            for term in group
        ):
            for term in group:
                for sub_tok in re.findall(r"[a-zA-Z0-9\u00C0-\u024F]{3,}", term):
                    if sub_tok not in _STOPWORDS_ID and sub_tok not in expanded:
                        expanded.append(sub_tok)
    return expanded


def _extract_keywords(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9\u00C0-\u024F]{3,}", text.casefold())
    seen: list[str] = []
    for raw_token in tokens:
        token = _strip_indonesian_particle(raw_token)
        if len(token) < 3:
            token = raw_token
        if raw_token in _STOPWORDS_ID or token in _STOPWORDS_ID:
            continue
        if token not in seen:
            seen.append(token)
    return seen


def _clean_page_text_for_snippet(text: str) -> str:
    # Many pdf_manager pages append "Teks hasil OCR visual:" even when native PDF text already exists.
    marker = "\n\nTeks hasil OCR visual:\n"
    if marker in text:
        primary, ocr_part = text.split(marker, 1)
        if len(primary.strip()) >= 120:
            return primary.strip()
        return f"{primary.strip()} {ocr_part.strip()}".strip()
    return text.strip()


def _make_snippet(text: str, keywords: list[str], max_chars: int = 1200) -> str:
    cleaned = re.sub(r"\s+", " ", _clean_page_text_for_snippet(text)).strip()
    if len(cleaned) <= max_chars:
        return cleaned

    lower = cleaned.casefold()
    hit_pos = -1
    for kw in keywords:
        idx = lower.find(kw)
        if idx != -1:
            hit_pos = idx
            break

    if hit_pos == -1 or hit_pos < max_chars // 2:
        return cleaned[:max_chars].rstrip() + "..."

    start = max(0, hit_pos - max_chars // 3)
    end = min(len(cleaned), start + max_chars)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(cleaned) else ""
    return f"{prefix}{cleaned[start:end].strip()}{suffix}"


def _compute_lexical_score(doc_text: str, keywords: list[str]) -> tuple[float, int]:
    if not keywords:
        return 0.0, 0

    clean_lower = _clean_page_text_for_snippet(doc_text).casefold()
    exact_hits = 0
    substring_hits = 0
    for kw in keywords:
        if re.search(rf"\b{re.escape(kw)}\b", clean_lower):
            exact_hits += 1
        elif kw in clean_lower:
            substring_hits += 1

    total_hits = exact_hits + substring_hits
    if total_hits == 0:
        return 0.0, 0

    coverage = (exact_hits + 0.7 * substring_hits) / len(keywords)
    # Multi-word phrase / title prominence boost when keyword appears near the top of the page
    top_slice = clean_lower[:220]
    title_hits = sum(1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", top_slice))
    title_bonus = min(0.25, title_hits * 0.15)
    return min(1.0, 0.45 * coverage + 0.35 * min(1.0, total_hits / 2) + title_bonus), total_hits


def _noise_penalty(doc_text: str) -> float:
    clean = _clean_page_text_for_snippet(doc_text)
    penalty = 0.0
    # Penalize Table of Contents / index pages with dot leaders ("......")
    if len(re.findall(r"\.{5,}", clean)) >= 2:
        penalty += 0.38
    # Penalize short header/footer-only stub pages
    if len(clean) < 85:
        penalty += 0.25
    return penalty


class RagStore:
    """Integrates directly with pdf_manager's ChromaDB collection and storage."""

    def __init__(self, chroma_db_path: Path, collection_name: str = "pdf_pages"):
        self.chroma_db_path = Path(chroma_db_path)
        self.collection_name = collection_name
        self.chroma_db_path.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=str(self.chroma_db_path))
        self._last_db_mtime = self._read_db_mtime()
        self._plant_image_hash_cache: tuple[
            tuple[int, int], list[tuple[int, dict[str, Any], str]]
        ] | None = None
        self._plant_catalog_cache: tuple[
            tuple[tuple[int, int], int], list[dict[str, Any]]
        ] | None = None
        self._pages_cache: tuple[
            tuple[tuple[int, int], int], list[tuple[str, int, str, dict[str, Any]]]
        ] | None = None

    def _read_db_mtime(self) -> tuple[int, int]:
        sqlite_file = self.chroma_db_path / "chroma.sqlite3"
        wal_file = self.chroma_db_path / "chroma.sqlite3-wal"
        main_mtime = sqlite_file.stat().st_mtime_ns if sqlite_file.exists() else 0
        wal_mtime = wal_file.stat().st_mtime_ns if wal_file.exists() else 0
        return (main_mtime, wal_mtime)

    def _ensure_fresh_client(self) -> None:
        current_mtime = self._read_db_mtime()
        if current_mtime != self._last_db_mtime:
            self.refresh_client()

    def get_collection(self):
        self._ensure_fresh_client()
        return self._client.get_or_create_collection(name=self.collection_name)

    def refresh_client(self):
        """Clear Chroma cache and reopen client so external pdf_manager writes are visible."""
        try:
            self._client.clear_system_cache()
        except Exception:
            pass
        self._client = chromadb.PersistentClient(path=str(self.chroma_db_path))
        self._last_db_mtime = self._read_db_mtime()
        self._plant_image_hash_cache = None
        self._plant_catalog_cache = None
        self._pages_cache = None

    def _get_text_pages_cached(
        self,
    ) -> list[tuple[str, int, str, dict[str, Any]]]:
        collection = self.get_collection()
        cache_key = (self._last_db_mtime, collection.count())
        if self._pages_cache is not None and self._pages_cache[0] == cache_key:
            return self._pages_cache[1]
        pages = collection.get(
            where={"kind": {"$in": ["page", "text"]}},
            include=["documents", "metadatas"],
        )
        entries: list[tuple[str, int, str, dict[str, Any]]] = []
        for document, metadata in zip(
            pages.get("documents") or [],
            pages.get("metadatas") or [],
        ):
            if not document or not metadata:
                continue
            entries.append(
                (
                    str(metadata.get("document_id", "")),
                    int(metadata.get("page", 0)),
                    document,
                    metadata,
                )
            )
        entries.sort(key=lambda item: (item[0], item[1]))
        self._pages_cache = (cache_key, entries)
        return entries

    def find_matching_plant_image(
        self,
        image_base64: str,
        *,
        max_hash_distance: int = 4,
    ) -> dict[str, Any] | None:
        image_bytes = base64.b64decode(image_base64, validate=True)
        query_hash = _difference_hash(image_bytes)
        collection = self.get_collection()

        if (
            self._plant_image_hash_cache is None
            or self._plant_image_hash_cache[0] != self._last_db_mtime
        ):
            records = collection.get(
                where={"kind": "image"},
                include=["documents", "metadatas"],
            )
            image_hashes: list[tuple[int, dict[str, Any], str]] = []
            documents = records.get("documents") or []
            metadatas = records.get("metadatas") or []
            for document, metadata in zip(documents, metadatas):
                if not document or not metadata:
                    continue
                context = str(document).split("Page content:", 1)[-1].strip()
                if not re.search(
                    r"\bNama\s+Lat(?:in|it)\s*:",
                    context,
                    flags=re.IGNORECASE,
                ):
                    continue

                encoded_image = metadata.get("image_data_base64")
                if not isinstance(encoded_image, str):
                    continue
                try:
                    stored_image = base64.b64decode(encoded_image, validate=True)
                    stored_hash = _difference_hash(stored_image)
                except (OSError, ValueError) as exc:
                    _LOGGER.warning(
                        "Gambar terindeks %s tidak dapat dicocokkan: %s",
                        metadata.get("image_path", "unknown"),
                        exc,
                    )
                    continue

                clean_metadata = {
                    key: value
                    for key, value in metadata.items()
                    if key != "image_data_base64"
                }
                image_hashes.append((stored_hash, clean_metadata, context))

            self._plant_image_hash_cache = (self._last_db_mtime, image_hashes)

        image_hashes = self._plant_image_hash_cache[1]
        if not image_hashes:
            return None
        best_hash, best_metadata, best_context = min(
            image_hashes,
            key=lambda item: (query_hash ^ item[0]).bit_count(),
        )
        distance = (query_hash ^ best_hash).bit_count()
        if distance > max_hash_distance:
            return None
        return {
            **best_metadata,
            "page_content": best_context,
            "hash_distance": distance,
        }

    def get_plant_catalog(self) -> list[dict[str, Any]]:
        collection = self.get_collection()
        cache_key = (self._last_db_mtime, collection.count())
        if (
            self._plant_catalog_cache is None
            or self._plant_catalog_cache[0] != cache_key
        ):
            plants: dict[str, dict[str, Any]] = {}
            documents = [doc for _, _, doc, _ in self._get_text_pages_cached()]

            def catalog_key(value: str) -> str:
                return re.sub(r"[^a-z0-9]", "", value.casefold())

            def add_aliases(target: dict[str, Any], candidates: list[str]) -> None:
                aliases = target.setdefault("aliases", [])
                seen_keys = {catalog_key(target["name"]), *(catalog_key(a) for a in aliases)}
                for cand in candidates:
                    clean = re.sub(r"\s+", " ", cand).strip(" \t\r\n:;,.")
                    key = catalog_key(clean)
                    if clean and len(key) >= 3 and key not in seen_keys:
                        aliases.append(clean)
                        seen_keys.add(key)

            def build_spelling_aliases(name_value: str) -> list[str]:
                out = [name_value]
                if "/" in name_value:
                    out.extend(part.strip() for part in name_value.split("/") if part.strip())
                lower = name_value.casefold()
                if "serai" in lower:
                    out.append(re.sub(r"serai", "sereh", lower, flags=re.IGNORECASE))
                    out.append(re.sub(r"serai\s*", "serai ", lower, flags=re.IGNORECASE))
                if "sereh" in lower:
                    out.append(re.sub(r"sereh", "serai", lower, flags=re.IGNORECASE))
                if "babadotan" in lower:
                    out.extend(["Babandotan", "Bandotan"])
                if "babandotan" in lower:
                    out.extend(["Babadotan", "Bandotan"])
                if "belimbing" in lower:
                    out.append(re.sub(r"belimbing", "blimbing", lower, flags=re.IGNORECASE))
                if "temulawak" in lower:
                    out.append("Temu Lawak")
                if "jago ungu" in lower:
                    out.append("Jarong Ungu")
                if "bunga telang" in lower:
                    out.append("Kembang Telang")
                if "bunga pukul empat" in lower:
                    out.append("Bunga Pukul 4")
                if "lengkuas" in lower:
                    out.append("Laos")
                if "laos" in lower:
                    out.append("Lengkuas")
                if "eucalyptus" in lower:
                    out.append("Kayu Putih")
                return out

            for document in documents:
                if not document:
                    continue
                clean_doc = _clean_page_text_for_snippet(document)
                latin_match = re.search(
                    r"\bNama\s+Lat(?:in|it)\s*[:\uFF1A]?\s*"
                    r"([A-Za-z][A-Za-z.-]*(?:\s+[A-Za-z][A-Za-z.-]*)?)",
                    clean_doc,
                    flags=re.IGNORECASE,
                )
                if not latin_match:
                    continue

                title_lines = clean_doc[: latin_match.start()].splitlines()
                name = ""
                for line in reversed(title_lines):
                    candidate = re.sub(r"^\s*\d+\s*", "", line).strip()
                    candidate = re.sub(
                        r"(?i)^.*?Buku Saku Tanaman OBAT\s*",
                        "",
                        candidate,
                    ).strip()
                    if candidate and re.search(r"[A-Za-z]", candidate):
                        name = candidate
                        break
                if not name:
                    continue

                name = re.sub(r"[\uFFFD\u2013\u2014]", "-", name)
                name = re.sub(r"\s*-\s*", "-", name)
                name = re.sub(r"\s+", " ", name).title()
                latin_name = " ".join(latin_match.group(1).split())
                family_match = re.search(
                    r"\bFamili\s*[:\uFF1A]?\s*([A-Za-z-]+)",
                    clean_doc,
                    flags=re.IGNORECASE,
                )
                local_aliases: list[str] = []
                local_match = re.search(
                    r"(?im)\bNama\s+Daerah\s*[:\uFF1A]?\s*(.*?)(?=(?:\n\s*(?:Famili|Bagian|Bahan|Khasiat|Manfaat)\b)|\Z)",
                    clean_doc,
                    flags=re.DOTALL,
                )
                if local_match:
                    raw_local = re.sub(r"\s+", " ", local_match.group(1)).strip(" \t\r\n:;,.")
                    for part in re.split(r"[,;/]", raw_local):
                        cleaned_part = re.sub(r"\([^)]*\)", "", part).strip(" \t\r\n.")
                        if cleaned_part and not re.search(r"^(?:dan|atau)\b", cleaned_part, re.IGNORECASE):
                            local_aliases.append(cleaned_part)
                        elif cleaned_part:
                            stripped_dan = re.sub(r"^(?:dan|atau)\s+", "", cleaned_part, flags=re.IGNORECASE).strip()
                            if stripped_dan:
                                local_aliases.append(stripped_dan)

                entry = plants.setdefault(
                    name.casefold(),
                    {
                        "name": name,
                        "latin_name": latin_name,
                        "family": family_match.group(1) if family_match else "-",
                        "visual_traits": [],
                        "aliases": [],
                    },
                )
                add_aliases(entry, build_spelling_aliases(name) + local_aliases)

            def parse_visual_traits(document: str) -> list[dict[str, Any]]:
                primary_text = re.split(
                    r"\n\s*Teks hasil OCR visual:\s*\n",
                    document,
                    maxsplit=1,
                    flags=re.IGNORECASE,
                )[0]
                if "ciri-ciri 54 tanaman obat" not in primary_text.casefold():
                    return []

                headers = list(
                    re.finditer(
                        r"(?m)^\s*\d{1,2}\.\s*(.+?)\s*$",
                        primary_text,
                    )
                )
                parsed: list[dict[str, Any]] = []
                for index, header in enumerate(headers):
                    next_start = (
                        headers[index + 1].start()
                        if index + 1 < len(headers)
                        else len(primary_text)
                    )
                    title = header.group(1).strip()
                    title_match = re.match(r"(.+?)\s*\(([^()]*)\)\s*$", title)
                    name = title_match.group(1).strip() if title_match else title
                    latin_name = (
                        title_match.group(2).strip()
                        if title_match
                        else "-"
                    )

                    traits: list[str] = []
                    for line in primary_text[header.end() : next_start].splitlines():
                        trait = re.sub(
                            r"^[\s\u2022\u25cf\u25aa\uFFFD*\-]+",
                            "",
                            line,
                        ).strip()
                        if not trait or re.match(
                            r"^(Ciri-Ciri 54 Tanaman Obat|Halaman\s+\d+|Isi dokumen:|Sumber:)",
                            trait,
                            flags=re.IGNORECASE,
                        ):
                            continue
                        traits.append(re.sub(r"\s+", " ", trait))

                    if name and traits:
                        parsed.append(
                            {
                                "name": name,
                                "latin_name": latin_name or "-",
                                "visual_traits": traits,
                            }
                        )
                return parsed

            by_name = {
                catalog_key(plant["name"]): plant
                for plant in plants.values()
            }
            by_alias = {
                catalog_key(alias): plant
                for plant in plants.values()
                for alias in plant.get("aliases", [])
            }
            by_latin = {
                catalog_key(plant["latin_name"]): plant
                for plant in plants.values()
                if plant["latin_name"] != "-"
            }
            for document in documents:
                if not document:
                    continue
                for trait_entry in parse_visual_traits(document):
                    trait_name_key = catalog_key(trait_entry["name"])
                    trait_latin_key = catalog_key(trait_entry["latin_name"])
                    plant = (
                        by_name.get(trait_name_key)
                        or by_latin.get(trait_latin_key)
                        or by_alias.get(trait_name_key)
                    )
                    if plant is None:
                        clean_trait_name = re.sub(r"\s+", " ", trait_entry["name"]).title()
                        plant = {
                            "name": clean_trait_name,
                            "latin_name": trait_entry["latin_name"],
                            "family": "-",
                            "visual_traits": [],
                            "aliases": [],
                        }
                        add_aliases(plant, build_spelling_aliases(clean_trait_name))
                        plants[plant["name"].casefold()] = plant
                        by_name[catalog_key(plant["name"])] = plant
                        for alias in plant["aliases"]:
                            by_alias.setdefault(catalog_key(alias), plant)
                        if plant["latin_name"] != "-":
                            by_latin[catalog_key(plant["latin_name"])] = plant
                    else:
                        add_aliases(plant, build_spelling_aliases(trait_entry["name"]))
                        for alias in plant["aliases"]:
                            by_alias.setdefault(catalog_key(alias), plant)
                    plant["visual_traits"] = trait_entry["visual_traits"]
                    if plant["latin_name"] == "-" and trait_entry["latin_name"] != "-":
                        plant["latin_name"] = trait_entry["latin_name"]

            catalog = sorted(plants.values(), key=lambda plant: plant["name"])
            self._plant_catalog_cache = (cache_key, catalog)

        return [
            {
                **plant,
                "visual_traits": list(plant["visual_traits"]),
                "aliases": list(plant.get("aliases", [])),
            }
            for plant in self._plant_catalog_cache[1]
        ]

    def count_text_pages(self) -> int:
        collection = self.get_collection()
        page_ids = collection.get(where={"kind": "page"}, include=[])["ids"]
        legacy_ids = collection.get(where={"kind": "text"}, include=[])["ids"]
        return len(page_ids) + len(legacy_ids)

    def list_documents(self) -> list[DocumentInfo]:
        collection = self.get_collection()
        data = collection.get(where={"kind": "page"}, include=["metadatas"])
        image_ids = collection.get(where={"kind": "image"}, include=[])["ids"]

        image_counts: dict[str, int] = {}
        for image_id in image_ids:
            document_id = image_id.split(":", 1)[0]
            image_counts[document_id] = image_counts.get(document_id, 0) + 1

        documents: dict[str, dict[str, Any]] = {}
        for metadata in data.get("metadatas") or []:
            document_id = str(metadata["document_id"])
            doc = documents.setdefault(
                document_id,
                {
                    "id": document_id,
                    "filename": str(metadata["filename"]),
                    "pages": 0,
                    "images": image_counts.get(document_id, 0),
                    "ocr_pages": 0,
                    "tables": 0,
                },
            )
            doc["pages"] += 1
            doc["ocr_pages"] += int(bool(metadata.get("has_ocr")))
            doc["tables"] += int(metadata.get("table_count", 0))

        ordered = sorted(documents.values(), key=lambda item: item["filename"].casefold())
        return [DocumentInfo(**item) for item in ordered]

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        max_distance: float = 1.85,
        extra_keywords: list[str] | None = None,
    ) -> list[SourceCitation]:
        collection = self.get_collection()
        total_pages = self.count_text_pages()
        if total_pages == 0:
            return []

        keywords = _expand_synonym_terms(query, _extract_keywords(query))
        if extra_keywords:
            for item in extra_keywords:
                for kw in _extract_keywords(item):
                    if kw not in keywords:
                        keywords.append(kw)

        candidate_k = min(max(top_k * 4, 20), total_pages)
        result = collection.query(
            query_texts=[query],
            where={"kind": {"$in": ["page", "text"]}},
            n_results=candidate_k,
            include=["documents", "metadatas", "distances"],
        )

        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]

        candidates: dict[tuple[str, int], dict[str, Any]] = {}

        for record_id, doc_text, meta, distance in zip(ids, docs, metas, dists):
            if not doc_text or not meta:
                continue
            document_id = str(meta.get("document_id", record_id.split(":", 1)[0]))
            page = int(meta.get("page", 0))
            key = (document_id, page)
            if key not in candidates:
                candidates[key] = {
                    "document_id": document_id,
                    "page": page,
                    "doc_text": doc_text,
                    "meta": meta,
                    "distance": float(distance),
                }

        # Hybrid step: always scan stored pages for exact keyword matches so specific
        # plant names (e.g. "sirih", "sambiloto") are never missed by English embeddings.
        if keywords:
            all_pages = collection.get(
                where={"kind": {"$in": ["page", "text"]}},
                include=["documents", "metadatas"],
            )
            for record_id, doc_text, meta in zip(
                all_pages.get("ids") or [],
                all_pages.get("documents") or [],
                all_pages.get("metadatas") or [],
            ):
                if not doc_text or not meta:
                    continue
                document_id = str(meta.get("document_id", record_id.split(":", 1)[0]))
                page = int(meta.get("page", 0))
                key = (document_id, page)
                if key in candidates:
                    continue
                lexical_score, hits = _compute_lexical_score(doc_text, keywords)
                if hits > 0 and lexical_score > 0:
                    candidates[key] = {
                        "document_id": document_id,
                        "page": page,
                        "doc_text": doc_text,
                        "meta": meta,
                        "distance": 1.35,
                    }

        scored_items: list[tuple[float, SourceCitation]] = []
        for entry in candidates.values():
            doc_text = entry["doc_text"]
            meta = entry["meta"]
            dist_val = entry["distance"]
            semantic_score = max(0.0, min(1.0, 1.0 - (dist_val / 2.0)))
            lexical_score, hits = _compute_lexical_score(doc_text, keywords)
            penalty = _noise_penalty(doc_text)

            if dist_val > max_distance and hits == 0:
                continue

            if keywords:
                combined_score = max(
                    0.0,
                    min(1.0, (0.35 * semantic_score) + (0.65 * lexical_score) - penalty),
                )
            else:
                combined_score = max(0.0, min(1.0, semantic_score - penalty))

            snapshot_path = meta.get("snapshot_path")
            citation = SourceCitation(
                document_id=entry["document_id"],
                filename=str(meta.get("filename", "Dokumen PDF")),
                page=entry["page"],
                snippet=_make_snippet(doc_text, keywords),
                score=round(combined_score, 4),
                distance=round(dist_val, 4),
                has_ocr=bool(meta.get("has_ocr", False)),
                table_count=int(meta.get("table_count", 0)),
                snapshot_url=f"/pdf-assets/pages/{snapshot_path}" if snapshot_path else None,
                kind=str(meta.get("kind", "page")),
            )
            scored_items.append((combined_score, citation))

        scored_items.sort(key=lambda pair: pair[0], reverse=True)
        return [citation for _, citation in scored_items[:top_k]]

    def search_plant_section(
        self,
        plant_name: str,
        latin_name: str,
        query: str,
    ) -> list[SourceCitation]:
        entries = self._get_text_pages_cached()
        catalog = self.get_plant_catalog()

        def norm(value: str) -> str:
            return re.sub(r"[^a-z0-9]", "", value.casefold())

        plants_by_latin = {
            norm(str(plant["latin_name"])): plant
            for plant in catalog
            if plant.get("latin_name") and plant["latin_name"] != "-"
        }
        target_plant = next(
            (
                plant
                for plant in catalog
                if norm(plant["name"]) == norm(plant_name)
                or (latin_name and latin_name != "-" and norm(plant["latin_name"]) == norm(latin_name))
                or any(norm(alias) == norm(plant_name) for alias in plant.get("aliases", []))
            ),
            None,
        )
        target_name_keys = (
            {norm(target_plant["name"]), *(norm(a) for a in target_plant.get("aliases", []))}
            if target_plant
            else {norm(plant_name)}
        )
        target_latin_key = (
            norm(str(target_plant["latin_name"]))
            if target_plant and target_plant.get("latin_name")
            else norm(latin_name)
        )

        section_headers: dict[tuple[str, int], dict[str, Any]] = {}

        for document_id, page_number, document, _ in entries:
            header_text = _clean_page_text_for_snippet(document)[:900]
            latin_match = re.search(
                r"\bNama\s+Lat(?:in|it)\s*[:\uFF1A]?\s*"
                r"([A-Za-z][A-Za-z.-]*(?:\s+[A-Za-z][A-Za-z.-]*)?)",
                header_text,
                flags=re.IGNORECASE,
            )
            if not latin_match:
                continue
            header_latin = norm(latin_match.group(1))
            header_name_text = norm(header_text[: latin_match.start()])
            header_plant = plants_by_latin.get(header_latin)
            if not header_plant:
                header_plant = next(
                    (
                        p
                        for p in catalog
                        if any(
                            len(norm(lbl)) >= 4 and norm(lbl) in header_name_text
                            for lbl in (p["name"], *p.get("aliases", []))
                        )
                    ),
                    None,
                )
            if header_plant and any(
                len(norm(lbl)) >= 4 and norm(lbl) in header_name_text
                for lbl in (header_plant["name"], *header_plant.get("aliases", []))
            ):
                section_headers[(document_id, page_number)] = header_plant

        entries.sort(key=lambda item: (item[0], item[1]))
        target_headers = [
            key
            for key, plant in section_headers.items()
            if (
                norm(str(plant["name"])) in target_name_keys
                or (target_latin_key and norm(str(plant["latin_name"])) == target_latin_key)
            )
        ]
        if not target_headers:
            return []

        other_plant_labels = {
            norm(lbl)
            for plant in catalog
            if norm(plant["name"]) not in target_name_keys
            for lbl in (plant["name"], *plant.get("aliases", []))
            if len(norm(lbl)) >= 4
        }

        target_keys: set[tuple[str, int]] = set()
        for document_id, start_page in target_headers:
            collecting = False
            for entry_document_id, page_number, document, _ in entries:
                if entry_document_id != document_id:
                    continue
                if page_number == start_page:
                    collecting = True
                    target_keys.add((document_id, page_number))
                    continue
                if not collecting:
                    continue
                if (document_id, page_number) in section_headers:
                    break
                clean_cont = re.sub(r"\s+", " ", _clean_page_text_for_snippet(document)).strip()
                is_stub = len(clean_cont) < 160 and not re.search(
                    r"\b(?:khasiat|manfaat|resep|bahan|ramuan|cara|pemakaian|perhatian|"
                    r"peringatan|kontraindikasi|efek|indikasi|lama\s+pengobatan|"
                    r"diminum|direbus|dioles|diseduh)\b",
                    clean_cont,
                    flags=re.IGNORECASE,
                )
                is_back_cover = bool(
                    re.search(r"Diterbitkan\s*oleh|Cetakan\s*V", clean_cont, re.IGNORECASE)
                )
                if is_back_cover:
                    break
                if is_stub:
                    stub_norm = norm(clean_cont)
                    if any(lbl in stub_norm for lbl in other_plant_labels):
                        break
                    continue
                target_keys.add((document_id, page_number))

        keywords = _expand_synonym_terms(query, _extract_keywords(f"{plant_name} {latin_name} {query}"))
        source_items: list[tuple[float, SourceCitation]] = []
        for document_id, page_number, document, metadata in entries:
            if (document_id, page_number) not in target_keys:
                continue
            lexical_score, _ = _compute_lexical_score(document, keywords)
            snapshot_path = metadata.get("snapshot_path")
            page_text = _clean_page_text_for_snippet(document)
            source = SourceCitation(
                document_id=document_id,
                filename=str(metadata.get("filename", "Dokumen PDF")),
                page=page_number,
                snippet=page_text[:3000],
                score=round(lexical_score, 4),
                distance=1.35,
                has_ocr=bool(metadata.get("has_ocr", False)),
                table_count=int(metadata.get("table_count", 0)),
                snapshot_url=(
                    f"/pdf-assets/pages/{snapshot_path}" if snapshot_path else None
                ),
                kind=str(metadata.get("kind", "page")),
            )
            source_items.append((lexical_score, source))

        source_items.sort(key=lambda item: (item[1].document_id, item[1].page))
        return [source for _, source in source_items]

    def search_plants_by_condition(
        self,
        query: str,
        *,
        limit: int = 12,
    ) -> list[dict[str, Any]]:
        """Find catalog plants whose own section mentions the requested condition/use."""
        direct_keywords = _extract_keywords(query)
        keywords = _expand_synonym_terms(query, direct_keywords)
        if not keywords:
            return []
        catalog = self.get_plant_catalog()
        matches: list[dict[str, Any]] = []
        for plant in catalog:
            sections = self.search_plant_section(
                str(plant["name"]),
                str(plant["latin_name"]),
                query,
            )
            if not sections:
                continue
            combined_text = "\n".join(src.snippet for src in sections)
            clean_lower = combined_text.casefold()
            uses_match = re.search(
                r"(?:Khasiat\s+dan\s+Kegunaan|Manfaat\s+dan\s+Kegunaan|Indikasi|Efek\s+Farmakologis)\s*[:\uFF1A]?\s*(.*?)(?=(?:Resep\s+[Tt]radisional|Buku\s+Saku|Sumber|\Z))",
                combined_text,
                flags=re.IGNORECASE | re.DOTALL,
            )
            uses_text = uses_match.group(1).casefold() if uses_match else ""
            uses_hits = sum(
                1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", uses_text)
            )
            direct_hits = sum(
                1 for kw in direct_keywords if re.search(rf"\b{re.escape(kw)}\b", clean_lower)
            )
            full_hits = sum(
                1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", clean_lower)
            )
            if full_hits == 0:
                continue
            if uses_hits == 0:
                non_ingredient_text = re.sub(
                    r"(?im)^\s*(?:Bahan|Ramuan)\s*[:\uFF1A].*$",
                    "",
                    combined_text,
                ).casefold()
                non_ing_hits = sum(
                    1 for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", non_ingredient_text)
                )
                if non_ing_hits == 0:
                    continue
            raw_uses = (
                re.sub(r"\s+", " ", uses_match.group(1)).strip(" \t\r\n:;,.")
                if uses_match
                else ""
            )
            if len(raw_uses) > 200:
                sentences = re.split(r"(?<=[.!?])\s+", raw_uses)
                matching_sentences = [
                    s for s in sentences
                    if any(re.search(rf"\b{re.escape(kw)}\b", s, re.IGNORECASE) for kw in keywords)
                ]
                if matching_sentences:
                    raw_uses = matching_sentences[0][:220].rstrip()
                else:
                    raw_uses = raw_uses[:200].rstrip() + "..."
            score = (direct_hits * 3.0) + (uses_hits * 2.0) + full_hits
            matches.append(
                {
                    "plant": plant,
                    "sources": sections,
                    "score": score,
                    "uses_summary": raw_uses,
                }
            )
        matches.sort(key=lambda item: (-item["score"], item["plant"]["name"]))
        return matches[:limit]

    def search_plant_traits(
        self,
        plant_name: str,
        latin_name: str,
    ) -> list[SourceCitation]:
        collection = self.get_collection()
        pages = collection.get(
            where={"kind": {"$in": ["page", "text"]}},
            include=["documents", "metadatas"],
        )
        normalize = lambda value: re.sub(r"[^a-z0-9]", "", value.casefold())
        target_labels = {normalize(plant_name), normalize(latin_name)}
        for plant in self.get_plant_catalog():
            plant_labels = {
                normalize(str(plant["name"])),
                normalize(str(plant["latin_name"])),
                *(normalize(str(alias)) for alias in plant.get("aliases", [])),
            }
            if target_labels.intersection(plant_labels - {""}):
                target_labels.update(plant_labels - {""})
                break

        for document, metadata in zip(
            pages.get("documents") or [],
            pages.get("metadatas") or [],
        ):
            if not document or not metadata:
                continue
            page_text = _clean_page_text_for_snippet(document)
            if "ciri-ciri 54 tanaman obat" not in page_text.casefold():
                continue
            headers = list(
                re.finditer(r"(?m)^\s*\d{1,2}\.\s*(.+?)\s*$", page_text)
            )
            for index, header in enumerate(headers):
                title = header.group(1).strip()
                title_match = re.match(r"(.+?)\s*\(([^()]*)\)\s*$", title)
                name = title_match.group(1).strip() if title_match else title
                latin = title_match.group(2).strip() if title_match else ""
                if not target_labels.intersection({normalize(name), normalize(latin)}):
                    continue
                end = (
                    headers[index + 1].start()
                    if index + 1 < len(headers)
                    else len(page_text)
                )
                snapshot_path = metadata.get("snapshot_path")
                return [
                    SourceCitation(
                        document_id=str(metadata.get("document_id", "")),
                        filename=str(metadata.get("filename", "Dokumen PDF")),
                        page=int(metadata.get("page", 0)),
                        snippet=page_text[header.start() : end].strip()[:3000],
                        score=1.0,
                        distance=0.0,
                        has_ocr=bool(metadata.get("has_ocr", False)),
                        table_count=int(metadata.get("table_count", 0)),
                        snapshot_url=(
                            f"/pdf-assets/pages/{snapshot_path}"
                            if snapshot_path
                            else None
                        ),
                        kind=str(metadata.get("kind", "page")),
                    )
                ]
        return []
