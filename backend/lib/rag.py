"""Retrieval engine for the RAG layer.

Deterministic, dependency-light lexical retrieval (BM25 with a per-chunk length
normalisation and a small term-expansion map for Indonesian herbal vocabulary).
Running locally keeps retrieval auditable: every answer cites chunk ids whose
scores can be inspected from the UI.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable, Sequence

import numpy as np

STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "adalah", "itu", "ini",
    "atau", "juga", "akan", "tidak", "bisa", "dapat", "oleh", "sebagai", "karena", "agar",
    "dalam", "ada", "para", "serta", "saat", "telah", "sudah", "masih", "antara", "bagi",
    "saya", "kamu", "anda", "apa", "apakah", "bagaimana", "berapa", "mengapa", "kenapa",
    "the", "of", "and", "a", "is", "to", "in", "for",
}

# Sinonim / istilah populer -> istilah kanonik yang muncul di korpus.
SYNONYMS: dict[str, list[str]] = {
    "jamu": ["ramuan", "tradisional"],
    "khasiat": ["manfaat", "khasiat"],
    "manfaat": ["khasiat", "manfaat"],
    "mencret": ["diare", "antidiare"],
    "diare": ["diare", "antidiare"],
    "darah tinggi": ["hipertensi", "antihipertensi"],
    "hipertensi": ["hipertensi", "antihipertensi"],
    "kencing manis": ["diabetes", "antidiabetes"],
    "diabetes": ["diabetes", "antidiabetes"],
    "gula darah": ["glukosa", "antidiabetes", "diabetes"],
    "sakit maag": ["lambung", "gastritis", "pencernaan"],
    "maag": ["lambung", "gastritis", "pencernaan"],
    "anyang": ["antiinflamasi", "peradangan"],
    "radang": ["antiinflamasi", "peradangan"],
    "bengkak": ["antiinflamasi", "peradangan"],
    "batuk": ["ekspektoran", "batuk"],
    "dosis": ["dosis", "pemakaian", "aturan"],
    "cara pakai": ["pemakaian", "resep", "ramuan"],
    "efek samping": ["kontraindikasi", "keamanan", "peringatan"],
    "aman": ["keamanan", "kontraindikasi"],
    "ibu hamil": ["hamil", "kontraindikasi"],
    "imun": ["imunomodulator", "daya tahan"],
    "daya tahan": ["imunomodulator", "imunitas"],
    "ginjal": ["ginjal", "diuretik", "batu ginjal"],
    "kolesterol": ["kolesterol", "lipid"],
    "luka": ["luka", "antiseptik", "penyembuhan"],
    "cacing": ["antelmintik", "cacing"],
    "napas": ["asma", "pernapasan", "bronkitis"],
    "mual": ["antiemetik", "mual"],
    "pegal": ["analgesik", "nyeri"],
    "nyeri": ["analgesik", "nyeri"],
}

TOKEN_RE = re.compile(r"[a-z0-9]+")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    """Lowercase word tokens; drops stopwords and 1-char noise by default."""
    tokens = [t for t in TOKEN_RE.findall(text.lower()) if len(t) > 1]
    if keep_stopwords:
        return tokens
    return [t for t in tokens if t not in STOPWORDS]


def expand_query(query: str, tokenizer=tokenize) -> list[str]:
    """Tokens + synonyms/phrase expansions so colloquial questions still hit the corpus."""
    lowered = query.lower()
    terms = tokenizer(query)
    for phrase, extra in SYNONYMS.items():
        if phrase in lowered:
            terms.extend(tokenizer(" ".join(extra)))
    return terms


def chunk_text(text: str, max_chars: int = 760, overlap_sentences: int = 1) -> list[str]:
    """Sentence-aware chunking with a one-sentence overlap to keep context across boundaries."""
    clean = " ".join(text.split())
    if not clean:
        return []
    sentences = [s for s in SENTENCE_SPLIT_RE.split(clean) if s.strip()]
    chunks: list[str] = []
    current: list[str] = []
    size = 0
    for sentence in sentences:
        if size + len(sentence) > max_chars and current:
            chunks.append(" ".join(current))
            current = current[-overlap_sentences:] if overlap_sentences else []
            size = sum(len(s) + 1 for s in current)
        current.append(sentence)
        size += len(sentence) + 1
    if current:
        chunks.append(" ".join(current))
    return chunks


class BM25Index:
    """In-memory BM25 index built from the corpus on every query.

    The corpus is small (hundreds of chunks), so rebuilding per request keeps the
    index always consistent with MongoDB without a cache-invalidation problem.
    """

    k1 = 1.5
    b = 0.75

    def __init__(self, documents: Sequence[tuple[str, str]]):
        """`documents` is a sequence of (chunk_id, text)."""
        self.ids = [doc_id for doc_id, _ in documents]
        self.tokens = [tokenize(text) for _, text in documents]
        self.lengths = np.array([len(t)
                                for t in self.tokens], dtype=np.float32)
        self.avg_len = float(self.lengths.mean()) if len(self.lengths) else 1.0
        self.term_freqs = [Counter(t) for t in self.tokens]
        df: Counter[str] = Counter()
        for tf in self.term_freqs:
            df.update(tf.keys())
        n = max(len(documents), 1)
        self.idf = {
            term: math.log(1 + (n - count + 0.5) / (count + 0.5)) for term, count in df.items()
        }
        self.vocabulary_size = len(self.idf)

    def _score(self, idx: int, terms: Sequence[str]) -> float:
        tf = self.term_freqs[idx]
        length = self.lengths[idx] or 1.0
        score = 0.0
        for term in terms:
            freq = tf.get(term)
            if not freq:
                continue
            idf = self.idf.get(term, 0.0)
            denominator = freq + self.k1 * \
                (1 - self.b + self.b * length / self.avg_len)
            score += idf * (freq * (self.k1 + 1)) / denominator
        return score

    def search(self, query: str, top_k: int = 5) -> list[tuple[str, float, list[str]]]:
        terms = expand_query(query)
        if not terms:
            return []
        scored = [(idx, self._score(idx, terms))
                  for idx in range(len(self.ids))]
        scored.sort(key=lambda item: item[1], reverse=True)
        top = [item for item in scored[:top_k] if item[1] > 0]
        if not top:
            return []
        best = top[0][1]
        results = []
        for idx, score in top:
            results.append((self.ids[idx], round(
                score / best if best else 0.0, 4), terms))
        return results


def build_index(documents: Iterable[tuple[str, str]]) -> BM25Index:
    return BM25Index(list(documents))
