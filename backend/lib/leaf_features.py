"""Pengolahan citra (tier-1 pipeline): ekstraksi ciri morfologi daun dari foto.

Semua perhitungan dilakukan lokal dengan Pillow + numpy — tidak ada panggilan
jaringan, sehingga skor lokal dapat direproduksi dan diaudit. Hasilnya berupa
vektor ciri ternormalisasi (0..1) yang dibandingkan dengan profil morfologi
referensi tiap spesies (koleksi `plants.leaf_profile`).
"""

from __future__ import annotations

import base64
import io
import math
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageOps

ANALYSIS_MAX = 480
THUMB_MAX = 240
FEATURE_KEYS = (
    "aspect_ratio",
    "eccentricity",
    "solidity",
    "green_ratio",
    "hue_mean",
    "saturation_mean",
    "texture_contrast",
    "texture_entropy",
)
SUPPORTED_MIME = {"image/jpeg", "image/png", "image/webp"}
MAX_UPLOAD_BYTES = 8 * 1024 * 1024


class ImageRejected(ValueError):
    """Citra tidak dapat dianalisis (format tidak didukung / tidak ada objek daun)."""


def _rgb_hsv(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    diff = mx - mn
    saturation = np.where(mx > 1e-6, diff / np.maximum(mx, 1e-6), 0.0)
    hue = np.zeros_like(mx)
    safe = diff > 1e-6
    idx = safe & (mx == r)
    hue[idx] = ((g[idx] - b[idx]) / diff[idx]) % 6
    idx = safe & (mx == g)
    hue[idx] = ((b[idx] - r[idx]) / diff[idx]) + 2
    idx = safe & (mx == b)
    hue[idx] = ((r[idx] - g[idx]) / diff[idx]) + 4
    hue = (hue / 6.0) % 1.0
    return r, g, b, hue, saturation


def _foreground_mask(arr: np.ndarray, green_ratio: float) -> np.ndarray:
    """Pisahkan objek daun dari latar: jarak warna terhadap warna latar (median tepi citra)."""
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    background = np.median(border, axis=0)
    distance = np.linalg.norm(arr - background, axis=2)
    border_spread = float(
        np.median(np.linalg.norm(border - background, axis=1)))
    threshold = max(0.14, border_spread * 2.4)
    mask = distance > threshold
    if mask.mean() < 0.06 or mask.mean() > 0.985:
        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        mask = (g > r * 1.02) & (g > b * 1.02)
    if green_ratio < 0.015 and mask.mean() < 0.03:
        raise ImageRejected("tidak ada objek daun yang terdeteksi pada citra")
    return mask, background, threshold


def _laplacian_variance(gray: np.ndarray, mask: np.ndarray) -> float:
    gy, gx = np.gradient(gray)
    lap = np.abs(np.gradient(gx)[0] + np.gradient(gy)[1])
    values = lap[mask] if mask.any() else lap.ravel()
    return float(np.clip(np.std(values) * 6.0, 0.0, 1.0))


def _entropy(gray: np.ndarray, mask: np.ndarray) -> float:
    values = gray[mask] if mask.any() else gray.ravel()
    hist, _ = np.histogram(values, bins=32, range=(0.0, 1.0))
    probs = hist.astype(np.float64) / max(hist.sum(), 1)
    probs = probs[probs > 0]
    return float(np.clip((-np.sum(probs * np.log2(probs))) / 5.0, 0.0, 1.0))


def _shape_metrics(mask: np.ndarray) -> tuple[float, float, float]:
    ys, xs = np.nonzero(mask)
    if len(xs) < 80:
        raise ImageRejected("objek daun terlalu kecil untuk dianalisis")
    points = np.stack([xs.astype(np.float64), ys.astype(np.float64)])
    cov = np.cov(points)
    eigenvalues = np.linalg.eigvalsh(cov)
    minor = max(float(eigenvalues[0]), 1e-3)
    major = max(float(eigenvalues[1]), 1e-3)
    eccentricity = float(
        np.clip(math.sqrt(max(0.0, 1 - minor / major)), 0.0, 0.995))

    center = points.mean(axis=1, keepdims=True)
    _, eigenvectors = np.linalg.eigh(cov)
    aligned = eigenvectors.T @ (points - center)
    span_major = float(aligned[0].max() - aligned[0].min()) or 1.0
    span_minor = float(aligned[1].max() - aligned[1].min()) or 1.0
    raw_ratio = span_major / span_minor
    aspect_ratio = float(np.clip((raw_ratio - 1.0) / 3.0, 0.0, 1.0))
    solidity = float(
        np.clip(len(xs) / (span_major * span_minor * math.pi / 4.0), 0.0, 1.0))
    return aspect_ratio, eccentricity, solidity


def extract_features(data: bytes, *, filename: str = "") -> tuple[dict, str, tuple[int, int]]:
    """Kembalikan (features ternormalisasi, thumbnail data-url, (width, height))."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageRejected("ukuran berkas melebihi 8 MB")
    try:
        image = Image.open(io.BytesIO(data))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except ImageRejected:
        raise
    except Exception as exc:  # noqa: BLE001 — any decode failure is a rejected upload
        raise ImageRejected(
            f"berkas citra tidak dapat dibaca ({exc.__class__.__name__})") from exc

    original_size = image.size
    thumb = image.copy()
    thumb.thumbnail((THUMB_MAX, THUMB_MAX), Image.LANCZOS)
    buffer = io.BytesIO()
    thumb.save(buffer, format="JPEG", quality=72, optimize=True)
    thumbnail_url = "data:image/jpeg;base64," + \
        base64.b64encode(buffer.getvalue()).decode()

    analysis = image.copy()
    analysis.thumbnail((ANALYSIS_MAX, ANALYSIS_MAX), Image.LANCZOS)
    arr = np.asarray(analysis, dtype=np.float32) / 255.0
    height, width = arr.shape[0], arr.shape[1]

    r, g, b, hue, saturation = _rgb_hsv(arr)
    green_mask = (g > r * 1.06) & (g > b * 1.06) & (g > 0.16)
    green_ratio = float(green_mask.mean())
    mask, background, threshold = _foreground_mask(arr, green_ratio)

    aspect_ratio, eccentricity, solidity = _shape_metrics(mask)
    leaf_area_ratio = float(mask.mean())
    hue_mean = float(np.mean(hue[mask])) if mask.any() else float(np.mean(hue))
    saturation_mean = (
        float(np.clip(np.mean(saturation[mask])
              * 1.4, 0.0, 1.0)) if mask.any() else 0.0
    )
    gray = 0.299 * r + 0.587 * g + 0.114 * b

    features = {
        "image_width": width,
        "image_height": height,
        "aspect_ratio": aspect_ratio,
        "eccentricity": eccentricity,
        "solidity": solidity,
        "green_ratio": float(np.clip(green_ratio * 2.2, 0.0, 1.0)),
        "hue_mean": hue_mean,
        "saturation_mean": saturation_mean,
        "texture_contrast": _laplacian_variance(gray, mask),
        "texture_entropy": _entropy(gray, mask),
        "leaf_area_ratio": leaf_area_ratio,
        "background_distance": float(np.linalg.norm(np.mean(arr[mask], axis=0) - background))
        if mask.any()
        else 0.0,
    }
    return features, thumbnail_url, original_size


def _vector(features: dict, keys: Sequence[str] = FEATURE_KEYS) -> np.ndarray:
    return np.array([float(features.get(key, 0.0)) for key in keys], dtype=np.float64)


def local_scores(features: dict, profiles: Iterable[dict]) -> list[dict]:
    """Skor kemiripan lokal untuk setiap spesies (jarak Euclidean ternormalisasi -> softmax)."""
    keys = FEATURE_KEYS
    query = _vector(features, keys)
    entries = list(profiles)
    if not entries:
        return []
    matrix = np.array([_vector(entry.get("leaf_profile", {}), keys)
                      for entry in entries])
    distances = np.linalg.norm(matrix - query, axis=1)
    similarity = np.exp(-(distances**2) / (2 * 0.30**2))
    temperature = 0.045
    shifted = (similarity - similarity.max()) / temperature
    weights = np.exp(shifted)
    probabilities = weights / weights.sum()
    for index, entry in enumerate(entries):
        entry["_distance"] = round(float(distances[index]), 4)
        entry["_similarity"] = round(float(similarity[index]), 4)
        entry["_local_score"] = round(float(probabilities[index]) * 100.0, 1)
    return entries


def morphology_distance(query_features: dict, profile: dict) -> float:
    """Jarak morfologi (0..1) untuk explainability per field ciri."""
    return float(np.linalg.norm(_vector(query_features) - _vector(profile)) / math.sqrt(len(FEATURE_KEYS)))
