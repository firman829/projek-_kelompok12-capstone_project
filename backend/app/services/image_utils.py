import base64
from io import BytesIO

from PIL import Image, ImageOps, UnidentifiedImageError


def prepare_image_base64(
    raw_bytes: bytes,
    *,
    max_bytes: int = 15 * 1024 * 1024,
    max_dimension: int = 640,
) -> str:
    """Validate, EXIF-orient, resize if oversized, and encode an image as JPEG base64."""
    if not raw_bytes:
        raise ValueError("File gambar kosong.")
    if len(raw_bytes) > max_bytes:
        raise ValueError("Ukuran gambar melebihi batas maksimum 15 MB.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode not in ("RGB", "L"):
                img = img.convert("RGB")
            elif img.mode == "L":
                img = img.convert("RGB")

            width, height = img.size
            if max(width, height) > max_dimension:
                img.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)

            output = BytesIO()
            img.save(output, format="JPEG", quality=85, optimize=True)
            return base64.b64encode(output.getvalue()).decode("ascii")
    except UnidentifiedImageError as exc:
        raise ValueError("Format gambar tidak dikenali. Gunakan JPG, PNG, atau WEBP.") from exc


def decode_base64_image(image_base64: str, *, max_bytes: int = 15 * 1024 * 1024, max_dimension: int = 640) -> str:
    """Accept raw base64 or a data:image/...;base64,... URI and normalize to JPEG base64."""
    payload = image_base64.strip()
    if payload.startswith("data:") and "," in payload:
        payload = payload.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Data gambar base64 tidak valid.") from exc

    return prepare_image_base64(raw_bytes, max_bytes=max_bytes, max_dimension=max_dimension)
