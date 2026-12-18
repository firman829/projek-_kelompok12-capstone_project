import base64
import importlib.util
import mimetypes
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.services.rag_store import RagStore


IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".jp2", ".png", ".tif", ".tiff"}
MAX_PDF_SIZE = 50 * 1024 * 1024


def _load_module(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Tidak dapat memuat modul {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PdfManagerBridge:
    """Shares pdf_manager's extraction pipeline and storage layout."""

    def __init__(self, pdf_manager_dir: Path, rag_store: RagStore):
        self.pdf_manager_dir = Path(pdf_manager_dir)
        self.rag_store = rag_store
        self.pdf_storage = self.pdf_manager_dir / "storage" / "pdf"
        self.image_storage = self.pdf_manager_dir / "storage" / "images"
        self.page_storage = self.pdf_manager_dir / "storage" / "pages"
        self.pdf_storage.mkdir(parents=True, exist_ok=True)
        self.image_storage.mkdir(parents=True, exist_ok=True)
        self.page_storage.mkdir(parents=True, exist_ok=True)
        self._pdf_processor = None
        self._chroma_helper = None

    def _get_pdf_processor(self):
        if self._pdf_processor is None:
            processor_path = self.pdf_manager_dir / "backend" / "pdf_processor.py"
            self._pdf_processor = _load_module("pdf_manager_pdf_processor", processor_path)
        return self._pdf_processor

    def _get_chroma_helper(self):
        if self._chroma_helper is None:
            chroma_path = self.pdf_manager_dir / "backend" / "chroma.py"
            self._chroma_helper = _load_module("pdf_manager_chroma", chroma_path)
        return self._chroma_helper

    def ingest_pdf(self, filename: str, content: bytes) -> dict[str, Any]:
        processor = self._get_pdf_processor()
        chroma_helper = self._get_chroma_helper()
        collection = self.rag_store.get_collection()

        pages, extracted_images, page_snapshots, table_count = processor.extract_pdf_content(content)
        document_id = uuid4().hex
        stored_filename = f"{document_id}_{filename}"
        (self.pdf_storage / stored_filename).write_bytes(content)

        page_context = {int(page["page"]): str(page["text"]) for page in pages}
        image_records = []
        for image in extracted_images:
            extension = Path(str(image["name"])).suffix.lower()
            if extension not in IMAGE_EXTENSIONS:
                extension = ".bin"
            image_filename = f"{document_id}_p{image['page']}_i{image['index']}{extension}"
            (self.image_storage / image_filename).write_bytes(bytes(image["data"]))
            image_records.append(
                {
                    "page": int(image["page"]),
                    "index": int(image["index"]),
                    "path": image_filename,
                    "data_base64": base64.b64encode(bytes(image["data"])).decode("ascii"),
                    "media_type": mimetypes.guess_type(image_filename)[0] or "application/octet-stream",
                    "context_text": page_context.get(int(image["page"]), ""),
                }
            )

        snapshot_records = []
        for snapshot in page_snapshots:
            snapshot_filename = f"{document_id}_p{snapshot['page']}.jpg"
            (self.page_storage / snapshot_filename).write_bytes(bytes(snapshot["data"]))
            snapshot_records.append(
                {
                    "page": int(snapshot["page"]),
                    "path": snapshot_filename,
                    "data_base64": base64.b64encode(bytes(snapshot["data"])).decode("ascii"),
                    "media_type": "image/jpeg",
                    "context_text": page_context.get(int(snapshot["page"]), ""),
                }
            )

        for page in pages:
            snapshot = snapshot_records[int(page["page"]) - 1]
            page["snapshot_path"] = snapshot["path"]

        page_count = chroma_helper.save_pages(collection, filename, document_id, pages)
        image_count = chroma_helper.save_images(collection, filename, document_id, image_records)
        snapshot_count = chroma_helper.save_page_snapshots(
            collection,
            filename,
            document_id,
            snapshot_records,
        )
        self.rag_store.refresh_client()

        return {
            "filename": filename,
            "document_id": document_id,
            "pages_saved": page_count,
            "images_saved": image_count,
            "tables_found": table_count,
            "ocr_pages": sum(bool(page["ocr_used"]) for page in pages),
            "page_snapshots_saved": snapshot_count,
            "stored_pages": self.rag_store.count_text_pages(),
        }

    def delete_document(self, document_id: str) -> dict[str, int]:
        chroma_helper = self._get_chroma_helper()
        collection = self.rag_store.get_collection()
        deleted_records = chroma_helper.delete_document_records(collection, document_id)
        if not deleted_records:
            return {"deleted_records": 0, "deleted_images": 0, "deleted_snapshots": 0, "stored_pages": self.rag_store.count_text_pages()}

        for path in self.pdf_storage.glob(f"{document_id}_*"):
            path.unlink(missing_ok=True)
        deleted_images = list(self.image_storage.glob(f"{document_id}_*"))
        for path in deleted_images:
            path.unlink(missing_ok=True)
        deleted_snapshots = list(self.page_storage.glob(f"{document_id}_*"))
        for path in deleted_snapshots:
            path.unlink(missing_ok=True)

        self.rag_store.refresh_client()
        return {
            "deleted_records": deleted_records,
            "deleted_images": len(deleted_images),
            "deleted_snapshots": len(deleted_snapshots),
            "stored_pages": self.rag_store.count_text_pages(),
        }
