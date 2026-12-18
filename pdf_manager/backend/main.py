import base64
import mimetypes
from pathlib import Path
import re
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.chroma import (
	delete_document_records,
	count_text_pages,
	get_collection,
	list_documents,
	save_images,
	save_pages,
	save_page_snapshots,
)
from backend.pdf_processor import extract_pdf_content


PROJECT_ROOT = Path(__file__).resolve().parent.parent
PDF_STORAGE = PROJECT_ROOT / "storage" / "pdf"
IMAGE_STORAGE = PROJECT_ROOT / "storage" / "images"
PAGE_STORAGE = PROJECT_ROOT / "storage" / "pages"
CHROMA_STORAGE = PROJECT_ROOT / "chroma_db"
FRONTEND = PROJECT_ROOT / "frontend"
MAX_PDF_SIZE = 50 * 1024 * 1024
PDF_STORAGE.mkdir(parents=True, exist_ok=True)
IMAGE_STORAGE.mkdir(parents=True, exist_ok=True)
PAGE_STORAGE.mkdir(parents=True, exist_ok=True)
CHROMA_STORAGE.mkdir(parents=True, exist_ok=True)
IMAGE_EXTENSIONS = {".bmp", ".gif", ".jpeg", ".jpg", ".jp2", ".png", ".tif", ".tiff"}

app = FastAPI(title="PDF Manager - Knowledge Base Tanaman Obat (RAG)")
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=False,
	allow_methods=["*"],
	allow_headers=["*"],
)
collection = get_collection(str(CHROMA_STORAGE))


@app.get("/api/status")
def status():
	return {"stored_pages": count_text_pages(collection)}


@app.get("/api/documents")
def documents():
	return {"documents": list_documents(collection)}


@app.delete("/api/documents/{document_id}")
def delete_document(document_id: str):
	if not re.fullmatch(r"[a-f0-9]{32}", document_id):
		raise HTTPException(status_code=400, detail="ID dokumen tidak valid.")

	deleted_records = delete_document_records(collection, document_id)
	if not deleted_records:
		raise HTTPException(status_code=404, detail="Dokumen tidak ditemukan.")

	deleted_files = list(PDF_STORAGE.glob(f"{document_id}_*"))
	for path in deleted_files:
		path.unlink(missing_ok=True)
	deleted_images = list(IMAGE_STORAGE.glob(f"{document_id}_*"))
	for path in deleted_images:
		path.unlink(missing_ok=True)
	deleted_snapshots = list(PAGE_STORAGE.glob(f"{document_id}_*"))
	for path in deleted_snapshots:
		path.unlink(missing_ok=True)

	return {
		"deleted_records": deleted_records,
		"deleted_images": len(deleted_images),
		"deleted_snapshots": len(deleted_snapshots),
		"stored_pages": count_text_pages(collection),
	}


@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
	filename = Path(file.filename or "").name
	if not filename.lower().endswith(".pdf"):
		raise HTTPException(status_code=400, detail="Silakan pilih file PDF.")

	content = await file.read(MAX_PDF_SIZE + 1)
	if len(content) > MAX_PDF_SIZE:
		raise HTTPException(status_code=413, detail="Ukuran PDF maksimal 50 MB.")
	if not content.startswith(b"%PDF-"):
		raise HTTPException(status_code=400, detail="File yang diunggah bukan PDF valid.")

	try:
		pages, extracted_images, page_snapshots, table_count = extract_pdf_content(content)
		document_id = uuid4().hex
		stored_filename = f"{document_id}_{filename}"
		(PDF_STORAGE / stored_filename).write_bytes(content)
		page_context = {int(page["page"]): str(page["text"]) for page in pages}
		image_records = []
		for image in extracted_images:
			extension = Path(str(image["name"])).suffix.lower()
			if extension not in IMAGE_EXTENSIONS:
				extension = ".bin"
			image_filename = f"{document_id}_p{image['page']}_i{image['index']}{extension}"
			(IMAGE_STORAGE / image_filename).write_bytes(bytes(image["data"]))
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
			(PAGE_STORAGE / snapshot_filename).write_bytes(bytes(snapshot["data"]))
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

		page_count = save_pages(collection, filename, document_id, pages)
		image_count = save_images(collection, filename, document_id, image_records)
		snapshot_count = save_page_snapshots(
			collection,
			filename,
			document_id,
			snapshot_records,
		)
	except ValueError as error:
		raise HTTPException(status_code=422, detail=str(error)) from error
	except Exception as error:
		raise HTTPException(status_code=500, detail=f"Gagal memproses PDF: {error}") from error

	return {
		"filename": filename,
		"document_id": document_id,
		"pages_saved": page_count,
		"images_saved": image_count,
		"tables_found": table_count,
		"ocr_pages": sum(bool(page["ocr_used"]) for page in pages),
		"page_snapshots_saved": snapshot_count,
		"stored_pages": count_text_pages(collection),
		"images": [
			{"page": image["page"], "url": f"/images/{image['path']}"}
			for image in image_records
		],
		"page_previews": [
			{"page": snapshot["page"], "url": f"/pages/{snapshot['path']}"}
			for snapshot in snapshot_records[:3]
		],
		"preview": [
			{"page": page["page"], "text": str(page["text"])[:500]}
			for page in pages[:3]
		],
	}


app.mount("/images", StaticFiles(directory=IMAGE_STORAGE), name="images")
app.mount("/pages", StaticFiles(directory=PAGE_STORAGE), name="pages")
app.mount("/", StaticFiles(directory=FRONTEND, html=True), name="frontend")
