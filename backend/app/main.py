import json
from pathlib import Path
import re

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from app.config import settings
from app.schemas import (
    AskResponse,
    ChatHistoryItem,
    ChatRequest,
    DocumentsListResponse,
    HealthResponse,
)
from app.services.image_utils import decode_base64_image, prepare_image_base64
from app.services.ollama_client import (
    OllamaClient,
    OllamaError,
    OllamaModelMissingError,
    OllamaTimeoutError,
    OllamaUnavailableError,
)
from app.services.pdf_bridge import MAX_PDF_SIZE, PdfManagerBridge
from app.services.plant_rag_service import PlantRagService
from app.services.rag_store import RagStore


def create_app() -> FastAPI:
    app = FastAPI(
        title="Ramu - Sistem Identifikasi Tanaman Obat Nusantara & Tanya Jawab Khasiat (RAG)",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    rag_store = RagStore(
        chroma_db_path=settings.resolved_chroma_db_path,
        collection_name=settings.chroma_collection_name,
    )
    ollama_client = OllamaClient(
        base_url=settings.ollama_base_url,
        default_model=settings.ollama_model,
        timeout=settings.ollama_timeout,
    )
    plant_service = PlantRagService(
        rag_store=rag_store,
        ollama_client=ollama_client,
        default_top_k=settings.rag_top_k,
        max_distance=settings.rag_max_distance,
    )
    pdf_bridge = PdfManagerBridge(
        pdf_manager_dir=settings.resolved_pdf_manager_dir,
        rag_store=rag_store,
    )

    app.state.rag_store = rag_store
    app.state.ollama_client = ollama_client
    app.state.plant_service = plant_service
    app.state.pdf_bridge = pdf_bridge

    @app.get("/")
    def root():
        return {
            "service": "Ramu RAG & Leaf Identification API",
            "model": settings.ollama_model,
            "docs": "/docs",
            "health": "/api/health",
        }

    @app.get("/api/health", response_model=HealthResponse)
    async def health():
        ollama_status = await app.state.ollama_client.check_status()
        chroma_connected = True
        stored_pages = 0
        stored_documents = 0
        try:
            stored_pages = app.state.rag_store.count_text_pages()
            stored_documents = len(app.state.rag_store.list_documents())
        except Exception:
            chroma_connected = False

        is_ok = ollama_status.connected and ollama_status.model_available and chroma_connected
        if not chroma_connected:
            msg = "ChromaDB pada pdf_manager gagal diakses."
        elif not ollama_status.connected:
            msg = ollama_status.error or "Ollama lokal belum berjalan."
        elif not ollama_status.model_available:
            msg = ollama_status.error or f"Model {settings.ollama_model} belum tersedia."
        else:
            msg = (
                f"Sistem siap. Model {ollama_status.resolved_model} aktif dan "
                f"{stored_pages} halaman dari {stored_documents} PDF terindeks."
            )

        return HealthResponse(
            status="ok" if is_ok else "degraded",
            service="ramu-rag-backend",
            ollama_connected=ollama_status.connected,
            ollama_url=settings.ollama_base_url,
            ollama_model=settings.ollama_model,
            resolved_model=ollama_status.resolved_model,
            model_available=ollama_status.model_available,
            available_models=ollama_status.available_models,
            chroma_connected=chroma_connected,
            chroma_path=str(settings.resolved_chroma_db_path),
            stored_pages=stored_pages,
            stored_documents=stored_documents,
            message=msg,
        )

    @app.get("/api/documents", response_model=DocumentsListResponse)
    def list_documents():
        documents = app.state.rag_store.list_documents()
        stored_pages = app.state.rag_store.count_text_pages()
        return DocumentsListResponse(documents=documents, stored_pages=stored_pages)

    @app.post("/api/documents/upload")
    async def upload_document(file: UploadFile = File(...)):
        filename = Path(file.filename or "").name
        if not filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Silakan pilih file PDF.")
        content = await file.read(MAX_PDF_SIZE + 1)
        if len(content) > MAX_PDF_SIZE:
            raise HTTPException(status_code=413, detail="Ukuran PDF maksimal 50 MB.")
        if not content.startswith(b"%PDF-"):
            raise HTTPException(status_code=400, detail="File yang diunggah bukan PDF valid.")
        try:
            return app.state.pdf_bridge.ingest_pdf(filename, content)
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Gagal memproses PDF: {exc}") from exc

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str):
        if not re.fullmatch(r"[a-f0-9]{32}", document_id):
            raise HTTPException(status_code=400, detail="ID dokumen tidak valid.")
        result = app.state.pdf_bridge.delete_document(document_id)
        if not result["deleted_records"]:
            raise HTTPException(status_code=404, detail="Dokumen tidak ditemukan.")
        return result

    @app.get("/api/search")
    def search_knowledge(
        q: str = Query(..., min_length=1, max_length=500),
        top_k: int = Query(default=5, ge=1, le=15),
    ):
        results = app.state.rag_store.search(
            q,
            top_k=top_k,
            max_distance=settings.rag_max_distance,
        )
        return {"query": q, "count": len(results), "results": results}

    @app.post("/api/chat", response_model=AskResponse)
    async def chat_json(payload: ChatRequest):
        normalized_image = None
        if payload.image_base64:
            try:
                normalized_image = decode_base64_image(
                    payload.image_base64,
                    max_bytes=settings.max_image_size_bytes,
                    max_dimension=settings.max_image_dimension,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await _run_rag_pipeline(
            app.state.plant_service,
            question=payload.question.strip(),
            image_base64=normalized_image,
            history=payload.history,
            top_k=payload.top_k,
        )

    @app.post("/api/ask", response_model=AskResponse)
    async def ask_multipart(
        question: str = Form(default="Identifikasi daun tanaman obat ini dan jelaskan khasiat serta cara pengolahannya."),
        image: UploadFile | None = File(default=None),
        history: str | None = Form(default=None),
        top_k: int | None = Form(default=None),
    ):
        clean_question = question.strip()
        if not clean_question and image is None:
            raise HTTPException(status_code=400, detail="Pertanyaan atau gambar daun harus diisi.")
        if not clean_question:
            clean_question = "Identifikasi daun tanaman obat ini dan jelaskan khasiat serta cara pengolahannya."

        parsed_history = _parse_history_json(history)
        normalized_image = None
        if image is not None:
            raw_bytes = await image.read(settings.max_image_size_bytes + 1)
            try:
                normalized_image = prepare_image_base64(
                    raw_bytes,
                    max_bytes=settings.max_image_size_bytes,
                    max_dimension=settings.max_image_dimension,
                )
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

        return await _run_rag_pipeline(
            app.state.plant_service,
            question=clean_question,
            image_base64=normalized_image,
            history=parsed_history,
            top_k=top_k,
        )

    @app.post("/api/identify", response_model=AskResponse)
    async def identify_leaf(
        image: UploadFile = File(...),
        question: str = Form(default="Identifikasi daun tanaman obat ini dan jelaskan khasiatnya."),
        history: str | None = Form(default=None),
        top_k: int | None = Form(default=None),
    ):
        raw_bytes = await image.read(settings.max_image_size_bytes + 1)
        try:
            normalized_image = prepare_image_base64(
                raw_bytes,
                max_bytes=settings.max_image_size_bytes,
                max_dimension=settings.max_image_dimension,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        parsed_history = _parse_history_json(history)
        return await _run_rag_pipeline(
            app.state.plant_service,
            question=question.strip() or "Identifikasi daun tanaman obat ini dan jelaskan khasiatnya.",
            image_base64=normalized_image,
            history=parsed_history,
            top_k=top_k,
        )

    page_dir = settings.resolved_page_storage_dir
    image_dir = settings.resolved_image_storage_dir
    page_dir.mkdir(parents=True, exist_ok=True)
    image_dir.mkdir(parents=True, exist_ok=True)
    app.mount("/pdf-assets/pages", StaticFiles(directory=page_dir), name="pdf-pages")
    app.mount("/pdf-assets/images", StaticFiles(directory=image_dir), name="pdf-images")

    return app


def _parse_history_json(raw_history: str | None) -> list[ChatHistoryItem]:
    if not raw_history or not raw_history.strip():
        return []
    try:
        loaded = json.loads(raw_history)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Format JSON riwayat percakapan tidak valid.") from exc
    if not isinstance(loaded, list):
        raise HTTPException(status_code=400, detail="Riwayat percakapan harus berupa array.")
    try:
        return [ChatHistoryItem.model_validate(item) for item in loaded]
    except ValidationError as exc:
        raise HTTPException(
            status_code=400,
            detail="Format item riwayat percakapan tidak valid.",
        ) from exc


async def _run_rag_pipeline(
    plant_service: PlantRagService,
    *,
    question: str,
    image_base64: str | None,
    history: list[ChatHistoryItem],
    top_k: int | None,
) -> AskResponse:
    try:
        return await plant_service.answer_question(
            question=question,
            image_base64=image_base64,
            history=history,
            top_k=top_k,
        )
    except OllamaModelMissingError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OllamaTimeoutError as exc:
        raise HTTPException(status_code=504, detail=str(exc)) from exc
    except OllamaError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


app = create_app()
