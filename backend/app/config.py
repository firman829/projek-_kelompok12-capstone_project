from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


BACKEND_ROOT = Path(__file__).resolve().parent.parent


def _resolve_backend_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return (BACKEND_ROOT / path).resolve()


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ollama_base_url: str = Field(default="http://127.0.0.1:11434")
    ollama_model: str = Field(default="lfm3-omni")
    ollama_timeout: float = Field(default=180.0, gt=0)

    pdf_manager_dir: str = Field(default="../pdf_manager")
    chroma_db_path: str = Field(default="../pdf_manager/chroma_db")
    chroma_collection_name: str = Field(default="pdf_pages")

    backend_host: str = Field(default="0.0.0.0")
    backend_port: int = Field(default=8001)

    rag_top_k: int = Field(default=3, ge=1, le=20)
    rag_max_distance: float = Field(default=1.85, gt=0)
    cors_origins: str = Field(default="*")

    max_image_size_bytes: int = Field(default=15 * 1024 * 1024)
    max_image_dimension: int = Field(default=640)

    @property
    def resolved_pdf_manager_dir(self) -> Path:
        return _resolve_backend_path(self.pdf_manager_dir)

    @property
    def resolved_chroma_db_path(self) -> Path:
        return _resolve_backend_path(self.chroma_db_path)

    @property
    def resolved_pdf_storage_dir(self) -> Path:
        return self.resolved_pdf_manager_dir / "storage" / "pdf"

    @property
    def resolved_image_storage_dir(self) -> Path:
        return self.resolved_pdf_manager_dir / "storage" / "images"

    @property
    def resolved_page_storage_dir(self) -> Path:
        return self.resolved_pdf_manager_dir / "storage" / "pages"

    @property
    def cors_origin_list(self) -> list[str]:
        origins = [item.strip() for item in self.cors_origins.split(",") if item.strip()]
        return origins or ["*"]


settings = Settings()
