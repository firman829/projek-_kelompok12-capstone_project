from dataclasses import dataclass
from typing import Any

import httpx


class OllamaError(RuntimeError):
    """Base error for local Ollama communication."""


class OllamaUnavailableError(OllamaError):
    """Raised when Ollama daemon cannot be reached."""


class OllamaModelMissingError(OllamaError):
    """Raised when the configured model is not pulled in Ollama."""


class OllamaTimeoutError(OllamaError):
    """Raised when Ollama inference exceeds the configured timeout."""


@dataclass
class OllamaStatus:
    connected: bool
    configured_model: str
    resolved_model: str | None
    model_available: bool
    available_models: list[str]
    error: str | None = None


def match_model_name(configured_model: str, available_models: list[str]) -> str | None:
    """Resolve an installed Ollama model matching the configured name or base tag."""
    if not available_models:
        return None

    target = configured_model.strip()
    target_lower = target.casefold()
    for name in available_models:
        if name.casefold() == target_lower:
            return name

    if ":" not in target_lower:
        latest_candidate = f"{target_lower}:latest"
        for name in available_models:
            if name.casefold() == latest_candidate:
                return name
        for name in available_models:
            if name.casefold().startswith(f"{target_lower}:"):
                return name
    else:
        base = target_lower.split(":", 1)[0]
        for name in available_models:
            if name.casefold() == base or name.casefold().startswith(f"{base}:"):
                return name

    return None


class OllamaClient:
    def __init__(self, base_url: str, default_model: str, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model
        self.timeout = timeout

    async def list_models(self) -> list[str]:
        try:
            async with httpx.AsyncClient(timeout=httpx.Timeout(10.0)) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                response.raise_for_status()
                payload = response.json()
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                f"Tidak dapat terhubung ke Ollama lokal di {self.base_url}. Pastikan aplikasi Ollama sedang berjalan."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError("Pemeriksaan model Ollama timeout.") from exc
        except httpx.HTTPError as exc:
            raise OllamaUnavailableError(f"Gagal memeriksa Ollama: {exc}") from exc

        models = payload.get("models") or []
        return [str(item.get("name", "")).strip() for item in models if item.get("name")]

    async def check_status(self, model_name: str | None = None) -> OllamaStatus:
        target = model_name or self.default_model
        try:
            available = await self.list_models()
        except OllamaError as exc:
            return OllamaStatus(
                connected=False,
                configured_model=target,
                resolved_model=None,
                model_available=False,
                available_models=[],
                error=str(exc),
            )

        resolved = match_model_name(target, available)
        return OllamaStatus(
            connected=True,
            configured_model=target,
            resolved_model=resolved,
            model_available=resolved is not None,
            available_models=available,
            error=None
            if resolved
            else (
                f"Model '{target}' belum ditemukan di Ollama lokal. "
                f"Jalankan 'ollama pull {target}' terlebih dahulu."
            ),
        )

    async def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str | None = None,
        temperature: float = 0.2,
        json_format: bool = False,
        num_ctx: int = 8192,
        num_predict: int = 512,
    ) -> tuple[str, str]:
        status = await self.check_status(model)
        if not status.connected:
            raise OllamaUnavailableError(status.error or "Ollama lokal tidak tersedia.")
        if not status.model_available or not status.resolved_model:
            raise OllamaModelMissingError(
                status.error
                or f"Model '{status.configured_model}' belum diunduh. Jalankan: ollama pull {status.configured_model}"
            )

        active_model = status.resolved_model
        body: dict[str, Any] = {
            "model": active_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": num_ctx,
                "num_predict": num_predict,
            },
        }
        if json_format:
            body["format"] = "json"

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=10.0)
            ) as client:
                response = await client.post(f"{self.base_url}/api/chat", json=body)
                if response.status_code == 404:
                    raise OllamaModelMissingError(
                        f"Model '{active_model}' tidak ditemukan di Ollama lokal."
                    )
                response.raise_for_status()
                payload = response.json()
        except OllamaError:
            raise
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                f"Koneksi ke Ollama di {self.base_url} terputus."
            ) from exc
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Model '{active_model}' melebihi batas waktu respons ({int(self.timeout)} detik)."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaError(f"Kesalahan saat memanggil Ollama: {exc}") from exc

        message = payload.get("message") or {}
        content = str(message.get("content") or payload.get("response") or "").strip()
        if not content:
            raise OllamaError(f"Model '{active_model}' mengembalikan respons kosong.")
        return content, active_model
