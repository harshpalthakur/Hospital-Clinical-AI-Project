from fastapi import APIRouter
from ..llm_client import ping_ollama, list_models
from ..config import settings
from ..models import HealthResponse

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """
    Liveness + readiness probe.
    Returns whether Ollama is reachable and which model is active.
    """
    reachable = await ping_ollama()

    if reachable:
        models = await list_models()
        names = [m.get("name", "") for m in models]
        model_loaded = any(settings.model_name in n for n in names)
        status = "ok" if model_loaded else "degraded"
        message = (
            f"Ollama up. Model '{settings.model_name}' ready."
            if model_loaded
            else f"Ollama up but model '{settings.model_name}' not pulled yet. "
                 f"Run: ollama pull {settings.model_name}"
        )
    else:
        status = "error"
        message = "Ollama is not reachable. Is it running? Run: ollama serve"

    return HealthResponse(
        status=status,
        ollama_reachable=reachable,
        active_model=settings.model_name,
        message=message,
        hospital_name=settings.hospital_name,
    )
