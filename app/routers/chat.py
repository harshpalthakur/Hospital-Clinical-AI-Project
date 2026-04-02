from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse

from app.auth.security import get_current_user
from app.db.database import log_action
from ..llm_client import generate, generate_stream, list_models
from ..config import settings
from ..models import ChatRequest, ChatResponse, ModelsResponse, ModelInfo

router = APIRouter(tags=["Chat"])


# --------------------------------------------------------------------------- #
#  POST /api/chat  â standard (non-streaming)                                  #
# --------------------------------------------------------------------------- #

@router.post("/chat", response_model=ChatResponse)
async def chat(
    req: ChatRequest,
    user: dict = Depends(get_current_user),
):
    """
    Send a message and get a complete response.
    No streaming â waits for the full reply.
    Good for batch jobs, document processing, classification.
    """
    try:
        result = await generate(
            prompt=req.message,
            system=req.system,
            temperature=req.temperature,
            max_tokens=req.max_tokens,
        )
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"LLM error: {exc}")

    log_action(user["username"], "CHAT", req.message[:120])

    return ChatResponse(
        response=result.get("response", ""),
        model=settings.model_name,
        prompt_tokens=result.get("prompt_eval_count", 0),
        response_tokens=result.get("eval_count", 0),
    )


# --------------------------------------------------------------------------- #
#  POST /api/chat/stream  â streaming (SSE)                                    #
# --------------------------------------------------------------------------- #

@router.post("/chat/stream")
async def chat_stream(
    req: ChatRequest,
    user: dict = Depends(get_current_user),
):
    """
    Stream tokens back as Server-Sent Events.
    Frontend reads them with EventSource or fetch + ReadableStream.
    Good for real-time chat UI.
    """

    log_action(user["username"], "CHAT_STREAM", req.message[:120])

    async def token_generator():
        try:
            async for token in generate_stream(
                prompt=req.message,
                system=req.system,
                temperature=req.temperature,
                max_tokens=req.max_tokens,
            ):
                # SSE format: "data: <token>\n\n"
                yield f"data: {token}\n\n"
        except Exception as exc:
            yield f"data: [ERROR] {exc}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        token_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",   # Disable Nginx buffering on edge
        },
    )


# --------------------------------------------------------------------------- #
#  GET /api/models                                                             #
# --------------------------------------------------------------------------- #

@router.get("/models", response_model=ModelsResponse)
async def get_models(user: dict = Depends(get_current_user)):
    """List all models pulled into this Ollama instance."""
    try:
        raw = await list_models()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Cannot reach Ollama: {exc}")

    models = [
        ModelInfo(
            name=m.get("name", ""),
            size=str(round(m.get("size", 0) / 1e9, 2)) + " GB" if m.get("size") else None,
            modified_at=m.get("modified_at"),
        )
        for m in raw
    ]

    log_action(user["username"], "LIST_MODELS")
    return ModelsResponse(models=models, active_model=settings.model_name)
