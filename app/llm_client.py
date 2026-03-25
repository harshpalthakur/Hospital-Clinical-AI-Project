"""
llm_client.py
-------------
All communication with the local Ollama daemon lives here.
Keeping it isolated means you can swap Ollama for llama-cpp-python
or any other backend later without touching the routes.
"""

import httpx
from typing import AsyncIterator

from .config import settings


# --------------------------------------------------------------------------- #
#  Core generate (non-streaming)                                               #
# --------------------------------------------------------------------------- #

async def generate(
    prompt: str,
    system: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> dict:
    """
    Send a prompt to Ollama and return the full response dict.
    Returns {"response": str, "prompt_eval_count": int, "eval_count": int}
    """
    payload = {
        "model": settings.model_name,
        "prompt": prompt,
        "system": system,
        "stream": False,
        "options": {
            "num_predict": max_tokens or settings.max_tokens,
            "temperature": temperature if temperature is not None else settings.temperature,
        },
    }

    async with httpx.AsyncClient(timeout=120.0) as client:
        resp = await client.post(
            f"{settings.ollama_url}/api/generate",
            json=payload,
        )
        resp.raise_for_status()
        return resp.json()


# --------------------------------------------------------------------------- #
#  Streaming generate                                                           #
# --------------------------------------------------------------------------- #

async def generate_stream(
    prompt: str,
    system: str = "",
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> AsyncIterator[str]:
    """
    Yield response tokens one by one (Server-Sent Events friendly).
    """
    payload = {
        "model": settings.model_name,
        "prompt": prompt,
        "system": system,
        "stream": True,
        "options": {
            "num_predict": max_tokens or settings.max_tokens,
            "temperature": temperature if temperature is not None else settings.temperature,
        },
    }

    import json

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream(
            "POST",
            f"{settings.ollama_url}/api/generate",
            json=payload,
        ) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if line.strip():
                    chunk = json.loads(line)
                    token = chunk.get("response", "")
                    if token:
                        yield token
                    if chunk.get("done"):
                        break


# --------------------------------------------------------------------------- #
#  Model management                                                            #
# --------------------------------------------------------------------------- #

async def list_models() -> list[dict]:
    """Return all models available in this Ollama instance."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        resp = await client.get(f"{settings.ollama_url}/api/tags")
        resp.raise_for_status()
        return resp.json().get("models", [])


async def ping_ollama() -> bool:
    """Quick reachability check â returns True if Ollama is up."""
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            resp = await client.get(f"{settings.ollama_url}/api/tags")
            return resp.status_code == 200
    except Exception:
        return False
