from pydantic import BaseModel, Field
from typing import Optional


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4096, description="User message")
    system: str = Field(
        default="You are a helpful assistant running locally on edge hardware.",
        description="System prompt that sets the assistant's behaviour",
    )
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_tokens: Optional[int] = Field(default=None, ge=1, le=2048)

    model_config = {
        "json_schema_extra": {
            "example": {
                "message": "Explain what GGUF quantization is in simple terms.",
                "system": "You are a helpful AI assistant.",
            }
        }
    }


class ChatResponse(BaseModel):
    response: str
    model: str
    prompt_tokens: int = 0
    response_tokens: int = 0


class ModelInfo(BaseModel):
    name: str
    size: Optional[str] = None
    modified_at: Optional[str] = None


class ModelsResponse(BaseModel):
    models: list[ModelInfo]
    active_model: str


class HealthResponse(BaseModel):
    status: str          # "ok" | "degraded" | "error"
    ollama_reachable: bool
    active_model: str
    message: str
    hospital_name: str
