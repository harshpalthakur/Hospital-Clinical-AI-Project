from pydantic_settings import BaseSettings
 
 
class Settings(BaseSettings):
    # Ollama
    ollama_url:   str   = "http://localhost:11434"
    model_name:   str   = "phi3:latest"
    max_tokens:   int   = 512
    temperature:  float = 0.7
 
    # Auth
    secret_key:                    str = "hospital-llm-secret-change-this-in-production"
    access_token_expire_minutes:   int = 480
 
    # Branding
    hospital_name: str = "My Hospital Clinical AI"
 
    class Config:
        env_file = ".env"
        extra    = "ignore"   # ← this is the fix — ignore HF_HUB_OFFLINE etc.
 
 
settings = Settings()