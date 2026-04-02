from pydantic_settings import BaseSettings, SettingsConfigDict
 
 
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
 
    # Web
    cors_origins: str = "http://localhost:8000,http://127.0.0.1:8000"
    seed_demo_users: bool = True
    bootstrap_admin_username: str | None = None
    bootstrap_admin_password: str | None = None
    bootstrap_admin_full_name: str = "Administrator"
    bootstrap_admin_department: str = "it"
 
    model_config = SettingsConfigDict(
        env_file=".env",
        extra="ignore",
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


settings = Settings()
