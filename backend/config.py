# backend/config.py

from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    OPENAI_API_KEY: str = ""
    LLM_MODEL: str = "gpt-4o-mini"
    LLM_TEMPERATURE: float = 0.0
    VECTOR_DB_DIR: str = "./chroma_db"
    ALLOWED_ORIGINS: list[str] = ["http://localhost:8501"]
    TIMEOUT_SECONDS: int = 20
    MAX_INPUT_LENGTH: int = 2000

    class Config:
        env_file = ".env"


settings = Settings()
