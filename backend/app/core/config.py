from functools import lru_cache
from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Literal


class Settings(BaseSettings):
   model_config = SettingsConfigDict(
      env_file=Path(__file__).resolve().parents[2] / ".env",
      env_file_encoding="utf-8",
      case_sensitive=False,
      extra="ignore",
   )
   
   app_name: str = "Nexus-AI"
   app_environment: str = "development"
   debug: bool = False
   log_level: str = "INFO"

   chunk_size: int = Field(default=1000, ge=100, le=5000)
   chunk_overlap: int = Field(default=200, ge=0, le=1000)

   # ========================================================
   embedding_model_name: str = "BAAI/bge-m3"
   embedding_device: str = "cpu"
   embedding_batch_size: int = Field(default=32, ge=1, le=512)
   embedding_normalize: bool = True

   hf_token: SecretStr | None = None
   embedding_provider: str = "huggingface"

   # ========================================================
   ocr_language: str = "eng"
   ocr_dpi: int = Field(default=200, ge=100, le=600)
   ocr_timeout_seconds: float = Field(default=60, ge=1, le=600)
   tesseract_cmd: str | None = None

   # ========================================================
   # ---------------Settings for openAI embdeddings generation-------------

   # OpenAI authentication and model.
   openai_api_key: SecretStr | None = None
   openai_embedding_model: str = "text-embedding-3-small"

   # Optional reduced vector dimension.
   # Keep None to use the model's default dimension.
   openai_embedding_dimensions: int | None = Field(default=None,ge=1,)
   # Maximum number of texts sent in one request.
   openai_embedding_batch_size: int = Field(default=64,ge=1,le=2048,)
   # Safety limits below OpenAI's official maximums.
   openai_embedding_max_input_tokens: int = Field(default=8000,ge=1,le=8192,)
   openai_embedding_max_batch_tokens: int = Field(default=250_000,ge=1,le=300_000,)
   # Retry configuration.
   openai_embedding_max_retries: int = Field(default=6,ge=0,le=10,)
   openai_embedding_initial_retry_delay: float = Field(default=1.0,ge=0.1,le=60,)
   openai_embedding_max_retry_delay: float = Field(default=60.0,ge=1,le=300,)
   # Small delay between successful batches.
   openai_embedding_batch_delay: float = Field(default=0.25,ge=0,le=60,)
   openai_timeout_seconds: float = Field(default=60.0,ge=1,le=600,)

   # ========================================================

   # Select which vector database provider the application uses.

   vector_store_provider: Literal["chroma", "qdrant"] = "chroma"

   # Local directory where persistent Chroma data is stored.
   chroma_persist_directory: str = "./data/chroma"

   # Database created inside every organization-specific Chroma tenant.
   chroma_database_name: str = "rag_app"

   # Default number of relevant chunks returned during retrieval.
   retrieval_top_k: int = Field(
      default=5,
      ge=1,
      le=50,
   )

   # Qdrant configuration

   # Local persistent storage (used when qdrant_url is not configured).
   qdrant_path: str = "./data/qdrant"

   # Remote Qdrant server. Leave None for local mode.
   qdrant_url: str | None = None

   # Optional API key for a remote Qdrant server.
   qdrant_api_key: str | None = None




@lru_cache
def get_settings() -> Settings:
   return Settings()


settings = get_settings()
