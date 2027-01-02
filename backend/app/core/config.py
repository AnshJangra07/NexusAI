from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=Path(__file__).resolve().parents[3] / ".env",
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
    openai_embedding_dimensions: int | None = Field(
        default=None,
        ge=1,
    )
    # Maximum number of texts sent in one request.
    openai_embedding_batch_size: int = Field(
        default=64,
        ge=1,
        le=2048,
    )
    # Safety limits below OpenAI's official maximums.
    openai_embedding_max_input_tokens: int = Field(
        default=8000,
        ge=1,
        le=8192,
    )
    openai_embedding_max_batch_tokens: int = Field(
        default=250_000,
        ge=1,
        le=300_000,
    )
    # Retry configuration.
    openai_embedding_max_retries: int = Field(
        default=6,
        ge=0,
        le=10,
    )
    openai_embedding_initial_retry_delay: float = Field(
        default=1.0,
        ge=0.1,
        le=60,
    )
    openai_embedding_max_retry_delay: float = Field(
        default=60.0,
        ge=1,
        le=300,
    )
    # Small delay between successful batches.
    openai_embedding_batch_delay: float = Field(
        default=0.25,
        ge=0,
        le=60,
    )
    openai_timeout_seconds: float = Field(
        default=60.0,
        ge=1,
        le=600,
    )

    # ========================================================

    # Select which vector database provider the application uses.

    vector_store_provider: Literal["chroma", "qdrant"] = "chroma"

    # Local directory where persistent Chroma data is stored.
    chroma_persist_directory: str = "./data/chroma"

    # Database created inside every organization-specific Chroma tenant.
    chroma_database_name: str = "rag_app"

    # Optional second-stage retrieval. Candidate depth is separate from API top-k.
    retrieval_reranking_enabled: bool = False
    reranker_model_name: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: Literal["cpu", "cuda"] = "cpu"
    reranker_fp16: bool = False
    reranker_candidate_k: int = Field(default=50, ge=1, le=50)
    reranker_batch_size: int = Field(default=4, ge=1, le=64)
    reranker_max_length: int = Field(default=1024, ge=1, le=8192)

    # Qdrant configuration

    # Local persistent storage (used when qdrant_url is not configured).
    qdrant_path: str = "./data/qdrant"

    # Remote Qdrant server. Leave None for local mode.
    qdrant_url: str | None = None

    # Optional API key for a remote Qdrant server.
    qdrant_api_key: str | None = None

    # legacy_dense: original index. hybrid_dense: dense on the new index.
    # hybrid: native Qdrant dense + BM25 fusion on the new index.
    qdrant_retrieval_mode: Literal["legacy_dense", "hybrid_dense", "hybrid"] = "legacy_dense"
    qdrant_hybrid_prefetch_k: int = Field(default=50, ge=1, le=200)
    # Server-only dense search controls. Local mode always scans exactly.
    qdrant_hnsw_ef: int = Field(default=128, ge=1, le=4096)
    qdrant_exact_search: bool = False

    # ========================================================
    # MySQL connection configuration.
    database_url: SecretStr | None = None
    database_echo: bool = False
    database_pool_size: int = Field(
        default=10,
        ge=1,
        le=100,
    )
    database_max_overflow: int = Field(
        default=20,
        ge=0,
        le=200,
    )
    database_pool_recycle_seconds: int = Field(
        default=1800,
        ge=60,
    )

    # ========================================================
    # LLM provider configuration
    llm_provider: Literal[
        "openai",
        "gemini",
        "huggingface",
        "groq",
    ] = "groq"

    # OpenAI LLM configuration
    openai_llm_model: str = "gpt-5.4-mini"
    openai_llm_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=300.0,
    )
    openai_llm_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
    )
    openai_llm_max_output_tokens: int = Field(
        default=1200,
        ge=64,
        le=20_000,
    )
    openai_llm_reasoning_effort: Literal["none", "low", "medium", "high"] = "low"

    # Google Gemini LLM configuration
    gemini_api_key: SecretStr | None = None
    gemini_llm_model: str = "gemini-2.5-flash"
    gemini_llm_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=600.0,
    )
    gemini_llm_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
    )
    gemini_llm_initial_retry_delay_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
    )
    gemini_llm_max_retry_delay_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
    )
    gemini_llm_max_output_tokens: int = Field(
        default=1200,
        ge=64,
        le=65_536,
    )
    gemini_llm_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )
    gemini_llm_thinking_budget: int = Field(
        default=0,
        ge=-1,
    )

    # Hugging Face LLM configuration
    hf_api_key: SecretStr | None = None
    hf_llm_model: str = "Qwen/Qwen3.5-9B"
    hf_llm_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=600.0,
    )
    hf_llm_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
    )
    hf_llm_initial_retry_delay_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
    )
    hf_llm_max_retry_delay_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
    )
    hf_llm_max_output_tokens: int = Field(
        default=1200,
        ge=64,
        le=65_536,
    )
    hf_llm_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )

    # Groq LLM configuration
    groq_api_key: SecretStr | None = None
    groq_llm_model: str = "llama-3.3-70b-versatile"
    groq_llm_timeout_seconds: float = Field(
        default=60.0,
        ge=1.0,
        le=600.0,
    )
    groq_llm_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
    )
    groq_llm_initial_retry_delay_seconds: float = Field(
        default=1.0,
        ge=0.1,
        le=60.0,
    )
    groq_llm_max_retry_delay_seconds: float = Field(
        default=30.0,
        ge=1.0,
        le=300.0,
    )
    groq_llm_max_output_tokens: int = Field(
        default=1200,
        ge=64,
        le=65_536,
    )
    groq_llm_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
    )
    groq_llm_reasoning_effort: Literal[
        "low", "medium", "high"
    ] = "low"

    # ===========================================================
    # API configuration
    api_prefix: str = "/api/v1"
    upload_max_bytes: int = Field(
        default=20_000_000,
        ge=1_000,
        le=500_000_000,
    )
    retrieval_top_k: int = Field(
        default=5,
        ge=1,
        le=20,
    )

    # ===========================================================
    # RAG orchestration. Classic remains the production default.
    rag_workflow: Literal["classic", "agentic", "adaptive"] = "classic"
    rag_langsmith_enabled: bool = False
    rag_langsmith_project: str = "nexusai"
    langsmith_api_key: SecretStr | None = None
    # Langfuse is optional and exports operational metadata only.
    rag_langfuse_enabled: bool = False
    langfuse_public_key: SecretStr | None = None
    langfuse_secret_key: SecretStr | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"
    rag_generation_max_context_characters: int = Field(default=24_000, ge=1, le=200_000)
    rag_agentic_query_routing_enabled: bool = True
    rag_agentic_context_optimizer_enabled: bool = True
    rag_agentic_context_max_characters: int = Field(default=16_000, ge=1, le=200_000)
    # Experimental nodes are independently opt-in. Retry is empty-context only.
    rag_agentic_empty_retry_enabled: bool = False
    rag_agentic_evidence_checker_enabled: bool = False
    rag_agentic_answer_verifier_enabled: bool = False

    # ===========================================================
    # Authentication / JWT configuration
    auth_jwt_secret_key: SecretStr
    auth_jwt_algorithm: str = "HS256"
    auth_jwt_issuer: str = "rag-app"
    auth_jwt_audience: str = "rag-app-api"
    auth_access_token_expire_minutes: int = Field(
        default=15,
        ge=1,
        le=1440,
    )
    auth_jwt_leeway_seconds: int = Field(
        default=10,
        ge=0,
        le=300,
    )
    auth_refresh_token_expire_days: int = Field(
        default=30,
        ge=1,
        le=365,
    )

    # ===========================================================
    #  — CORS
    cors_allowed_origins: list[str] = Field(
        default_factory=lambda: [
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )
    cors_allow_credentials: bool = False

    # ===========================================================
    #  — Trusted hosts
    trusted_hosts: list[str] = Field(
        default_factory=lambda: [
            "localhost",
            "127.0.0.1",
            "testserver",
        ]
    )

    # ===========================================================
    #  — HTTPS / HSTS
    security_force_https: bool = False
    security_enable_hsts: bool = False
    security_hsts_max_age_seconds: int = Field(
        default=31_536_000,
        ge=0,
        le=63_072_000,
    )

    # ===========================================================
    # Step  — Redis
    redis_url: str = "redis://127.0.0.1:6379/0"
    redis_socket_connect_timeout_seconds: float = Field(
        default=2.0,
        ge=0.1,
        le=60.0,
    )
    redis_socket_timeout_seconds: float = Field(
        default=2.0,
        ge=0.1,
        le=60.0,
    )

    # ===========================================================
    # Step  — Rate-limit general settings
    rate_limit_enabled: bool = True
    rate_limit_fail_open: bool = False
    rate_limit_key_prefix: str = Field(
        default="rag-api",
        min_length=1,
        max_length=128,
    )

    # ===========================================================
    # General per-IP API limit
    rate_limit_general_requests: int = Field(
        default=300,
        ge=1,
    )
    rate_limit_general_window_seconds: int = Field(
        default=60,
        ge=1,
    )

    # ===========================================================
    # Registration
    rate_limit_register_requests: int = Field(
        default=5,
        ge=1,
    )
    rate_limit_register_window_seconds: int = Field(
        default=3600,
        ge=1,
    )

    # ===========================================================
    # Login
    rate_limit_login_requests: int = Field(
        default=10,
        ge=1,
    )
    rate_limit_login_window_seconds: int = Field(
        default=900,
        ge=1,
    )

    # ===========================================================
    # Refresh
    rate_limit_refresh_requests: int = Field(
        default=30,
        ge=1,
    )
    rate_limit_refresh_window_seconds: int = Field(
        default=600,
        ge=1,
    )

    # ===========================================================
    # Upload
    rate_limit_upload_requests: int = Field(
        default=20,
        ge=1,
    )
    rate_limit_upload_window_seconds: int = Field(
        default=3600,
        ge=1,
    )

    # ===========================================================
    # RAG query
    rate_limit_rag_requests: int = Field(default=60, ge=1)
    rate_limit_rag_window_seconds: int = Field(
        default=60,
        ge=1,
    )

    # ===========================================================
    # Settings loading
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()


settings = get_settings()
