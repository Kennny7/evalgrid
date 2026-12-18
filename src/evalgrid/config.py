"""Centralized Pydantic Settings configuration for EvalGrid (v0.1.0)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Core Runtime ---
    evalgrid_env: str = "development"
    evalgrid_backend_mode: str = "local"  # "local" | "production"
    evalgrid_host: str = "0.0.0.0"
    evalgrid_port: int = 38000
    evalgrid_cors_origins: str = "http://localhost:34200,http://127.0.0.1:34200,http://localhost:4200"
    evalgrid_enable_in_process_worker: bool = True

    # --- Dynamic LLM Gateway ---
    llm_provider: str = "openai"
    llm_base_url: str = "http://10.210.8.154:8080/v1"
    llm_model: str = "Gemma-4-26B-A4B"
    llm_api_key: str = ""
    llm_timeout: float = 120.0
    llm_reasoning_effort: str = "none"
    llm_fallback_base_url: str = "http://127.0.0.1:11434/v1"
    llm_fallback_model: str = "qwen2.5:7b"
    # Optional ordered failover chain: comma-separated "base_url|model" entries
    llm_fallback_endpoints: str = ""
    llm_token_mode: str = "unlimited"  # "unlimited" | "auto" | "fixed"
    llm_max_tokens: int = 0
    llm_context_window: int = 0
    llm_temperature: float = 0.1
    chunk_size: int = 0
    chunk_overlap: int = 0

    # --- Embeddings ---
    embedding_provider: str = "ollama"  # "ollama" | "openai" | "hash"
    embedding_base_url: str = "http://127.0.0.1:11434"
    embedding_model: str = "nomic-embed-text:latest"
    embedding_dim: int = 768
    embedding_api_key: str = ""

    # --- Primary Time-Series Store (TimescaleDB / PostgreSQL 16 or SQLite) ---
    database_url: str = "postgresql+psycopg://evalgrid:evalgrid_dev_pw@127.0.0.1:35432/evalgrid"
    sqlite_fallback_path: str = "./data/evalgrid_local.db"

    # --- PgBouncer ---
    pgbouncer_host: str = "127.0.0.1"
    pgbouncer_port: int = 36432
    pgbouncer_database: str = "pgbouncer"
    pgbouncer_admin_user: str = "evalgrid"
    pgbouncer_admin_password: str = "evalgrid_dev_pw"

    # --- YugabyteDB Distributed Archive ---
    yugabyte_database_url: str = "postgresql+psycopg://yugabyte:yugabyte@127.0.0.1:35435/yugabyte"
    yugabyte_mirror_enabled: bool = True

    # --- Redis Streams Queue & Hot Cache ---
    redis_url: str = "redis://127.0.0.1:36379/0"
    redis_stream_key: str = "evalgrid:live_traffic"
    redis_consumer_group: str = "evalgrid-graders"
    redis_consumer_name: str = "worker-local-1"
    cache_ttl_seconds: int = 60

    # --- Milvus Vector Store ---
    milvus_mode: str = "auto_in_prod"  # "off" | "auto" | "auto_in_prod"
    milvus_host: str = "127.0.0.1"
    milvus_port: int = 39530
    milvus_collection: str = "evalgrid_golden_cases"

    # --- MinIO Object Storage ---
    minio_endpoint: str = "127.0.0.1:39000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin123"
    minio_bucket: str = "evalgrid-artifacts"
    minio_secure: bool = False
    local_object_dir: str = "./data/local_objects"

    # --- Companion Microservices ---
    veriloop_base_url: str = "http://127.0.0.1:18000"
    schemapulse_base_url: str = "http://127.0.0.1:28000"

    # --- Multi-Dimensional Scoring Weights ---
    weight_deterministic: float = Field(default=0.20, ge=0.0, le=1.0)
    weight_faithfulness: float = Field(default=0.35, ge=0.0, le=1.0)
    weight_answer_relevance: float = Field(default=0.25, ge=0.0, le=1.0)
    weight_context_precision: float = Field(default=0.10, ge=0.0, le=1.0)
    weight_context_recall: float = Field(default=0.10, ge=0.0, le=1.0)
    pass_score_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    enable_llm_judge: bool = True
    default_cost_input_per_1k: float = 0.0005
    default_cost_output_per_1k: float = 0.0015

    # --- Drift Detection & Alerting ---
    drift_baseline_window: int = Field(default=20, ge=5, le=500)
    drift_recent_window: int = Field(default=10, ge=3, le=200)
    drift_accuracy_drop_warn: float = 0.08
    drift_accuracy_drop_crit: float = 0.15
    drift_latency_spike_pct_warn: float = 35.0
    drift_latency_spike_pct_crit: float = 75.0
    drift_cost_spike_pct_warn: float = 40.0
    drift_webhook_url: str = ""

    # --- Auth & RBAC ---
    jwt_secret_key: str = "change-this-secret-key-before-production-deployment-32chars"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 480
    admin_email: str = "admin@evalgrid.local"
    admin_password: str = "EvalGridAdmin!2026"
    viewer_email: str = "demo@evalgrid.local"
    viewer_password: str = "EvalGridDemo!2026"

    # --- Logging & ELK ---
    log_level: str = "INFO"
    log_format: str = "json"
    log_file_path: str = "./logs/evalgrid.jsonl"
    logstash_http_url: str = ""

    # --- Langfuse ---
    langfuse_enabled: bool = False
    langfuse_host: str = "http://127.0.0.1:33000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # --- Seed Data ---
    seed_data_dir: str = "./data/seed"

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.evalgrid_cors_origins.split(",") if o.strip()]

    @property
    def is_production(self) -> bool:
        return self.evalgrid_backend_mode.strip().lower() == "production"

    @property
    def llm_fallback_chain(self) -> list[tuple[str, str]]:
        """Ordered, deduplicated fallback (base_url, model) pairs after the primary endpoint."""
        seen: set[tuple[str, str]] = {(self.llm_base_url.rstrip("/"), self.llm_model.strip())}
        chain: list[tuple[str, str]] = []
        for raw in self.llm_fallback_endpoints.split(","):
            entry = raw.strip()
            if not entry:
                continue
            if "|" in entry:
                url_part, model_part = entry.split("|", 1)
            else:
                url_part, model_part = entry, ""
            url = url_part.strip().rstrip("/")
            model = model_part.strip()
            if not url or (url, model) in seen:
                continue
            seen.add((url, model))
            chain.append((url, model))
        fb_url = self.llm_fallback_base_url.strip().rstrip("/")
        fb_model = self.llm_fallback_model.strip()
        if fb_url and (fb_url, fb_model) not in seen:
            chain.append((fb_url, fb_model))
        return chain

    @property
    def should_init_milvus(self) -> bool:
        mode = self.milvus_mode.strip().lower()
        if mode == "off":
            return False
        if mode in ("auto", "on", "true", "required"):
            return True
        return self.is_production

    def ensure_dirs(self) -> None:
        Path(self.log_file_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.sqlite_fallback_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.local_object_dir).mkdir(parents=True, exist_ok=True)
        Path(self.seed_data_dir).mkdir(parents=True, exist_ok=True)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached settings instance."""
    settings = Settings()
    settings.ensure_dirs()
    return settings
