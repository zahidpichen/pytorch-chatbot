"""Configuration management using Pydantic settings."""

from functools import lru_cache
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    # Redis Configuration
    redis_url: str = "redis://localhost:6379"

    # Qdrant Configuration
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_grpc_port: int = 6334

    # Embedding Model Configuration
    embedding_model: str = "text-embedding-3-small"
    embedding_dimension: int = 1536

    # Differential Privacy Configuration
    dp_epsilon: float = 1.0
    dp_sensitivity: float = 1.0

    # k-Anonymity Configuration
    k_anonymity_threshold: int = 5

    # Cache Configuration
    cache_ttl_seconds: int = 86400
    cache_similarity_threshold: float = 0.92
    max_points_per_tenant: int = 10000
    eviction_interval_seconds: int = 3600

    # Tenant Configuration
    tenant_header: str = "X-Tenant-ID"

    # Admin API Configuration
    admin_api_key: str = "change-me-in-production"

    # Application Configuration
    log_level: str = "info"
    host: str = "0.0.0.0"
    port: int = 8000

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
