"""FastAPI dependency injection providers."""

from functools import lru_cache
from typing import AsyncGenerator, Optional

import redis.asyncio as redis
from qdrant_client import QdrantClient
from fastapi import Request

from app.config import Settings, get_settings
from app.embeddings.encoder import Encoder
from app.models.tenant import TenantContext
from app.gateway.policy import PolicyEngine


class AppDependencies:
    """Container for shared application dependencies.
    
    Manages lifecycle of Redis, Qdrant, encoder, and policy engine instances.
    Use get_app_deps() to access during request handling.
    """
    
    def __init__(self):
        self.redis: Optional[redis.Redis] = None
        self.qdrant: Optional[QdrantClient] = None
        self.encoder: Optional[Encoder] = None
        self.policy_engine: Optional[PolicyEngine] = None
        self.settings: Settings = get_settings()
    
    async def initialise(self) -> None:
        """Initialise all clients on startup."""
        settings = self.settings
        
        # Redis client
        self.redis = redis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=False
        )
        
        # Qdrant client
        self.qdrant = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            prefer_grpc=False
        )
        
        # Encoder - use local model for development
        self.encoder = Encoder(
            model_name=settings.embedding_model,
            dimension=settings.embedding_dimension,
            use_local=True  # Default to local for dev
        )
        
        # Policy engine
        self.policy_engine = PolicyEngine(settings)
    
    async def shutdown(self) -> None:
        """Gracefully close all clients on shutdown."""
        if self.redis:
            await self.redis.aclose()
        
        if self.qdrant:
            # Qdrant client cleanup - use internal _client if available
            if hasattr(self.qdrant, '_client') and self.qdrant._client:
                if hasattr(self.qdrant._client, 'close'):
                    self.qdrant._client.close()


# Global dependencies instance
_app_deps: Optional[AppDependencies] = None


def get_app_deps() -> AppDependencies:
    """Get the global dependencies instance."""
    global _app_deps
    if _app_deps is None:
        _app_deps = AppDependencies()
    return _app_deps


async def get_redis() -> AsyncGenerator[redis.Redis, None]:
    """FastAPI dependency: Redis client from app state.
    
    Yields:
        Async Redis client instance.
    """
    deps = get_app_deps()
    if deps.redis is None:
        raise RuntimeError("Redis not initialised. Call initialise() first.")
    yield deps.redis


async def get_qdrant() -> AsyncGenerator[QdrantClient, None]:
    """FastAPI dependency: Qdrant client from app state.
    
    Yields:
        Qdrant client instance.
    """
    deps = get_app_deps()
    if deps.qdrant is None:
        raise RuntimeError("Qdrant not initialised. Call initialise() first.")
    yield deps.qdrant


async def get_encoder() -> AsyncGenerator[Encoder, None]:
    """FastAPI dependency: Embedding encoder from app state.
    
    Yields:
        Encoder instance.
    """
    deps = get_app_deps()
    if deps.encoder is None:
        raise RuntimeError("Encoder not initialised. Call initialise() first.")
    yield deps.encoder


async def get_policy_engine() -> AsyncGenerator[PolicyEngine, None]:
    """FastAPI dependency: Policy engine from app state.
    
    Yields:
        PolicyEngine instance.
    """
    deps = get_app_deps()
    if deps.policy_engine is None:
        raise RuntimeError("PolicyEngine not initialised. Call initialise() first.")
    yield deps.policy_engine


def get_tenant(request: Request) -> TenantContext:
    """FastAPI dependency: Extract tenant from request state.
    
    Args:
        request: FastAPI request object with tenant in state.
        
    Returns:
        TenantContext attached by middleware.
        
    Raises:
        RuntimeError: If tenant context not found (middleware didn't run).
    """
    tenant_ctx = getattr(request.state, "tenant", None)
    if tenant_ctx is None:
        raise RuntimeError("Tenant context not found. Did middleware run?")
    return tenant_ctx
