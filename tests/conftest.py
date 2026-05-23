"""Shared test fixtures and utilities."""

import asyncio
from typing import AsyncGenerator, Generator
from unittest.mock import AsyncMock, MagicMock, patch

import numpy as np
import pytest
import redis.asyncio as redis
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

from app.main import create_app
from app.config import Settings


@pytest.fixture
def mock_settings() -> Settings:
    """Create mock settings for testing."""
    settings = MagicMock(spec=Settings)
    settings.redis_url = "redis://localhost:6379"
    settings.qdrant_host = "localhost"
    settings.qdrant_port = 6333
    settings.embedding_model = "test-model"
    settings.embedding_dimension = 1536
    settings.dp_epsilon = 1.0
    settings.dp_sensitivity = 1.0
    settings.k_anonymity_threshold = 5
    settings.cache_ttl_seconds = 86400
    settings.cache_similarity_threshold = 0.92
    settings.max_points_per_tenant = 10000
    settings.tenant_header = "X-Tenant-ID"
    settings.admin_api_key = "test-key"
    return settings


@pytest.fixture
def mock_redis() -> AsyncMock:
    """Create mock Redis client."""
    redis_mock = AsyncMock(spec=redis.Redis)
    redis_mock.get = AsyncMock(return_value=None)
    redis_mock.set = AsyncMock(return_value=True)
    redis_mock.incr = AsyncMock(return_value=1)
    redis_mock.expire = AsyncMock(return_value=True)
    redis_mock.close = AsyncMock()
    return redis_mock


@pytest.fixture
def mock_qdrant() -> MagicMock:
    """Create mock Qdrant client."""
    qdrant_mock = MagicMock(spec=QdrantClient)
    qdrant_mock.search = MagicMock(return_value=[])
    qdrant_mock.upsert = MagicMock(return_value=True)
    qdrant_mock.delete = MagicMock(return_value=True)
    qdrant_mock.client = MagicMock()
    qdrant_mock.client.close = MagicMock()
    return qdrant_mock


@pytest.fixture
def mock_encoder() -> AsyncMock:
    """Create mock embedding encoder."""
    encoder_mock = AsyncMock()
    # Return a random unit vector
    encoder_mock.encode = AsyncMock(return_value=np.random.rand(1536).astype(np.float32))
    encoder_mock.dimension = 1536
    return encoder_mock


@pytest.fixture
def sample_embedding() -> np.ndarray:
    """Generate a sample L2-normalised embedding."""
    vec = np.random.rand(1536).astype(np.float32)
    return vec / np.linalg.norm(vec)


@pytest.fixture
def app(mock_settings: Settings) -> Generator:
    """Create test application with mocked dependencies."""
    with patch('app.dependencies.get_settings', return_value=mock_settings):
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            test_app = create_app()
            yield test_app


@pytest.fixture
def client(app) -> Generator[TestClient, None, None]:
    """Create test client for the application."""
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def tenant_headers() -> dict:
    """Default tenant headers for test requests."""
    return {"X-Tenant-ID": "test-tenant"}


@pytest.fixture
def compliance_tenant_headers() -> dict:
    """Tenant headers for compliance tier tenant."""
    return {"X-Tenant-ID": "compliance-tenant"}


@pytest.fixture
def sample_rag_query() -> dict:
    """Sample RAG query request body."""
    return {
        "query": "What is the refund policy?",
        "top_k": 3
    }


# Phase 1 specific fixtures
@pytest.fixture(scope="session")
def event_loop() -> Generator[asyncio.AbstractEventLoop, None, None]:
    """Create event loop for async tests."""
    loop = asyncio.get_event_loop_policy().new_event_loop()
    yield loop
    loop.close()
