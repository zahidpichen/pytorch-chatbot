"""Phase 1 tests for gateway and middleware."""

import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, AsyncMock

from app.models.tenant import TenantContext


class TestTenantMiddleware:
    """Tests for tenant extraction middleware."""
    
    def test_missing_tenant_header_returns_401(self, app, client: TestClient):
        """Request without tenant header should return 401."""
        # Need to use a path that's not a health endpoint
        response = client.post(
            "/v1/query",
            json={"query": "test query"}
        )
        assert response.status_code == 401
        assert "Missing required header" in response.json()["detail"]
    
    def test_valid_tenant_header_attaches_context(self, client: TestClient, tenant_headers: dict):
        """Valid tenant header should attach context to request."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            response = client.post(
                "/v1/query",
                json={"query": "test query"},
                headers=tenant_headers
            )
            assert response.status_code == 200
            # Response should include tenant_id
            data = response.json()
            assert data["tenant_id"] == "test-tenant"
    
    def test_response_includes_tenant_namespace_header(self, client: TestClient, tenant_headers: dict):
        """Response should include X-Tenant-Namespace header."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            response = client.post(
                "/v1/query",
                json={"query": "test query"},
                headers=tenant_headers
            )
            assert response.headers.get("X-Tenant-Namespace") == "tenant:test-tenant"
    
    def test_compliance_tier_lookup(self, client: TestClient, compliance_tenant_headers: dict):
        """Compliance tier tenant should be looked up correctly."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="compliance"):
            response = client.post(
                "/v1/query",
                json={"query": "test query"},
                headers=compliance_tenant_headers
            )
            assert response.status_code == 200
            data = response.json()
            assert data["tenant_id"] == "compliance-tenant"


class TestGatewayRouter:
    """Tests for gateway router endpoints."""
    
    def test_health_endpoint(self, client: TestClient):
        """Health endpoint should return healthy status."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["service"] == "rag-cache"
    
    def test_v1_health_endpoint(self, client: TestClient):
        """V1 health endpoint should work."""
        response = client.get("/v1/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"
    
    def test_query_returns_cache_miss_on_first_request(
        self, 
        client: TestClient, 
        tenant_headers: dict,
        sample_rag_query: dict
    ):
        """First query should always be a cache miss in Phase 1."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            response = client.post(
                "/v1/query",
                json=sample_rag_query,
                headers=tenant_headers
            )
            assert response.status_code == 200
            data = response.json()
            assert data["cache_hit"] is False
            assert "Phase 1 Stub" in data["answer"]
    
    def test_query_includes_processing_time(
        self, 
        client: TestClient, 
        tenant_headers: dict,
        sample_rag_query: dict
    ):
        """Response should include processing time."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            response = client.post(
                "/v1/query",
                json=sample_rag_query,
                headers=tenant_headers
            )
            assert response.status_code == 200
            data = response.json()
            assert "processing_time_ms" in data
            assert isinstance(data["processing_time_ms"], float)
            assert data["processing_time_ms"] >= 0
    
    def test_query_with_custom_top_k(
        self, 
        client: TestClient, 
        tenant_headers: dict
    ):
        """Query should accept custom top_k parameter."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            response = client.post(
                "/v1/query",
                json={"query": "test", "top_k": 5},
                headers=tenant_headers
            )
            assert response.status_code == 200
    
    def test_query_rejects_invalid_top_k(
        self, 
        client: TestClient, 
        tenant_headers: dict
    ):
        """Query should reject top_k outside valid range."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            # top_k too high
            response = client.post(
                "/v1/query",
                json={"query": "test", "top_k": 21},
                headers=tenant_headers
            )
            assert response.status_code == 422
            
            # top_k too low
            response = client.post(
                "/v1/query",
                json={"query": "test", "top_k": 0},
                headers=tenant_headers
            )
            assert response.status_code == 422
    
    def test_query_rejects_empty_query(
        self, 
        client: TestClient, 
        tenant_headers: dict
    ):
        """Query should reject empty query string."""
        with patch('app.gateway.middleware.TenantMiddleware._get_tenant_tier', return_value="standard"):
            response = client.post(
                "/v1/query",
                json={"query": "", "top_k": 3},
                headers=tenant_headers
            )
            assert response.status_code == 422


class TestTenantContext:
    """Tests for TenantContext model."""
    
    def test_create_derives_namespace(self):
        """TenantContext.create should derive cache_namespace."""
        ctx = TenantContext.create(tenant_id="acme-corp", tier="compliance")
        assert ctx.tenant_id == "acme-corp"
        assert ctx.tier == "compliance"
        assert ctx.cache_namespace == "tenant:acme-corp"
    
    def test_default_tier_is_standard(self):
        """Default tier should be standard."""
        ctx = TenantContext.create(tenant_id="test")
        assert ctx.tier == "standard"
    
    def test_namespace_format(self):
        """Namespace should follow expected format."""
        ctx = TenantContext.create(tenant_id="my-tenant-123")
        assert ctx.cache_namespace.startswith("tenant:")
        assert "my-tenant-123" in ctx.cache_namespace
