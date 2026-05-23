"""Tenant extraction middleware for request context injection."""

from typing import Callable
from fastapi import Request, HTTPException
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.responses import Response

from app.config import get_settings
from app.models.tenant import TenantContext


class TenantMiddleware(BaseHTTPMiddleware):
    """Extracts tenant identity from request headers and attaches TenantContext.
    
    This middleware runs before every request and:
    1. Reads the tenant ID from configured header (default: X-Tenant-ID)
    2. Looks up tenant tier from Redis registry
    3. Builds TenantContext and attaches to request.state
    4. Adds X-Tenant-Namespace to response headers
    
    Returns HTTP 401 if no tenant header is present.
    """
    
    def __init__(self, app, redis_client=None):
        super().__init__(app)
        self._redis_client = redis_client
        self._settings = get_settings()
    
    async def _get_tenant_tier(self, tenant_id: str) -> str:
        """Look up tenant tier from Redis registry.
        
        Args:
            tenant_id: The tenant identifier.
            
        Returns:
            Tier string ('standard' or 'compliance'), defaults to 'standard'.
        """
        if self._redis_client is None:
            return "standard"
        
        try:
            tier = await self._redis_client.get(f"tenant_registry:{tenant_id}")
            if tier:
                return tier.decode() if isinstance(tier, bytes) else tier
        except Exception:
            pass
        
        return "standard"
    
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        """Process request and inject tenant context.
        
        Args:
            request: Incoming FastAPI request.
            call_next: Next middleware/handler in chain.
            
        Returns:
            Response with tenant namespace header.
            
        Raises:
            HTTPException: If tenant header is missing (401).
        """
        # Skip tenant check for health endpoints
        if request.url.path in ["/health", "/v1/health"]:
            return await call_next(request)
        
        tenant_id = request.headers.get(self._settings.tenant_header)
        
        if not tenant_id:
            raise HTTPException(
                status_code=401,
                detail=f"Missing required header: {self._settings.tenant_header}"
            )
        
        # Look up tenant tier
        tier = await self._get_tenant_tier(tenant_id)
        
        # Create tenant context
        tenant_ctx = TenantContext.create(tenant_id=tenant_id, tier=tier)
        
        # Attach to request state
        request.state.tenant = tenant_ctx
        
        # Process request
        response = await call_next(request)
        
        # Add namespace header for traceability
        response.headers["X-Tenant-Namespace"] = tenant_ctx.cache_namespace
        
        return response
