"""Tenant context model for request lifecycle."""

from pydantic import BaseModel, Field
from typing import Literal


class TenantContext(BaseModel):
    """Represents tenant identity and configuration within a request lifecycle.
    
    Attributes:
        tenant_id: Unique identifier for the tenant.
        tier: Tenant tier determining privacy features (standard vs compliance).
        cache_namespace: Derived namespace string for cache isolation.
    """
    
    tenant_id: str = Field(..., description="Unique tenant identifier")
    tier: Literal["standard", "compliance"] = Field(
        default="standard",
        description="Tenant tier: standard (no DP) or compliance (DP + k-anonymity)"
    )
    cache_namespace: str = Field(..., description="Derived cache namespace")
    
    @classmethod
    def create(cls, tenant_id: str, tier: Literal["standard", "compliance"] = "standard") -> "TenantContext":
        """Create a TenantContext with derived cache_namespace.
        
        Args:
            tenant_id: Unique tenant identifier.
            tier: Tenant tier (standard or compliance).
            
        Returns:
            TenantContext instance with populated cache_namespace.
        """
        cache_namespace = f"tenant:{tenant_id}"
        return cls(tenant_id=tenant_id, tier=tier, cache_namespace=cache_namespace)
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "tenant_id": "acme-corp",
                "tier": "compliance",
                "cache_namespace": "tenant:acme-corp"
            }
        }
    }
