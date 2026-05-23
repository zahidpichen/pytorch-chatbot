"""Gateway routing policy engine for cache decisions."""

from dataclasses import dataclass
from typing import Optional

from app.models.tenant import TenantContext


@dataclass
class PolicyDecision:
    """Result of policy evaluation for a request.
    
    Attributes:
        namespace: Cache namespace for this request.
        allow_cache_read: Whether cache read is permitted.
        allow_cache_write: Whether cache write is permitted.
        apply_dp: Whether differential privacy should be applied.
        k_threshold: k-anonymity threshold for this tenant.
    """
    namespace: str
    allow_cache_read: bool
    allow_cache_write: bool
    apply_dp: bool
    k_threshold: int


class PolicyEngine:
    """Gateway-level routing policy engine.
    
    Determines, before any cache lookup:
    - Which cache namespace a request should be routed to
    - Whether the request is allowed to proceed
    - Whether DP and k-anonymity apply
    
    This is the single source of truth for routing decisions.
    """
    
    def __init__(self, config):
        """Initialize policy engine with configuration.
        
        Args:
            config: Application settings object.
        """
        self._config = config
    
    def evaluate(self, tenant_ctx: TenantContext, embedding: Optional = None) -> PolicyDecision:
        """Evaluate policy for a given tenant context.
        
        Args:
            tenant_ctx: Tenant context from middleware.
            embedding: Optional embedding (not used in basic policy, reserved for future).
            
        Returns:
            PolicyDecision with routing instructions.
        """
        # Base decision: all tenants get isolated namespace
        namespace = tenant_ctx.cache_namespace
        
        # Default: allow cache operations
        allow_cache_read = True
        allow_cache_write = True
        
        # DP and k-anonymity only for compliance tier
        apply_dp = tenant_ctx.tier == "compliance"
        k_threshold = self._config.k_anonymity_threshold if apply_dp else 0
        
        return PolicyDecision(
            namespace=namespace,
            allow_cache_read=allow_cache_read,
            allow_cache_write=allow_cache_write,
            apply_dp=apply_dp,
            k_threshold=k_threshold,
        )
    
    def is_quota_breached(self, tenant_id: str, current_count: int) -> bool:
        """Check if tenant has exceeded their cache quota.
        
        Args:
            tenant_id: Tenant identifier.
            current_count: Current number of cached points.
            
        Returns:
            True if quota is breached.
        """
        return current_count >= self._config.max_points_per_tenant
    
    def revoke_cache_access(self, reason: str) -> PolicyDecision:
        """Create a policy decision that revokes cache access.
        
        Args:
            reason: Reason for revocation (for logging).
            
        Returns:
            PolicyDecision with cache access disabled.
        """
        return PolicyDecision(
            namespace="revoked",
            allow_cache_read=False,
            allow_cache_write=False,
            apply_dp=False,
            k_threshold=0,
        )
