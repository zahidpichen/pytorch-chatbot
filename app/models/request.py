"""Request and response models for RAG queries."""

from pydantic import BaseModel, Field
from typing import Optional, List, Any
import numpy as np


class RAGQueryRequest(BaseModel):
    """Incoming RAG query request model.
    
    Attributes:
        query: The text query to process.
        top_k: Optional number of top results to retrieve (default: 3).
    """
    
    query: str = Field(..., description="The query text", min_length=1)
    top_k: int = Field(default=3, ge=1, le=20, description="Number of top results")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "query": "What is the refund policy?",
                "top_k": 3
            }
        }
    }


class SourceChunk(BaseModel):
    """Represents a retrieved document chunk with metadata.
    
    Attributes:
        content: The text content of the chunk.
        source_id: Identifier for the source document.
        score: Similarity score from retrieval.
        metadata: Additional metadata about the chunk.
    """
    
    content: str = Field(..., description="Text content of the chunk")
    source_id: str = Field(..., description="Source document identifier")
    score: float = Field(..., description="Similarity score")
    metadata: dict = Field(default_factory=dict, description="Additional metadata")


class RAGQueryResponse(BaseModel):
    """Outgoing RAG query response model.
    
    Attributes:
        answer: The generated answer.
        source_chunks: List of retrieved source chunks.
        cache_hit: Whether the response came from cache.
        tenant_id: The tenant ID for traceability.
        processing_time_ms: Time taken to process the request.
    """
    
    answer: str = Field(..., description="Generated answer")
    source_chunks: List[SourceChunk] = Field(
        default_factory=list,
        description="Retrieved source chunks"
    )
    cache_hit: bool = Field(default=False, description="Whether response was cached")
    tenant_id: str = Field(..., description="Tenant identifier")
    processing_time_ms: float = Field(default=0.0, description="Processing time in milliseconds")
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "answer": "Our refund policy allows returns within 30 days...",
                "source_chunks": [
                    {
                        "content": "Refunds are processed within 30 days of purchase.",
                        "source_id": "doc-123",
                        "score": 0.95,
                        "metadata": {"page": 1}
                    }
                ],
                "cache_hit": False,
                "tenant_id": "acme-corp",
                "processing_time_ms": 245.5
            }
        }
    }


class CacheDecision(BaseModel):
    """Internal model passed between gateway and cache layer.
    
    Attributes:
        embedding: The L2-normalised embedding vector.
        tenant_ctx: Tenant context for routing decisions.
        k_count: Current k-anonymity count (for compliance tier).
        allow_cache_read: Whether cache read is allowed.
        allow_cache_write: Whether cache write is allowed.
    """
    
    embedding: Any = Field(..., description="L2-normalised embedding vector")
    tenant_ctx: Any = Field(..., description="TenantContext instance")
    k_count: int = Field(default=0, description="Current k-anonymity count")
    allow_cache_read: bool = Field(default=True, description="Cache read permission")
    allow_cache_write: bool = Field(default=True, description="Cache write permission")
    
    class Config:
        arbitrary_types_allowed = True
