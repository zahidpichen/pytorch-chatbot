"""Main FastAPI application entrypoint."""

from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.dependencies import get_app_deps
from app.gateway.router import router
from app.gateway.middleware import TenantMiddleware


settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager for startup/shutdown hooks.
    
    Initialises Redis, Qdrant, and embedding model on startup.
    Gracefully closes connections on shutdown.
    
    Args:
        app: FastAPI application instance.
        
    Yields:
        None (context manager).
    """
    # Startup
    deps = get_app_deps()
    await deps.initialise()
    
    yield
    
    # Shutdown
    await deps.shutdown()


def create_app() -> FastAPI:
    """Create and configure FastAPI application.
    
    Returns:
        Configured FastAPI application instance.
    """
    app = FastAPI(
        title="Multi-Tenant RAG Semantic Cache",
        description="AI Gateway with Metadata-Scoped Vector Cache and Differential Privacy",
        version="0.1.0",
        lifespan=lifespan,
    )
    
    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # Configure appropriately for production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Add tenant middleware (must be after CORS)
    # Note: We'll inject the redis client after initialisation
    app.add_middleware(TenantMiddleware)
    
    # Mount routers
    app.include_router(router)
    
    # Health check at root
    @app.get("/health")
    async def root_health():
        return {"status": "healthy", "service": "rag-cache"}
    
    return app


# Create application instance
app = create_app()


if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=True,
    )
