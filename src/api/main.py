"""
FastAPI application for the Agentic Fashion Search system.
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from src.config.settings import settings
from src.providers import get_llm_client, get_vector_db, get_nosql_db, get_embedder
from src.agents import QueryPlanner, MultimodalRetriever, Responder


# Global instances (initialized at startup)
_planner = None
_retriever = None
_responder = None
_nosql = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan - initialize and cleanup resources."""
    global _planner, _retriever, _responder, _nosql
    
    print("Initializing Agentic Fashion Search API...")
    
    # Initialize providers
    llm_client = get_llm_client()
    vectordb = get_vector_db()
    nosql = get_nosql_db()
    embedder = get_embedder()
    
    # Initialize agents
    _planner = QueryPlanner(llm_client)
    _retriever = MultimodalRetriever(vectordb, embedder, nosql)
    _responder = Responder(llm_client)
    _nosql = nosql
    
    print("API ready!")
    
    yield
    
    # Cleanup
    await nosql.disconnect()
    print("API shutdown complete.")


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Perplexity for Fashion",
        description="Agentic multimodal search over fashion products",
        version="1.0.0",
        lifespan=lifespan
    )
    
    # CORS middleware for frontend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],  # In production, specify your frontend domain
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    # Include routers
    from .routes import chat
    app.include_router(chat.router, prefix="/api", tags=["chat"])
    
    # Serve product images from data/images
    images_path = Path(__file__).parent.parent.parent / "data" / "images"
    if images_path.exists():
        app.mount("/images", StaticFiles(directory=str(images_path)), name="images")
    
    # Serve frontend static files
    frontend_path = Path(__file__).parent.parent.parent / "frontend"
    if frontend_path.exists():
        app.mount("/", StaticFiles(directory=str(frontend_path), html=True), name="frontend")
    
    return app


def get_planner() -> QueryPlanner:
    """Get the query planner instance."""
    if _planner is None:
        raise RuntimeError("Application not initialized")
    return _planner


def get_retriever() -> MultimodalRetriever:
    """Get the retriever instance."""
    if _retriever is None:
        raise RuntimeError("Application not initialized")
    return _retriever


def get_responder() -> Responder:
    """Get the responder instance."""
    if _responder is None:
        raise RuntimeError("Application not initialized")
    return _responder


def get_nosql():
    """Get the NoSQL database instance."""
    if _nosql is None:
        raise RuntimeError("Application not initialized")
    return _nosql


# Create the app instance
app = create_app()
