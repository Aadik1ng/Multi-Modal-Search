"""
Factory functions to instantiate providers based on .env configuration.
This is the plug-and-play mechanism for swapping implementations.
"""

from typing import TYPE_CHECKING
from src.config.settings import settings

if TYPE_CHECKING:
    from .llm.base import BaseLLMClient
    from .vectordb.base import BaseVectorDB
    from .nosql.base import BaseNoSQLDB
    from .embeddings.base import BaseEmbedder


def get_llm_client() -> "BaseLLMClient":
    """Get LLM client based on configured provider."""
    from .llm.litellm_client import LiteLLMClient
    return LiteLLMClient()


def get_vector_db() -> "BaseVectorDB":
    """Get vector database based on configured provider."""
    if settings.vector_db_provider == "qdrant":
        from .vectordb.qdrant_provider import QdrantProvider
        return QdrantProvider()
    elif settings.vector_db_provider == "weaviate":
        from .vectordb.weaviate_provider import WeaviateProvider
        return WeaviateProvider()
    elif settings.vector_db_provider == "chroma":
        from .vectordb.chroma_provider import ChromaDBProvider
        return ChromaDBProvider()
    else:
        raise ValueError(f"Unknown vector DB provider: {settings.vector_db_provider}")


def get_nosql_db() -> "BaseNoSQLDB":
    """Get NoSQL database based on configured provider."""
    if settings.nosql_provider == "mongodb":
        from .nosql.mongodb_provider import MongoDBProvider
        return MongoDBProvider()
    else:
        raise ValueError(f"Unknown NoSQL provider: {settings.nosql_provider}")


def get_embedder() -> "BaseEmbedder":
    """Get embedder for multimodal embeddings."""
    from .embeddings.clip_embedder import CLIPEmbedder
    return CLIPEmbedder()
