"""
Configuration settings loaded from .env file.
All configurable options for plug-and-play architecture.
"""

from typing import Literal, Optional
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # ===========================================================
    # LLM Configuration
    # ===========================================================
    llm_provider: Literal["groq", "openai", "anthropic"] = "groq"
    llm_model: str = "groq/llama-3.3-70b-versatile"
    groq_api_key: Optional[str] = None
    openai_api_key: Optional[str] = None
    anthropic_api_key: Optional[str] = None
    
    # ===========================================================
    # Vector Database Configuration
    # ===========================================================
    vector_db_provider: Literal["qdrant", "weaviate", "chroma"] = "chroma"
    
    # Qdrant settings
    qdrant_host: str = "localhost"
    qdrant_port: int = 6333
    qdrant_collection_text: str = "fashion_text"
    qdrant_collection_image: str = "fashion_image"
    
    # Weaviate settings
    weaviate_host: str = "localhost"
    weaviate_port: int = 8080
    weaviate_grpc_port: int = 50051
    
    # ChromaDB settings
    chroma_host: Optional[str] = None  # None = use persistent local mode
    chroma_port: int = 8000
    chroma_persist_dir: str = "./data/chroma"
    chroma_collection_text: str = "fashion_text"
    chroma_collection_image: str = "fashion_image"
    
    # ===========================================================
    # NoSQL Database Configuration
    # ===========================================================
    nosql_provider: Literal["mongodb"] = "mongodb"
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "fashion_search"
    mongodb_collection: str = "products"
    
    # ===========================================================
    # Embedding Configuration
    # ===========================================================
    embedding_model: str = "openai/clip-vit-base-patch32"
    embedding_dimension: int = 512
    
    # ===========================================================
    # Data Configuration
    # ===========================================================
    dataset_sample_size: int = 5000
    data_dir: str = "./data"
    
    # ===========================================================
    # API Configuration
    # ===========================================================
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    debug: bool = True
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Default settings instance
settings = get_settings()
