"""
ChromaDB vector database provider implementation.
Lightweight vector database that runs in-process or as a server.
"""

from typing import List, Dict, Any, Optional
import numpy as np

from .base import BaseVectorDB
from src.config.settings import settings


class ChromaDBProvider(BaseVectorDB):
    """
    ChromaDB vector database provider.
    
    ChromaDB is an open-source embedding database that can run:
    - In-memory (ephemeral)
    - Persistent (local storage)
    - Client-server mode
    """
    
    def __init__(self):
        """Initialize ChromaDB client from settings."""
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        
        if settings.chroma_host:
            # Client-server mode
            self.client = chromadb.HttpClient(
                host=settings.chroma_host,
                port=settings.chroma_port
            )
        else:
            # Persistent local mode
            self.client = chromadb.PersistentClient(
                path=settings.chroma_persist_dir,
                settings=ChromaSettings(anonymized_telemetry=False)
            )
        
        self._collections: Dict[str, Any] = {}
    
    async def create_collection(
        self,
        name: str,
        dimension: int,
        distance_metric: str = "cosine"
    ) -> None:
        """Create a new ChromaDB collection."""
        # ChromaDB distance metrics
        distance_map = {
            "cosine": "cosine",
            "euclidean": "l2",
            "dot": "ip"  # inner product
        }
        
        collection = self.client.get_or_create_collection(
            name=name,
            metadata={"hnsw:space": distance_map.get(distance_metric, "cosine")}
        )
        self._collections[name] = collection
    
    async def collection_exists(self, name: str) -> bool:
        """Check if collection exists in ChromaDB."""
        try:
            self.client.get_collection(name)
            return True
        except Exception:
            return False
    
    def _get_collection(self, name: str):
        """Get or fetch a collection."""
        if name not in self._collections:
            self._collections[name] = self.client.get_collection(name)
        return self._collections[name]
    
    async def upsert(
        self,
        collection: str,
        ids: List[str],
        vectors: List[np.ndarray],
        payloads: Optional[List[Dict]] = None
    ) -> None:
        """Upsert vectors into ChromaDB collection."""
        coll = self._get_collection(collection)
        payloads = payloads or [{} for _ in ids]
        
        # Convert numpy arrays to lists
        embeddings = [
            v.tolist() if isinstance(v, np.ndarray) else v 
            for v in vectors
        ]
        
        # ChromaDB stores metadata in 'metadatas' field
        coll.upsert(
            ids=ids,
            embeddings=embeddings,
            metadatas=payloads
        )
    
    async def search(
        self,
        collection: str,
        query_vector: np.ndarray,
        top_k: int = 10,
        filters: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar vectors in ChromaDB."""
        coll = self._get_collection(collection)
        
        vector = query_vector.tolist() if isinstance(query_vector, np.ndarray) else query_vector
        
        # Build where clause for filters
        where = None
        if filters:
            # Clean and normalize filters
            clean_filters = {}
            for k, v in filters.items():
                if v is None:
                    continue
                if isinstance(v, list):
                    # ChromaDB uses $in for list values
                    if len(v) == 1:
                        clean_filters[k] = v[0]
                    elif len(v) > 1:
                        clean_filters[k] = {"$in": v}
                else:
                    clean_filters[k] = v
            
            if len(clean_filters) > 1:
                # ChromaDB requires $and for multi-field filters
                where = {"$and": [{k: v} for k, v in clean_filters.items()]}
            elif len(clean_filters) == 1:
                where = clean_filters
            else:
                where = None
        
        results = coll.query(
            query_embeddings=[vector],
            n_results=top_k,
            where=where,
            include=["metadatas", "distances"]
        )
        
        # Convert ChromaDB results to standard format
        output = []
        if results["ids"] and results["ids"][0]:
            ids = results["ids"][0]
            distances = results["distances"][0] if results["distances"] else [0] * len(ids)
            metadatas = results["metadatas"][0] if results["metadatas"] else [{}] * len(ids)
            
            for i, (id_, distance, metadata) in enumerate(zip(ids, distances, metadatas)):
                # Convert distance to similarity score
                # ChromaDB returns distance (lower is better), we want similarity (higher is better)
                score = 1.0 / (1.0 + distance)  # Simple conversion
                
                output.append({
                    "id": id_,
                    "score": score,
                    "payload": metadata or {}
                })
        
        return output
    
    async def delete(
        self,
        collection: str,
        ids: List[str]
    ) -> None:
        """Delete vectors from ChromaDB by ID."""
        coll = self._get_collection(collection)
        coll.delete(ids=ids)
