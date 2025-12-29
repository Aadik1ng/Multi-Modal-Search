"""
Abstract base class for Vector Database providers.
Implement this interface to add new vector database providers.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import numpy as np


class BaseVectorDB(ABC):
    """Abstract base class for vector database providers."""
    
    @abstractmethod
    async def create_collection(
        self,
        name: str,
        dimension: int,
        distance_metric: str = "cosine"
    ) -> None:
        """
        Create a new collection/index for storing vectors.
        
        Args:
            name: Collection name
            dimension: Vector dimension
            distance_metric: Distance metric (cosine, euclidean, dot)
        """
        pass
    
    @abstractmethod
    async def collection_exists(self, name: str) -> bool:
        """
        Check if a collection exists.
        
        Args:
            name: Collection name
            
        Returns:
            True if collection exists
        """
        pass
    
    @abstractmethod
    async def upsert(
        self,
        collection: str,
        ids: List[str],
        vectors: List[np.ndarray],
        payloads: Optional[List[Dict]] = None
    ) -> None:
        """
        Insert or update vectors in a collection.
        
        Args:
            collection: Collection name
            ids: List of unique IDs for each vector
            vectors: List of numpy arrays (vectors)
            payloads: Optional metadata for each vector
        """
        pass
    
    @abstractmethod
    async def search(
        self,
        collection: str,
        query_vector: np.ndarray,
        top_k: int = 10,
        filters: Optional[Dict] = None
    ) -> List[Dict[str, Any]]:
        """
        Search for similar vectors.
        
        Args:
            collection: Collection name
            query_vector: Query vector as numpy array
            top_k: Number of results to return
            filters: Optional metadata filters
            
        Returns:
            List of results with id, score, and payload
        """
        pass
    
    @abstractmethod
    async def delete(
        self,
        collection: str,
        ids: List[str]
    ) -> None:
        """
        Delete vectors by ID.
        
        Args:
            collection: Collection name
            ids: List of IDs to delete
        """
        pass
