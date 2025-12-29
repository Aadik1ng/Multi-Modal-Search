"""
Abstract base class for NoSQL database providers.
Implement this interface to add new NoSQL database providers.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseNoSQLDB(ABC):
    """Abstract base class for NoSQL database providers."""
    
    @abstractmethod
    async def connect(self) -> None:
        """Establish connection to the database."""
        pass
    
    @abstractmethod
    async def disconnect(self) -> None:
        """Close the database connection."""
        pass
    
    @abstractmethod
    async def insert_one(self, document: Dict[str, Any]) -> str:
        """
        Insert a single document.
        
        Args:
            document: Document to insert
            
        Returns:
            Inserted document ID
        """
        pass
    
    @abstractmethod
    async def insert_many(self, documents: List[Dict[str, Any]]) -> List[str]:
        """
        Insert multiple documents.
        
        Args:
            documents: List of documents to insert
            
        Returns:
            List of inserted document IDs
        """
        pass
    
    @abstractmethod
    async def find_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """
        Find a document by its ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            Document if found, None otherwise
        """
        pass
    
    @abstractmethod
    async def find_by_ids(self, doc_ids: List[str]) -> List[Dict[str, Any]]:
        """
        Find multiple documents by their IDs.
        
        Args:
            doc_ids: List of document IDs
            
        Returns:
            List of found documents
        """
        pass
    
    @abstractmethod
    async def find(
        self,
        query: Dict[str, Any],
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """
        Find documents matching a query.
        
        Args:
            query: Query filter
            limit: Maximum number of results
            
        Returns:
            List of matching documents
        """
        pass
    
    @abstractmethod
    async def count(self, query: Optional[Dict[str, Any]] = None) -> int:
        """
        Count documents matching a query.
        
        Args:
            query: Optional query filter
            
        Returns:
            Count of matching documents
        """
        pass
    
    @abstractmethod
    async def delete_by_id(self, doc_id: str) -> bool:
        """
        Delete a document by its ID.
        
        Args:
            doc_id: Document ID
            
        Returns:
            True if deleted, False if not found
        """
        pass
