"""
MongoDB provider implementation for product document storage.
"""

from typing import List, Dict, Any, Optional
from motor.motor_asyncio import AsyncIOMotorClient

from .base import BaseNoSQLDB
from src.config.settings import settings


class MongoDBProvider(BaseNoSQLDB):
    """
    MongoDB provider for storing product documents.
    
    Uses Motor for async MongoDB operations.
    """
    
    def __init__(self):
        """Initialize MongoDB connection from settings."""
        self.client: Optional[AsyncIOMotorClient] = None
        self.db = None
        self.collection = None
        self._connect_sync()
    
    def _connect_sync(self) -> None:
        """Synchronous connection for initialization."""
        self.client = AsyncIOMotorClient(settings.mongodb_uri)
        self.db = self.client[settings.mongodb_database]
        self.collection = self.db[settings.mongodb_collection]
    
    async def connect(self) -> None:
        """Establish connection to MongoDB."""
        if self.client is None:
            self._connect_sync()
    
    async def disconnect(self) -> None:
        """Close the MongoDB connection."""
        if self.client:
            self.client.close()
            self.client = None
    
    async def insert_one(self, document: Dict[str, Any]) -> str:
        """Insert a single document into MongoDB."""
        result = await self.collection.insert_one(document)
        return str(result.inserted_id)
    
    async def insert_many(self, documents: List[Dict[str, Any]]) -> List[str]:
        """Insert multiple documents into MongoDB."""
        if not documents:
            return []
        result = await self.collection.insert_many(documents)
        return [str(id_) for id_ in result.inserted_ids]
    
    async def find_by_id(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Find a document by product_id."""
        document = await self.collection.find_one({"product_id": doc_id})
        if document:
            document["_id"] = str(document["_id"])
        return document
    
    async def find_by_ids(self, doc_ids: List[str]) -> List[Dict[str, Any]]:
        """Find multiple documents by product_ids."""
        cursor = self.collection.find({"product_id": {"$in": doc_ids}})
        documents = await cursor.to_list(length=len(doc_ids))
        
        # Convert ObjectId to string and maintain order
        id_to_doc = {}
        for doc in documents:
            doc["_id"] = str(doc["_id"])
            id_to_doc[doc["product_id"]] = doc
        
        # Return in the order of input IDs
        return [id_to_doc[id_] for id_ in doc_ids if id_ in id_to_doc]
    
    async def find(
        self,
        query: Dict[str, Any],
        limit: int = 100
    ) -> List[Dict[str, Any]]:
        """Find documents matching a query."""
        cursor = self.collection.find(query).limit(limit)
        documents = await cursor.to_list(length=limit)
        for doc in documents:
            doc["_id"] = str(doc["_id"])
        return documents
    
    async def count(self, query: Optional[Dict[str, Any]] = None) -> int:
        """Count documents matching a query."""
        return await self.collection.count_documents(query or {})
    
    async def delete_by_id(self, doc_id: str) -> bool:
        """Delete a document by product_id."""
        result = await self.collection.delete_one({"product_id": doc_id})
        return result.deleted_count > 0
    
    async def drop_collection(self) -> None:
        """Drop the entire collection (use with caution)."""
        await self.collection.drop()
    
    async def create_indexes(self) -> None:
        """Create indexes for better query performance."""
        await self.collection.create_index("product_id", unique=True)
        await self.collection.create_index("category")
        await self.collection.create_index("subcategory")
