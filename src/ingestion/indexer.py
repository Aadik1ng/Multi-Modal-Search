"""
Product indexer for embedding generation and vector database indexing.
"""

from typing import List
from tqdm import tqdm

from src.providers.vectordb.base import BaseVectorDB
from src.providers.nosql.base import BaseNoSQLDB
from src.providers.embeddings.base import BaseEmbedder
from src.config.settings import settings
from .schemas import Product


def get_text_collection_name() -> str:
    """Get the text collection name based on configured provider."""
    if settings.vector_db_provider == "chroma":
        return settings.chroma_collection_text
    return settings.qdrant_collection_text


def get_image_collection_name() -> str:
    """Get the image collection name based on configured provider."""
    if settings.vector_db_provider == "chroma":
        return settings.chroma_collection_image
    return settings.qdrant_collection_image


class ProductIndexer:
    """
    Index products into NoSQL database and vector database.
    
    Generates embeddings for both text descriptions and images,
    storing them in separate vector collections for multimodal search.
    """
    
    def __init__(
        self,
        nosql: BaseNoSQLDB,
        vectordb: BaseVectorDB,
        embedder: BaseEmbedder
    ):
        """
        Initialize indexer with providers.
        
        Args:
            nosql: NoSQL database provider for product documents
            vectordb: Vector database provider for embeddings
            embedder: Embedding provider for text/image embeddings
        """
        self.nosql = nosql
        self.vectordb = vectordb
        self.embedder = embedder
        self.batch_size = 50
        self.text_collection = get_text_collection_name()
        self.image_collection = get_image_collection_name()
    
    async def setup_collections(self) -> None:
        """Create vector collections if they don't exist."""
        dimension = self.embedder.dimension
        
        # Text embeddings collection
        if not await self.vectordb.collection_exists(self.text_collection):
            print(f"Creating text collection: {self.text_collection}")
            await self.vectordb.create_collection(
                name=self.text_collection,
                dimension=dimension,
                distance_metric="cosine"
            )
        
        # Image embeddings collection
        if not await self.vectordb.collection_exists(self.image_collection):
            print(f"Creating image collection: {self.image_collection}")
            await self.vectordb.create_collection(
                name=self.image_collection,
                dimension=dimension,
                distance_metric="cosine"
            )
    
    async def index_products(self, products: List[Product]) -> None:
        """
        Index all products into NoSQL and vector databases.
        
        Args:
            products: List of products to index
        """
        print(f"Indexing {len(products)} products...")
        
        # Setup collections
        await self.setup_collections()
        
        # Process in batches
        for i in tqdm(range(0, len(products), self.batch_size), desc="Indexing batches"):
            batch = products[i:i + self.batch_size]
            await self._index_batch(batch)
        
        print(f"Successfully indexed {len(products)} products")
    
    async def _index_batch(self, products: List[Product]) -> None:
        """Index a batch of products."""
        # Store in NoSQL
        documents = [p.to_dict() for p in products]
        await self.nosql.insert_many(documents)
        
        # Generate and store text embeddings
        texts = [p.description for p in products]
        text_embeddings = await self.embedder.embed_texts(texts)
        
        await self.vectordb.upsert(
            collection=self.text_collection,
            ids=[p.product_id for p in products],
            vectors=text_embeddings,
            payloads=[
                {
                    "product_id": p.product_id,
                    "category": p.category,
                    "color": p.color
                }
                for p in products
            ]
        )
        
        # Generate and store image embeddings (if URLs available)
        products_with_images = [p for p in products if p.image_url]
        if products_with_images:
            try:
                # Convert URL paths to filesystem paths
                # image_url is like "/images/123.jpg" but we need "data/images/123.jpg"
                image_paths = []
                for p in products_with_images:
                    if p.image_url.startswith("/images/"):
                        # Local path - convert to filesystem path
                        image_paths.append(f"data{p.image_url}")
                    else:
                        # External URL or other format
                        image_paths.append(p.image_url)
                
                image_embeddings = await self.embedder.embed_images(image_paths)
                
                await self.vectordb.upsert(
                    collection=self.image_collection,
                    ids=[p.product_id for p in products_with_images],
                    vectors=image_embeddings,
                    payloads=[
                        {
                            "product_id": p.product_id,
                            "category": p.category,
                            "color": p.color
                        }
                        for p in products_with_images
                    ]
                )
            except Exception as e:
                print(f"Warning: Failed to embed some images: {e}")
    
    async def get_stats(self) -> dict:
        """Get indexing statistics."""
        nosql_count = await self.nosql.count()
        
        return {
            "nosql_products": nosql_count,
            "text_collection": self.text_collection,
            "image_collection": self.image_collection
        }

