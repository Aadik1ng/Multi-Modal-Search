"""
Multimodal Retriever for executing search queries and combining results.
"""

from typing import List, Dict, Any, Optional
from collections import defaultdict
import numpy as np

from src.providers.vectordb.base import BaseVectorDB
from src.providers.nosql.base import BaseNoSQLDB
from src.providers.embeddings.base import BaseEmbedder
from src.config.settings import settings
from src.ingestion.schemas import SearchPlan, ProductResult
from src.ingestion.indexer import get_text_collection_name, get_image_collection_name


class MultimodalRetriever:
    """
    Multimodal retriever for text and image search.
    
    Executes vector searches based on the query plan and combines
    results using Reciprocal Rank Fusion (RRF).
    """
    
    def __init__(
        self,
        vectordb: BaseVectorDB,
        embedder: BaseEmbedder,
        nosql: BaseNoSQLDB
    ):
        """
        Initialize retriever with providers.
        
        Args:
            vectordb: Vector database for similarity search
            embedder: Embedding model for query encoding
            nosql: NoSQL database for product documents
        """
        self.vectordb = vectordb
        self.embedder = embedder
        self.nosql = nosql
        self.text_collection = get_text_collection_name()
        self.image_collection = get_image_collection_name()
    
    async def retrieve(
        self,
        plan: SearchPlan,
        query_text: Optional[str] = None,
        query_image: Optional[bytes] = None
    ) -> List[ProductResult]:
        """
        Execute multimodal search based on the query plan.
        
        Args:
            plan: Search plan from the planner
            query_text: User's text query
            query_image: User's uploaded image (bytes)
            
        Returns:
            List of ProductResult sorted by relevance
        """
        all_results = []
        
        # Text search
        text_weight = plan.modality_weights.get("text", 0.5)
        if text_weight > 0 and plan.refined_queries:
            text_results = await self._text_search(
                queries=plan.refined_queries,
                top_k=plan.top_k,
                filters=plan.filters
            )
            all_results.append(("text", text_results, text_weight))
        
        # Image search
        image_weight = plan.modality_weights.get("image", 0.5)
        if image_weight > 0 and query_image:
            image_results = await self._image_search(
                image=query_image,
                top_k=plan.top_k,
                filters=plan.filters
            )
            all_results.append(("image", image_results, image_weight))
        
        # If we have text but no refined queries, use original text
        if not all_results and query_text:
            text_results = await self._text_search(
                queries=[query_text],
                top_k=plan.top_k,
                filters=plan.filters
            )
            all_results.append(("text", text_results, 1.0))
        
        # Combine results using RRF
        fused_results = self._reciprocal_rank_fusion(all_results)
        
        # Enrich with full product data
        enriched = await self._enrich_results(fused_results[:10])
        
        return enriched
    
    async def _text_search(
        self,
        queries: List[str],
        top_k: int,
        filters: Dict
    ) -> List[Dict[str, Any]]:
        """Execute text embedding searches."""
        all_results = []
        
        # Clean filters (remove None values)
        clean_filters = {k: v for k, v in filters.items() if v is not None}
        print(f"[Text Search] Queries: {queries}, Filters: {clean_filters or 'None'}")
        
        for query in queries:
            embedding = await self.embedder.embed_text(query)
            
            results = await self.vectordb.search(
                collection=self.text_collection,
                query_vector=embedding,
                top_k=top_k,
                filters=clean_filters if clean_filters else None
            )
            all_results.extend(results)
        
        print(f"[Text Search] Found {len(all_results)} results")
        return all_results
    
    async def _image_search(
        self,
        image: bytes,
        top_k: int,
        filters: Dict
    ) -> List[Dict[str, Any]]:
        """Execute image embedding search."""
        print(f"[Image Search] Generating embedding for uploaded image...")
        embedding = await self.embedder.embed_image(image)
        print(f"[Image Search] Embedding generated, searching {self.image_collection}...")
        
        # For image search, don't apply filters - let visual similarity speak for itself
        # This gives better results for cross-domain image queries
        results = await self.vectordb.search(
            collection=self.image_collection,
            query_vector=embedding,
            top_k=top_k,
            filters=None  # No filters for image search
        )
        
        print(f"[Image Search] Found {len(results)} results")
        return results
    
    def _reciprocal_rank_fusion(
        self,
        result_lists: List[tuple],
        k: int = 60
    ) -> List[Dict[str, Any]]:
        """
        Combine multiple result lists using Reciprocal Rank Fusion.
        
        RRF is a simple but effective method to combine rankings:
        score(d) = Σ weight * (1 / (k + rank(d)))
        
        Args:
            result_lists: List of (name, results, weight) tuples
            k: RRF constant (default 60)
            
        Returns:
            Combined and reranked results
        """
        if not result_lists:
            return []
        
        # Aggregate scores by product_id
        scores: Dict[str, float] = defaultdict(float)
        product_data: Dict[str, Dict] = {}
        
        for name, results, weight in result_lists:
            for rank, result in enumerate(results):
                product_id = result.get("id", result.get("product_id"))
                if not product_id:
                    continue
                
                # RRF score
                rrf_score = weight * (1.0 / (k + rank + 1))
                scores[product_id] += rrf_score
                
                # Keep the best metadata we have
                if product_id not in product_data:
                    product_data[product_id] = result
        
        # Sort by combined score
        sorted_ids = sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
        
        # Build final results
        fused = []
        for product_id in sorted_ids:
            result = product_data[product_id].copy()
            result["id"] = product_id
            result["score"] = scores[product_id]
            fused.append(result)
        
        return fused
    
    async def _enrich_results(
        self,
        results: List[Dict[str, Any]]
    ) -> List[ProductResult]:
        """Enrich results with full product data from NoSQL."""
        if not results:
            return []
        
        product_ids = [r["id"] for r in results]
        products = await self.nosql.find_by_ids(product_ids)
        
        # Create lookup
        id_to_product = {p["product_id"]: p for p in products}
        
        enriched = []
        for result in results:
            product_id = result["id"]
            product = id_to_product.get(product_id, {})
            
            enriched.append(ProductResult(
                product_id=product_id,
                description=product.get("description", ""),
                image_url=product.get("image_url", ""),
                score=result.get("score", 0.0),
                category=product.get("category"),
                subcategory=product.get("subcategory"),
                color=product.get("color")
            ))
        
        return enriched
