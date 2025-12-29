"""
Benchmark builder for creating evaluation datasets.
Generates deterministic test queries from the product catalog.
"""

import json
import random
from typing import List, Dict, Optional
from pathlib import Path

from src.config.settings import settings
from src.ingestion.schemas import Product


class BenchmarkBuilder:
    """
    Build evaluation benchmarks from the product catalog.
    
    Creates self-supervised test queries where:
    - Text query = product description → expected result = same product
    - Image query = product image → expected result = same product
    """
    
    def __init__(self, seed: int = 42):
        """
        Initialize benchmark builder.
        
        Args:
            seed: Random seed for reproducible sampling
        """
        self.seed = seed
        self.benchmark_dir = Path(settings.data_dir) / "benchmarks"
        self.benchmark_dir.mkdir(parents=True, exist_ok=True)
    
    def build_from_products(
        self,
        products: List[Product],
        num_text_queries: int = 100,
        num_image_queries: int = 50,
        num_combined_queries: int = 30
    ) -> Dict:
        """
        Build a complete benchmark from product data.
        
        Args:
            products: List of products to sample from
            num_text_queries: Number of text-only queries
            num_image_queries: Number of image-only queries
            num_combined_queries: Number of text+image queries
            
        Returns:
            Benchmark dictionary with queries and expected results
        """
        random.seed(self.seed)
        
        # Sample products for each query type
        text_products = random.sample(products, min(num_text_queries, len(products)))
        image_products = random.sample(
            [p for p in products if p.image_url],
            min(num_image_queries, len([p for p in products if p.image_url]))
        )
        combined_products = random.sample(
            [p for p in products if p.image_url],
            min(num_combined_queries, len([p for p in products if p.image_url]))
        )
        
        benchmark = {
            "version": "1.0",
            "seed": self.seed,
            "queries": []
        }
        
        # Text-only queries (identity: description → same product)
        for product in text_products:
            benchmark["queries"].append({
                "id": f"text_{product.product_id}",
                "type": "text",
                "query_text": product.description,
                "expected_product_id": product.product_id,
                "expected_in_top_k": 10
            })
        
        # Image-only queries (identity: image → same product)
        for product in image_products:
            benchmark["queries"].append({
                "id": f"image_{product.product_id}",
                "type": "image",
                "query_image_url": product.image_url,
                "expected_product_id": product.product_id,
                "expected_in_top_k": 10
            })
        
        # Combined queries (image + color modification)
        color_variations = ["red", "blue", "black", "white", "green"]
        for i, product in enumerate(combined_products):
            target_color = color_variations[i % len(color_variations)]
            benchmark["queries"].append({
                "id": f"combined_{product.product_id}",
                "type": "combined",
                "query_text": f"similar style but in {target_color}",
                "query_image_url": product.image_url,
                "expected_product_id": product.product_id,  # Self as baseline
                "expected_in_top_k": 20,  # Looser for combined
                "note": "Combined query - checking if similar items retrieved"
            })
        
        return benchmark
    
    def build_paraphrased_queries(
        self,
        products: List[Product],
        num_queries: int = 50
    ) -> List[Dict]:
        """
        Build queries using simple paraphrasing rules.
        
        These are deterministic transformations of product descriptions
        that should still match the original product.
        """
        random.seed(self.seed)
        
        queries = []
        sample = random.sample(products, min(num_queries, len(products)))
        
        for product in sample:
            desc = product.description.lower()
            
            # Simple paraphrasing: remove common filler words
            paraphrased = desc
            for word in ["casual", "stylish", "comfortable", "modern"]:
                paraphrased = paraphrased.replace(word, "").strip()
            
            # Only add if paraphrase is different enough
            if len(paraphrased) > 10 and paraphrased != desc:
                queries.append({
                    "id": f"paraphrase_{product.product_id}",
                    "type": "text",
                    "query_text": paraphrased,
                    "original_text": desc,
                    "expected_product_id": product.product_id,
                    "expected_in_top_k": 10
                })
        
        return queries
    
    def save_benchmark(self, benchmark: Dict, name: str = "benchmark") -> Path:
        """
        Save benchmark to disk.
        
        Args:
            benchmark: Benchmark dictionary
            name: Benchmark file name (without extension)
            
        Returns:
            Path to saved benchmark file
        """
        path = self.benchmark_dir / f"{name}.json"
        with open(path, "w") as f:
            json.dump(benchmark, f, indent=2)
        
        print(f"Saved benchmark with {len(benchmark['queries'])} queries to {path}")
        return path
    
    def load_benchmark(self, name: str = "benchmark") -> Optional[Dict]:
        """
        Load benchmark from disk.
        
        Args:
            name: Benchmark file name (without extension)
            
        Returns:
            Benchmark dictionary or None if not found
        """
        path = self.benchmark_dir / f"{name}.json"
        if path.exists():
            with open(path, "r") as f:
                return json.load(f)
        return None
