"""
Fashion200k dataset loader with stratified sampling.
Downloads from HuggingFace and samples a configurable subset.
"""

import random
from typing import List, Dict, Any, Optional
from pathlib import Path
import json

from tqdm import tqdm

from src.config.settings import settings
from .schemas import Product


class Fashion200kLoader:
    """
    Load and sample Fashion200k dataset from HuggingFace.
    
    Supports stratified sampling to ensure variety in the sampled subset.
    """
    
    def __init__(self, sample_size: Optional[int] = None, seed: int = 42):
        """
        Initialize loader.
        
        Args:
            sample_size: Number of products to sample (default from settings)
            seed: Random seed for reproducible sampling
        """
        self.sample_size = sample_size or settings.dataset_sample_size
        self.seed = seed
        self.data_dir = Path(settings.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def load_and_sample(self) -> List[Product]:
        """
        Load dataset from HuggingFace and sample subset.
        
        Returns:
            List of Product objects
        """
        from datasets import load_dataset
        
        print(f"Loading Fashion200k dataset from HuggingFace (streaming mode)...")
        try:
            # The dataset 'Marqo/fashion200k' uses split='data'
            dataset = load_dataset("Marqo/fashion200k", split="data", streaming=True)
        except Exception:
            # Fallback for other versions or splits
            dataset = load_dataset("Marqo/fashion200k", split="train", streaming=True)
        
        print(f"Sampling {self.sample_size} products...")
        print(f"Sampling {self.sample_size} products with stratification...")
        
        # Stratified sampling by category for variety
        products = self._stratified_sample(dataset)
        
        # Save sampled products for reproducibility
        self._save_sample(products)
        
        return products
    
    def load_from_cache(self) -> Optional[List[Product]]:
        """
        Load previously sampled products from cache.
        
        Returns:
            List of Products if cache exists, None otherwise
        """
        cache_path = self.data_dir / "processed" / "sampled_products.json"
        if cache_path.exists():
            print(f"Loading cached products from {cache_path}")
            with open(cache_path, "r") as f:
                data = json.load(f)
            return [Product(**p) for p in data]
        return None
    
    def _stratified_sample(self, dataset) -> List[Product]:
        """
        Perform sampling from a streaming dataset.
        
        For streaming, we take a larger pool of candidates
        and then create the final sample for variety.
        """
        random.seed(self.seed)
        
        # Collect candidates from stream
        # Cap at reasonable size to avoid OOM (images are large in memory)
        # For large sample sizes, we use the sample_size directly with some buffer
        max_candidates = min(self.sample_size * 2, 10000)
        if self.sample_size > 5000:
            # For large requests, just take what we need + small buffer
            max_candidates = min(self.sample_size + 1000, 50000)
        
        print(f"Collecting candidate pool from stream (up to {max_candidates} items)...")
        candidate_pool = []
        for idx, item in enumerate(dataset):
            # Only keep metadata, save image immediately to avoid OOM
            product = self._parse_item(item, idx)
            if product and product.description:  # Only keep items with descriptions
                candidate_pool.append(product)
            if len(candidate_pool) >= max_candidates:
                break
        
        # Group candidates by category (candidate_pool now contains Product objects)
        category_map: Dict[str, List[Product]] = {}
        for product in candidate_pool:
            category = product.category or "Unknown"
            if category not in category_map:
                category_map[category] = []
            category_map[category].append(product)
        
        # Calculate target per category
        total_candidates = len(candidate_pool)
        samples_per_category = {}
        for category, items in category_map.items():
            proportion = len(items) / total_candidates
            samples_per_category[category] = max(1, int(self.sample_size * proportion))
        
        # Sample from each category
        final_selections: List[Product] = []
        for category, items in category_map.items():
            n_samples = min(samples_per_category[category], len(items))
            final_selections.extend(random.sample(items, n_samples))
        
        # Trim to exact sample size
        if len(final_selections) > self.sample_size:
            final_selections = random.sample(final_selections, self.sample_size)
        
        print(f"Sampled {len(final_selections)} products across {len(category_map)} categories")
        return final_selections
    
    def _parse_item(self, item: Dict[str, Any], idx: int) -> Optional[Product]:
        """Parse a dataset item into a Product."""
        try:
            # Handle image - save PIL images to disk
            image_url = ""
            product_id = item.get("item_ID", f"fashion_{idx}")
            
            if "image" in item:
                img = item["image"]
                if isinstance(img, str):
                    image_url = img
                elif hasattr(img, "save"):
                    # This is a PIL Image - save it to disk
                    images_dir = self.data_dir / "images"
                    images_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Save image with product_id as filename
                    safe_id = product_id.replace("/", "_").replace("\\", "_")
                    image_path = images_dir / f"{safe_id}.jpg"
                    img.save(image_path, "JPEG", quality=85)
                    
                    # URL will be served by FastAPI
                    image_url = f"/images/{safe_id}.jpg"
            
            # Marqo/fashion200k uses: text, category1, category2, category3, item_ID
            description = item.get("text", "") or item.get("productDisplayName", "") or item.get("name", "")
            
            # Extract color from description if not directly available
            color = item.get("baseColour", "")
            if not color and description:
                # Simple color extraction from description
                colors = ["red", "blue", "green", "black", "white", "pink", "yellow", "orange", "purple", "brown", "grey", "gray", "navy", "beige"]
                desc_lower = description.lower()
                for c in colors:
                    if c in desc_lower:
                        color = c
                        break
            
            return Product(
                product_id=product_id,
                description=description,
                image_url=image_url,
                category=item.get("category1", "") or item.get("masterCategory", ""),
                subcategory=item.get("category2", "") or item.get("subCategory", ""),
                article_type=item.get("category3", "") or item.get("articleType", ""),
                color=color,
                gender=item.get("gender", ""),
                season=item.get("season", ""),
                usage=item.get("usage", "")
            )
        except Exception as e:
            print(f"Error parsing item {idx}: {e}")
            return None
    
    def _save_sample(self, products: List[Product]) -> None:
        """Save sampled products to disk for reproducibility."""
        cache_dir = self.data_dir / "processed"
        cache_dir.mkdir(parents=True, exist_ok=True)
        
        cache_path = cache_dir / "sampled_products.json"
        with open(cache_path, "w") as f:
            json.dump([p.to_dict() for p in products], f, indent=2)
        
        print(f"Saved {len(products)} products to {cache_path}")
