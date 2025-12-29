#!/usr/bin/env python3
"""
Data ingestion script.
Downloads Fashion200k dataset, samples products, and indexes them.

Usage:
    python scripts/ingest.py [--sample-size N] [--force]
"""

import asyncio
import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import settings
from src.ingestion import Fashion200kLoader, ProductIndexer
from src.providers import get_vector_db, get_nosql_db, get_embedder


async def main(sample_size: int = None, force: bool = False):
    """Run the ingestion pipeline."""
    print("=" * 60)
    print("Fashion200k Data Ingestion Pipeline")
    print("=" * 60)
    
    # Initialize loader
    loader = Fashion200kLoader(sample_size=sample_size)
    
    # Check for cached data
    products = None
    if not force:
        products = loader.load_from_cache()
        if products:
            print(f"Loaded {len(products)} products from cache")
    
    # Load and sample if needed
    if products is None:
        print("\nLoading dataset from HuggingFace...")
        products = loader.load_and_sample()
    
    print(f"\nTotal products to index: {len(products)}")
    
    # Initialize providers
    print("\nInitializing providers...")
    nosql = get_nosql_db()
    vectordb = get_vector_db()
    embedder = get_embedder()
    
    # Create indexer
    indexer = ProductIndexer(nosql, vectordb, embedder)
    
    # Drop existing data if force
    if force:
        print("\nClearing existing data...")
        try:
            await nosql.drop_collection()
        except Exception as e:
            print(f"Warning: Could not drop collection: {e}")
    
    # Create indexes
    await nosql.create_indexes()
    
    # Index products
    print("\nIndexing products...")
    await indexer.index_products(products)
    
    # Get stats
    stats = await indexer.get_stats()
    
    print("\n" + "=" * 60)
    print("Ingestion Complete!")
    print("=" * 60)
    print(f"Products in MongoDB: {stats['nosql_products']}")
    print(f"Text embeddings collection: {stats['text_collection']}")
    print(f"Image embeddings collection: {stats['image_collection']}")
    
    # Disconnect
    await nosql.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest Fashion200k data")
    parser.add_argument(
        "--sample-size", "-n",
        type=int,
        default=None,
        help=f"Number of products to sample (default: {settings.dataset_sample_size})"
    )
    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="Force re-ingestion (clears existing data)"
    )
    
    args = parser.parse_args()
    
    asyncio.run(main(sample_size=args.sample_size, force=args.force))
