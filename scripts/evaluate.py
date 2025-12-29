#!/usr/bin/env python3
"""
Evaluation script.
Builds benchmarks and runs evaluation for regression testing.

Usage:
    python scripts/evaluate.py [--build] [--run] [--compare BASELINE]
"""

import asyncio
import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import settings
from src.ingestion import Fashion200kLoader
from src.evaluation import BenchmarkBuilder, Evaluator


async def build_benchmark():
    """Build evaluation benchmark from products."""
    print("Building evaluation benchmark...")
    
    # Load products
    loader = Fashion200kLoader()
    products = loader.load_from_cache()
    
    if not products:
        print("Error: No products found. Run ingestion first.")
        return None
    
    # Build benchmark (small for quick testing)
    builder = BenchmarkBuilder()
    benchmark = builder.build_from_products(
        products,
        num_text_queries=5,      # Reduced from 100
        num_image_queries=3,     # Reduced from 50
        num_combined_queries=2   # Reduced from 30
    )
    
    # Skip paraphrased queries for quick eval
    # paraphrased = builder.build_paraphrased_queries(products, num_queries=50)
    # benchmark["queries"].extend(paraphrased)
    
    # Save benchmark
    path = builder.save_benchmark(benchmark, "main_benchmark")
    
    print(f"\nBenchmark created with {len(benchmark['queries'])} queries")
    print(f"- Text queries: {len([q for q in benchmark['queries'] if q['type'] == 'text'])}")
    print(f"- Image queries: {len([q for q in benchmark['queries'] if q['type'] == 'image'])}")
    print(f"- Combined queries: {len([q for q in benchmark['queries'] if q['type'] == 'combined'])}")
    
    return path


async def run_evaluation(use_agent: bool = True):
    """Run evaluation on the benchmark."""
    print("Running evaluation...")
    
    # Load benchmark
    builder = BenchmarkBuilder()
    benchmark = builder.load_benchmark("main_benchmark")
    
    if not benchmark:
        print("Error: No benchmark found. Run with --build first.")
        return None
    
    # Run evaluation
    evaluator = Evaluator()
    results = await evaluator.evaluate(benchmark, use_agent=use_agent)
    
    # Print results
    print("\n" + "=" * 60)
    print("Evaluation Results")
    print("=" * 60)
    
    for query_type, metrics in results.get("metrics", {}).items():
        print(f"\n{query_type.upper()}:")
        print(f"  Recall@10: {metrics.get('recall_at_10', 0):.2%}")
        print(f"  MRR:       {metrics.get('mrr', 0):.3f}")
        print(f"  Hit Rate:  {metrics.get('hit_rate', 0):.2%}")
    
    # Save results
    path = evaluator.save_results(results)
    
    return results


async def compare_to_baseline(baseline_path: str):
    """Compare current results to a baseline."""
    print(f"Comparing to baseline: {baseline_path}")
    
    # Load baseline
    with open(baseline_path, "r") as f:
        baseline = json.load(f)
    
    # Run current evaluation
    current = await run_evaluation()
    
    if not current:
        return
    
    # Compare
    evaluator = Evaluator()
    comparison = evaluator.compare_results(baseline, current)
    
    print("\n" + "=" * 60)
    print("Regression Analysis")
    print("=" * 60)
    
    if comparison["has_regressions"]:
        print("\n⚠️  REGRESSIONS DETECTED:")
        for reg in comparison["regressions"]:
            delta = comparison["deltas"][reg]
            print(f"  - {reg}: {delta['baseline']:.2%} → {delta['current']:.2%} ({delta['delta_percent']:+.1f}%)")
    else:
        print("\n✅ No regressions detected")
    
    if comparison["improvements"]:
        print("\n📈 Improvements:")
        for imp in comparison["improvements"]:
            delta = comparison["deltas"][imp]
            print(f"  - {imp}: {delta['baseline']:.2%} → {delta['current']:.2%} ({delta['delta_percent']:+.1f}%)")


async def main():
    parser = argparse.ArgumentParser(description="Run evaluation benchmarks")
    parser.add_argument(
        "--build", "-b",
        action="store_true",
        help="Build evaluation benchmark from products"
    )
    parser.add_argument(
        "--run", "-r",
        action="store_true",
        help="Run evaluation on benchmark"
    )
    parser.add_argument(
        "--no-agent",
        action="store_true",
        help="Run evaluation without agent (direct search)"
    )
    parser.add_argument(
        "--compare", "-c",
        type=str,
        default=None,
        help="Compare to baseline results file"
    )
    
    args = parser.parse_args()
    
    # Default to build + run if no flags
    if not any([args.build, args.run, args.compare]):
        args.build = True
        args.run = True
    
    if args.build:
        await build_benchmark()
    
    if args.run:
        await run_evaluation(use_agent=not args.no_agent)
    
    if args.compare:
        await compare_to_baseline(args.compare)


if __name__ == "__main__":
    asyncio.run(main())
