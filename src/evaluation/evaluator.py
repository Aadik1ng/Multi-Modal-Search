"""
Evaluator for running benchmarks and computing metrics.
"""

import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime
from tqdm import tqdm

from src.config.settings import settings
from src.providers import get_vector_db, get_nosql_db, get_embedder
from src.agents import QueryPlanner, MultimodalRetriever
from src.providers.llm.litellm_client import LiteLLMClient
from src.ingestion.schemas import SearchPlan


class Evaluator:
    """
    Run evaluation benchmarks and compute search quality metrics.
    
    Metrics computed:
    - Recall@K: Fraction of queries where expected product is in top K
    - MRR (Mean Reciprocal Rank): Average of 1/rank of expected product
    - Hit Rate: Fraction of queries that returned any results
    """
    
    def __init__(self):
        """Initialize evaluator with providers."""
        self.vectordb = get_vector_db()
        self.nosql = get_nosql_db()
        self.embedder = get_embedder()
        self.llm = LiteLLMClient()
        
        self.planner = QueryPlanner(self.llm)
        self.retriever = MultimodalRetriever(self.vectordb, self.embedder, self.nosql)
        
        self.results_dir = Path(settings.data_dir) / "eval_results"
        self.results_dir.mkdir(parents=True, exist_ok=True)
    
    async def evaluate(
        self,
        benchmark: Dict,
        use_agent: bool = True
    ) -> Dict[str, Any]:
        """
        Run evaluation on a benchmark.
        
        Args:
            benchmark: Benchmark dictionary with queries
            use_agent: If True, use the full agent pipeline. If False, use direct search.
            
        Returns:
            Evaluation results with metrics and per-query details
        """
        queries = benchmark.get("queries", [])
        
        if not queries:
            return {"error": "No queries in benchmark"}
        
        results = {
            "benchmark_version": benchmark.get("version", "unknown"),
            "timestamp": datetime.now().isoformat(),
            "use_agent": use_agent,
            "total_queries": len(queries),
            "metrics": {},
            "per_query": []
        }
        
        # Separate by type
        text_queries = [q for q in queries if q["type"] == "text"]
        image_queries = [q for q in queries if q["type"] == "image"]
        combined_queries = [q for q in queries if q["type"] == "combined"]
        
        # Evaluate each type
        if text_queries:
            text_metrics = await self._evaluate_queries(text_queries, "text", use_agent)
            results["metrics"]["text"] = text_metrics
        
        if image_queries:
            image_metrics = await self._evaluate_queries(image_queries, "image", use_agent)
            results["metrics"]["image"] = image_metrics
        
        if combined_queries:
            combined_metrics = await self._evaluate_queries(combined_queries, "combined", use_agent)
            results["metrics"]["combined"] = combined_metrics
        
        # Compute overall metrics
        all_recalls = []
        all_mrrs = []
        
        for query_type in ["text", "image", "combined"]:
            if query_type in results["metrics"]:
                all_recalls.append(results["metrics"][query_type]["recall_at_10"])
                all_mrrs.append(results["metrics"][query_type]["mrr"])
        
        if all_recalls:
            results["metrics"]["overall"] = {
                "recall_at_10": sum(all_recalls) / len(all_recalls),
                "mrr": sum(all_mrrs) / len(all_mrrs)
            }
        
        return results
    
    async def _evaluate_queries(
        self,
        queries: List[Dict],
        query_type: str,
        use_agent: bool
    ) -> Dict[str, float]:
        """Evaluate a set of queries and compute metrics."""
        hits_at_10 = 0
        reciprocal_ranks = []
        
        for query in tqdm(queries, desc=f"Evaluating {query_type} queries"):
            try:
                # Get search results
                results = await self._run_query(query, use_agent)
                
                # Find position of expected product
                expected_id = query["expected_product_id"]
                expected_k = query.get("expected_in_top_k", 10)
                
                result_ids = [r.product_id for r in results]
                
                if expected_id in result_ids:
                    rank = result_ids.index(expected_id) + 1
                    reciprocal_ranks.append(1.0 / rank)
                    
                    if rank <= expected_k:
                        hits_at_10 += 1
                else:
                    reciprocal_ranks.append(0.0)
                    
            except Exception as e:
                print(f"Error evaluating query {query.get('id')}: {e}")
                reciprocal_ranks.append(0.0)
        
        n = len(queries)
        return {
            "total_queries": n,
            "recall_at_10": hits_at_10 / n if n > 0 else 0,
            "mrr": sum(reciprocal_ranks) / n if n > 0 else 0,
            "hit_rate": len([r for r in reciprocal_ranks if r > 0]) / n if n > 0 else 0
        }
    
    async def _run_query(self, query: Dict, use_agent: bool):
        """Execute a single benchmark query."""
        query_type = query["type"]
        
        if use_agent:
            # Use full agent pipeline
            plan = await self.planner.plan(
                user_query=query.get("query_text", ""),
                has_image=query_type in ["image", "combined"]
            )
        else:
            # Use simple plan for direct search
            if query_type == "text":
                plan = SearchPlan(
                    refined_queries=[query["query_text"]],
                    modality_weights={"text": 1.0, "image": 0.0},
                    top_k=20
                )
            elif query_type == "image":
                plan = SearchPlan(
                    refined_queries=[],
                    modality_weights={"text": 0.0, "image": 1.0},
                    top_k=20
                )
            else:  # combined
                plan = SearchPlan(
                    refined_queries=[query.get("query_text", "")],
                    modality_weights={"text": 0.5, "image": 0.5},
                    top_k=20
                )
        
        # Get image bytes if needed
        image_bytes = None
        if query_type in ["image", "combined"] and query.get("query_image_url"):
            image_url = query["query_image_url"]
            
            if image_url.startswith("/images/"):
                # Local path - read from disk
                local_path = Path(settings.data_dir) / image_url.lstrip("/")
                if local_path.exists():
                    with open(local_path, "rb") as f:
                        image_bytes = f.read()
            elif image_url.startswith("http"):
                # Remote URL - fetch via HTTP
                import httpx
                async with httpx.AsyncClient() as client:
                    response = await client.get(image_url)
                    if response.status_code == 200:
                        image_bytes = response.content
        
        # Execute retrieval
        results = await self.retriever.retrieve(
            plan=plan,
            query_text=query.get("query_text"),
            query_image=image_bytes
        )
        
        return results
    
    def save_results(self, results: Dict, name: str = "eval_results") -> Path:
        """Save evaluation results to disk."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = self.results_dir / f"{name}_{timestamp}.json"
        
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        
        print(f"Saved evaluation results to {path}")
        return path
    
    def compare_results(
        self,
        baseline: Dict,
        current: Dict
    ) -> Dict[str, Any]:
        """
        Compare current results to a baseline for regression detection.
        
        Returns comparison with deltas and regression flags.
        """
        comparison = {
            "baseline_timestamp": baseline.get("timestamp"),
            "current_timestamp": current.get("timestamp"),
            "regressions": [],
            "improvements": [],
            "deltas": {}
        }
        
        # Compare each metric
        for query_type in ["text", "image", "combined", "overall"]:
            if query_type in baseline.get("metrics", {}) and query_type in current.get("metrics", {}):
                base_metrics = baseline["metrics"][query_type]
                curr_metrics = current["metrics"][query_type]
                
                for metric in ["recall_at_10", "mrr"]:
                    if metric in base_metrics and metric in curr_metrics:
                        delta = curr_metrics[metric] - base_metrics[metric]
                        key = f"{query_type}_{metric}"
                        comparison["deltas"][key] = {
                            "baseline": base_metrics[metric],
                            "current": curr_metrics[metric],
                            "delta": delta,
                            "delta_percent": (delta / base_metrics[metric] * 100) if base_metrics[metric] > 0 else 0
                        }
                        
                        # Flag significant changes (>5% regression)
                        if delta < -0.05:
                            comparison["regressions"].append(key)
                        elif delta > 0.05:
                            comparison["improvements"].append(key)
        
        comparison["has_regressions"] = len(comparison["regressions"]) > 0
        
        return comparison
