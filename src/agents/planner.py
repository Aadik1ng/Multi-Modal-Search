"""
Query Planner agent using LLM to decompose and refine search queries.
"""

from typing import List, Dict, Optional

from src.providers.llm.base import BaseLLMClient
from src.ingestion.schemas import SearchPlan


PLANNER_SYSTEM_PROMPT = """You are a fashion search query planner. Your job is to analyze user queries
and create an optimal retrieval plan for finding relevant fashion products.

Given a user query (which may include text and/or an uploaded image), generate a retrieval plan.

Consider:
1. Refine the query into multiple search terms that capture different aspects
2. Weight text vs image search based on what information is available
3. Suggest relevant filters if the query implies specific categories/colors
4. Adjust top_k based on query specificity (broader queries need more candidates)

Output your plan as JSON with this exact structure:
{
    "refined_queries": ["list", "of", "refined", "search", "queries"],
    "modality_weights": {
        "text": 0.6,
        "image": 0.4
    },
    "top_k": 20,
    "filters": {
        "category": null,
        "color": null
    },
    "reasoning": "Brief explanation of your planning decisions"
}

Examples:
- "black midi dress for summer wedding" → high text weight, queries: ["black midi dress", "summer wedding dress", "elegant black dress"]
- [image uploaded] + "same but in red" → balanced weights, queries: ["red version", "similar style in red"]
- [image only] → high image weight, minimal text queries
"""


class QueryPlanner:
    """
    LLM-powered query planning agent.
    
    Analyzes user queries and generates retrieval plans with:
    - Refined/expanded text queries
    - Modality weights (text vs image)
    - Metadata filters
    - Top-k settings
    """
    
    def __init__(self, llm_client: BaseLLMClient):
        """
        Initialize planner with LLM client.
        
        Args:
            llm_client: LLM client for query planning
        """
        self.llm = llm_client
    
    async def plan(
        self,
        user_query: str,
        has_image: bool = False,
        image_description: Optional[str] = None,
        chat_history: Optional[List[Dict]] = None
    ) -> SearchPlan:
        """
        Generate a retrieval plan for the user query.
        
        Args:
            user_query: User's text input
            has_image: Whether an image was uploaded
            image_description: Optional description of uploaded image
            chat_history: Previous conversation context
            
        Returns:
            SearchPlan with refined queries and weights
        """
        # Build context message
        context_parts = [f"User query: {user_query}"]
        
        if has_image:
            context_parts.append("User has uploaded an image.")
            if image_description:
                context_parts.append(f"Image appears to show: {image_description}")
        
        if chat_history:
            history_summary = self._summarize_history(chat_history[-3:])  # Last 3 turns
            context_parts.append(f"Previous context: {history_summary}")
        
        context = "\n".join(context_parts)
        
        messages = [
            {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
            {"role": "user", "content": context}
        ]
        
        # Define expected schema
        schema = {
            "type": "object",
            "properties": {
                "refined_queries": {"type": "array", "items": {"type": "string"}},
                "modality_weights": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "number"},
                        "image": {"type": "number"}
                    }
                },
                "top_k": {"type": "integer"},
                "filters": {"type": "object"},
                "reasoning": {"type": "string"}
            },
            "required": ["refined_queries", "modality_weights", "top_k"]
        }
        
        try:
            result = await self.llm.generate_structured(messages, schema, temperature=0.3)
            
            return SearchPlan(
                refined_queries=result.get("refined_queries", [user_query]),
                modality_weights=result.get("modality_weights", {"text": 0.5, "image": 0.5}),
                top_k=result.get("top_k", 20),
                filters=result.get("filters", {})
            )
        except Exception as e:
            # Fallback to simple plan
            print(f"Planning failed, using fallback: {e}")
            return self._fallback_plan(user_query, has_image)
    
    def _fallback_plan(self, user_query: str, has_image: bool) -> SearchPlan:
        """Generate a simple fallback plan if LLM fails."""
        if has_image and not user_query:
            # Image-only search
            return SearchPlan(
                refined_queries=[],
                modality_weights={"text": 0.0, "image": 1.0},
                top_k=20,
                filters={}
            )
        elif has_image:
            # Text + Image
            return SearchPlan(
                refined_queries=[user_query],
                modality_weights={"text": 0.5, "image": 0.5},
                top_k=20,
                filters={}
            )
        else:
            # Text-only
            return SearchPlan(
                refined_queries=[user_query],
                modality_weights={"text": 1.0, "image": 0.0},
                top_k=20,
                filters={}
            )
    
    def _summarize_history(self, history: List[Dict]) -> str:
        """Summarize chat history for context."""
        parts = []
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")[:100]  # Truncate
            parts.append(f"{role}: {content}")
        return " | ".join(parts)
