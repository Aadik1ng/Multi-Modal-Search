"""
Responder agent for generating natural language answers from search results.
"""

from typing import List, Dict, Optional

from src.providers.llm.base import BaseLLMClient
from src.ingestion.schemas import ProductResult


RESPONDER_SYSTEM_PROMPT = """You are a helpful fashion assistant providing search results to users.
Your job is to summarize the search results in a natural, conversational way.

Guidelines:
1. Be concise but informative (2-4 sentences)
2. Highlight key features of the top results (colors, styles, categories)
3. Mention variety if results show different options
4. If results seem limited or off-topic, acknowledge it
5. Use a friendly, helpful tone like a personal stylist

Do NOT:
- List every single result
- Use bullet points or numbered lists
- Be overly formal or robotic
- Make up information not in the results
"""


class Responder:
    """
    Answer generator using LLM to create natural language responses.
    
    Takes search results and generates a Perplexity-style summary
    that highlights the key findings.
    """
    
    def __init__(self, llm_client: BaseLLMClient):
        """
        Initialize responder with LLM client.
        
        Args:
            llm_client: LLM client for response generation
        """
        self.llm = llm_client
    
    async def respond(
        self,
        user_query: str,
        results: List[ProductResult],
        has_image: bool = False
    ) -> str:
        """
        Generate a natural language response summarizing search results.
        
        Args:
            user_query: Original user query
            results: Search results to summarize
            has_image: Whether the user uploaded an image
            
        Returns:
            Natural language summary of results
        """
        if not results:
            return self._no_results_message(user_query)
        
        # Format results for LLM
        results_summary = self._format_results(results[:5])
        
        # Build prompt
        query_context = f"User searched for: {user_query}" if user_query else ""
        if has_image:
            query_context += " (with an uploaded image)"
        
        user_message = f"""{query_context}

Found {len(results)} relevant products. Top results:
{results_summary}

Provide a brief, natural summary of what was found."""

        messages = [
            {"role": "system", "content": RESPONDER_SYSTEM_PROMPT},
            {"role": "user", "content": user_message}
        ]
        
        try:
            response = await self.llm.generate(
                messages,
                temperature=0.7,
                max_tokens=200
            )
            return response.strip()
        except Exception as e:
            print(f"Response generation failed: {e}")
            return self._fallback_response(results)
    
    def _format_results(self, results: List[ProductResult]) -> str:
        """Format results for the LLM prompt."""
        lines = []
        for i, r in enumerate(results, 1):
            parts = [f"{i}. {r.description}"]
            if r.category:
                parts.append(f"Category: {r.category}")
            if r.color:
                parts.append(f"Color: {r.color}")
            parts.append(f"Score: {r.score:.2f}")
            lines.append(" | ".join(parts))
        return "\n".join(lines)
    
    def _no_results_message(self, query: str) -> str:
        """Generate message when no results found."""
        query_part = f' for "{query}"' if query else ""
        return f"I couldn't find any products matching your search{query_part}. Try broadening your search terms or uploading a different image."
    
    def _fallback_response(self, results: List[ProductResult]) -> str:
        """Generate a simple fallback response."""
        if len(results) == 1:
            return f"I found a matching product: {results[0].description}."
        
        categories = set(r.category for r in results[:5] if r.category)
        colors = set(r.color for r in results[:5] if r.color)
        
        parts = [f"I found {len(results)} products that match your search."]
        if categories:
            parts.append(f"Categories include: {', '.join(categories)}.")
        if colors:
            parts.append(f"Available colors: {', '.join(colors)}.")
        
        return " ".join(parts)
