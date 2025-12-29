"""
Abstract base class for LLM providers.
Implement this interface to add new LLM providers.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseLLMClient(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: Optional[Dict] = None
    ) -> str:
        """
        Generate a text response from the LLM.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
            response_format: Optional format specification (e.g., JSON mode)
            
        Returns:
            Generated text response
        """
        pass
    
    @abstractmethod
    async def generate_structured(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
        temperature: float = 0.3
    ) -> Dict[str, Any]:
        """
        Generate a structured JSON response matching the schema.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            schema: JSON schema for the expected response
            temperature: Sampling temperature (lower for structured output)
            
        Returns:
            Parsed JSON response as a dictionary
        """
        pass
