"""
LiteLLM client implementation supporting Groq, OpenAI, Anthropic, and more.
Default configuration uses Groq for fast inference.
"""

import json
import litellm
from typing import List, Dict, Any, Optional

from .base import BaseLLMClient
from src.config.settings import settings


class LiteLLMClient(BaseLLMClient):
    """
    LiteLLM client supporting multiple LLM providers.
    
    Uses LiteLLM as a unified interface to call different LLM providers
    with the same API. Default is Groq for fast inference.
    """
    
    def __init__(self):
        """Initialize LiteLLM client with API keys from settings."""
        # Set API keys based on provider
        if settings.llm_provider == "groq":
            litellm.api_key = settings.groq_api_key
        elif settings.llm_provider == "openai":
            litellm.api_key = settings.openai_api_key
        elif settings.llm_provider == "anthropic":
            litellm.api_key = settings.anthropic_api_key
            
        self.model = settings.llm_model
        
        # Enable verbose logging in debug mode
        if settings.debug:
            litellm.set_verbose = True
    
    async def generate(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.7,
        max_tokens: int = 1024,
        response_format: Optional[Dict] = None
    ) -> str:
        """
        Generate a text response using LiteLLM.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
            response_format: Optional format specification
            
        Returns:
            Generated text response
        """
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        
        if response_format:
            kwargs["response_format"] = response_format
        
        response = await litellm.acompletion(**kwargs)
        return response.choices[0].message.content
    
    async def generate_structured(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
        temperature: float = 0.3
    ) -> Dict[str, Any]:
        """
        Generate a structured JSON response.
        
        Uses JSON mode with schema guidance in the system prompt.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            schema: JSON schema for the expected response  
            temperature: Sampling temperature (lower for structured output)
            
        Returns:
            Parsed JSON response as a dictionary
        """
        # Add schema guidance to system message
        schema_instruction = f"\n\nRespond with valid JSON matching this schema:\n{json.dumps(schema, indent=2)}"
        
        enhanced_messages = messages.copy()
        if enhanced_messages and enhanced_messages[0]["role"] == "system":
            enhanced_messages[0]["content"] += schema_instruction
        else:
            enhanced_messages.insert(0, {
                "role": "system",
                "content": f"You are a helpful assistant. {schema_instruction}"
            })
        
        response = await litellm.acompletion(
            model=self.model,
            messages=enhanced_messages,
            temperature=temperature,
            max_tokens=1024,
            response_format={"type": "json_object"}
        )
        
        content = response.choices[0].message.content
        return json.loads(content)
