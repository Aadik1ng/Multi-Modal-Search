"""
Abstract base class for Embedding providers.
Implement this interface to add new embedding models.
"""

from abc import ABC, abstractmethod
from typing import List, Union
import numpy as np


class BaseEmbedder(ABC):
    """Abstract base class for embedding providers."""
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        pass
    
    @abstractmethod
    async def embed_text(self, text: str) -> np.ndarray:
        """
        Generate embedding for a single text.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector as numpy array
        """
        pass
    
    @abstractmethod
    async def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple texts.
        
        Args:
            texts: List of input texts
            
        Returns:
            List of embedding vectors
        """
        pass
    
    @abstractmethod
    async def embed_image(self, image: Union[str, bytes]) -> np.ndarray:
        """
        Generate embedding for a single image.
        
        Args:
            image: Image URL, file path, or bytes
            
        Returns:
            Embedding vector as numpy array
        """
        pass
    
    @abstractmethod
    async def embed_images(self, images: List[Union[str, bytes]]) -> List[np.ndarray]:
        """
        Generate embeddings for multiple images.
        
        Args:
            images: List of image URLs, file paths, or bytes
            
        Returns:
            List of embedding vectors
        """
        pass
