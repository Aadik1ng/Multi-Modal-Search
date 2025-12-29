"""
CLIP embedder for multimodal (text + image) embeddings.
Uses OpenAI's CLIP model via sentence-transformers for unified text/image embeddings.
"""

from typing import List, Union
import numpy as np
from PIL import Image
import httpx
from io import BytesIO
import asyncio
from functools import partial

from .base import BaseEmbedder
from src.config.settings import settings


class CLIPEmbedder(BaseEmbedder):
    """
    CLIP embedder for multimodal embeddings.
    
    Uses sentence-transformers with CLIP model to generate embeddings
    for both text and images in the same vector space.
    """
    
    def __init__(self):
        """Initialize CLIP model."""
        self._model = None
        self._processor = None
        self._dimension = settings.embedding_dimension
    
    @property
    def dimension(self) -> int:
        """Return the embedding dimension."""
        return self._dimension
    
    def _load_model(self):
        """Lazy load the CLIP model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            # Use CLIP model - works for both text and images
            self._model = SentenceTransformer('clip-ViT-B-32')
            self._dimension = self._model.get_sentence_embedding_dimension()
    
    async def embed_text(self, text: str) -> np.ndarray:
        """Generate embedding for a single text."""
        self._load_model()
        
        # Run in thread pool to avoid blocking
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            partial(self._model.encode, text, convert_to_numpy=True)
        )
        return embedding
    
    async def embed_texts(self, texts: List[str]) -> List[np.ndarray]:
        """Generate embeddings for multiple texts."""
        self._load_model()
        
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            partial(self._model.encode, texts, convert_to_numpy=True, batch_size=32)
        )
        return list(embeddings)
    
    async def embed_image(self, image: Union[str, bytes]) -> np.ndarray:
        """Generate embedding for a single image."""
        pil_image = await self._load_image(image)
        
        self._load_model()
        loop = asyncio.get_event_loop()
        embedding = await loop.run_in_executor(
            None,
            partial(self._model.encode, pil_image, convert_to_numpy=True)
        )
        return embedding
    
    async def embed_images(self, images: List[Union[str, bytes]]) -> List[np.ndarray]:
        """Generate embeddings for multiple images."""
        pil_images = await asyncio.gather(*[self._load_image(img) for img in images])
        
        self._load_model()
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            partial(self._model.encode, pil_images, convert_to_numpy=True, batch_size=32)
        )
        return list(embeddings)
    
    async def _load_image(self, image: Union[str, bytes]) -> Image.Image:
        """Load image from URL, file path, or bytes."""
        if isinstance(image, bytes):
            return Image.open(BytesIO(image)).convert("RGB")
        
        if image.startswith(("http://", "https://")):
            async with httpx.AsyncClient() as client:
                response = await client.get(image, follow_redirects=True)
                response.raise_for_status()
                return Image.open(BytesIO(response.content)).convert("RGB")
        
        # Assume file path
        return Image.open(image).convert("RGB")
