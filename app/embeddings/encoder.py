"""Embedding encoder wrapper with normalisation."""

import numpy as np
from typing import Optional, Union
from abc import ABC, abstractmethod


class EmbeddingStrategy(ABC):
    """Abstract base class for embedding backends."""
    
    @abstractmethod
    async def encode(self, text: str) -> np.ndarray:
        """Generate embedding for text.
        
        Args:
            text: Input text to embed.
            
        Returns:
            Raw embedding vector (not normalised).
        """
        pass


class OpenAIStrategy(EmbeddingStrategy):
    """OpenAI API embedding backend."""
    
    def __init__(self, model_name: str, dimension: int = 1536):
        self._model_name = model_name
        self._dimension = dimension
        self._client = None
    
    def _get_client(self):
        """Lazy-initialise OpenAI client."""
        if self._client is None:
            from openai import AsyncOpenAI
            self._client = AsyncOpenAI()
        return self._client
    
    async def encode(self, text: str) -> np.ndarray:
        """Generate embedding using OpenAI API.
        
        Args:
            text: Input text to embed.
            
        Returns:
            Raw embedding vector.
        """
        client = self._get_client()
        response = await client.embeddings.create(
            model=self._model_name,
            input=text
        )
        return np.array(response.data[0].embedding, dtype=np.float32)


class SentenceTransformerStrategy(EmbeddingStrategy):
    """Local sentence-transformers backend."""
    
    def __init__(self, model_name: str):
        self._model_name = model_name
        self._model = None
    
    def _get_model(self):
        """Lazy-initialise sentence transformer model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self._model_name)
        return self._model
    
    async def encode(self, text: str) -> np.ndarray:
        """Generate embedding using sentence-transformers.
        
        Args:
            text: Input text to embed.
            
        Returns:
            Raw embedding vector.
        """
        model = self._get_model()
        embedding = model.encode(text, convert_to_numpy=True)
        return embedding.astype(np.float32)


class Encoder:
    """Thin wrapper around embedding model with L2 normalisation.
    
    Supports both async (OpenAI API) and sync (sentence-transformers) backends
    via strategy pattern. All embeddings are L2-normalised before returning.
    
    Attributes:
        strategy: The embedding backend strategy.
        dimension: Expected embedding dimension.
    """
    
    def __init__(self, model_name: str, dimension: int = 1536, use_local: bool = False):
        """Initialise encoder with specified model.
        
        Args:
            model_name: Name of embedding model.
            dimension: Expected embedding dimension.
            use_local: If True, use sentence-transformers; otherwise OpenAI.
        """
        self._dimension = dimension
        self._model_name = model_name
        
        if use_local:
            self._strategy = SentenceTransformerStrategy(model_name)
        else:
            self._strategy = OpenAIStrategy(model_name, dimension)
    
    async def encode(self, text: str) -> np.ndarray:
        """Generate L2-normalised embedding for text.
        
        Args:
            text: Input text to embed.
            
        Returns:
            L2-normalised embedding vector (unit vector).
        """
        raw_embedding = await self._strategy.encode(text)
        return self._normalise(raw_embedding)
    
    def _normalise(self, vec: np.ndarray) -> np.ndarray:
        """L2-normalise a vector to unit length.
        
        Args:
            vec: Input vector.
            
        Returns:
            Normalised unit vector.
        """
        norm = np.linalg.norm(vec)
        if norm == 0:
            return vec
        return vec / norm
    
    @property
    def dimension(self) -> int:
        """Get expected embedding dimension."""
        return self._dimension
