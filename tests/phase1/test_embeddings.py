"""Phase 1 tests for embedding encoder."""

import pytest
import numpy as np
from unittest.mock import MagicMock, patch

from app.embeddings.encoder import Encoder, OpenAIStrategy, SentenceTransformerStrategy


class TestEncoder:
    """Tests for the main Encoder class."""
    
    def test_encoder_initialises_with_openai_strategy(self):
        """Encoder should use OpenAI strategy by default."""
        encoder = Encoder(model_name="text-embedding-3-small", dimension=1536, use_local=False)
        assert isinstance(encoder._strategy, OpenAIStrategy)
        assert encoder.dimension == 1536
    
    def test_encoder_initialises_with_local_strategy(self):
        """Encoder should use local strategy when use_local=True."""
        encoder = Encoder(model_name="all-MiniLM-L6-v2", dimension=384, use_local=True)
        assert isinstance(encoder._strategy, SentenceTransformerStrategy)
        assert encoder.dimension == 384
    
    @pytest.mark.asyncio
    async def test_encode_returns_normalised_vector(self, sample_embedding: np.ndarray):
        """Encode should return L2-normalised vector."""
        # Mock the strategy to return a known vector
        mock_strategy = AsyncMock()
        mock_vector = np.array([3.0, 4.0], dtype=np.float32)  # norm = 5
        mock_strategy.encode = AsyncMock(return_value=mock_vector)
        
        encoder = Encoder(model_name="test", dimension=2, use_local=False)
        encoder._strategy = mock_strategy
        
        result = await encoder.encode("test")
        
        # Check normalisation: [3/5, 4/5] = [0.6, 0.8]
        expected = np.array([0.6, 0.8], dtype=np.float32)
        np.testing.assert_array_almost_equal(result, expected, decimal=5)
    
    @pytest.mark.asyncio
    async def test_encode_output_is_unit_vector(self):
        """Encoded output should have L2 norm ≈ 1.0."""
        # Create encoder with mock
        mock_strategy = AsyncMock()
        mock_vector = np.random.rand(128).astype(np.float32) * 10  # Random large vector
        mock_strategy.encode = AsyncMock(return_value=mock_vector)
        
        encoder = Encoder(model_name="test", dimension=128, use_local=False)
        encoder._strategy = mock_strategy
        
        result = await encoder.encode("test")
        norm = np.linalg.norm(result)
        
        assert abs(norm - 1.0) < 1e-5
    
    @pytest.mark.asyncio
    async def test_identical_inputs_produce_identical_outputs(self):
        """Same input should produce same embedding (deterministic)."""
        mock_strategy = AsyncMock()
        mock_vector = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        mock_strategy.encode = AsyncMock(return_value=mock_vector)
        
        encoder = Encoder(model_name="test", dimension=3, use_local=False)
        encoder._strategy = mock_strategy
        
        result1 = await encoder.encode("same text")
        result2 = await encoder.encode("same text")
        
        np.testing.assert_array_equal(result1, result2)
    
    @pytest.mark.asyncio
    async def test_zero_norm_vector_handled(self):
        """Encoder should handle zero-norm vectors gracefully."""
        mock_strategy = AsyncMock()
        zero_vector = np.zeros(3, dtype=np.float32)
        mock_strategy.encode = AsyncMock(return_value=zero_vector)
        
        encoder = Encoder(model_name="test", dimension=3, use_local=False)
        encoder._strategy = mock_strategy
        
        result = await encoder.encode("test")
        # Should return the zero vector unchanged
        np.testing.assert_array_equal(result, zero_vector)


class TestOpenAIStrategy:
    """Tests for OpenAI embedding strategy."""
    
    def test_initialisation(self):
        """OpenAIStrategy should initialise with model name and dimension."""
        strategy = OpenAIStrategy(model_name="text-embedding-3-small", dimension=1536)
        assert strategy._model_name == "text-embedding-3-small"
        assert strategy._dimension == 1536
        assert strategy._client is None
    
    def test_client_lazy_initialisation(self):
        """OpenAI client should be lazily initialised."""
        strategy = OpenAIStrategy(model_name="text-embedding-3-small")
        assert strategy._client is None
        
        # Accessing client should create it
        with patch('openai.AsyncOpenAI') as mock_client:
            strategy._get_client()
            mock_client.assert_called_once()


class TestSentenceTransformerStrategy:
    """Tests for sentence-transformers strategy."""
    
    def test_initialisation(self):
        """SentenceTransformerStrategy should initialise with model name."""
        strategy = SentenceTransformerStrategy(model_name="all-MiniLM-L6-v2")
        assert strategy._model_name == "all-MiniLM-L6-v2"
        assert strategy._model is None
    
    def test_model_lazy_initialisation(self):
        """Model should be lazily initialised."""
        strategy = SentenceTransformerStrategy(model_name="all-MiniLM-L6-v2")
        assert strategy._model is None
        
        # Note: We can't easily test actual model loading without heavy dependencies
        # In production, this would load the real model


class TestNormalisation:
    """Tests for vector normalisation logic."""
    
    def test_normalise_unit_vector(self):
        """Normalising a unit vector should return itself."""
        vec = np.array([0.6, 0.8], dtype=np.float32)
        encoder = Encoder(model_name="test", dimension=2)
        result = encoder._normalise(vec)
        np.testing.assert_array_almost_equal(result, vec, decimal=5)
    
    def test_normalise_arbitrary_vector(self):
        """Normalising arbitrary vector should produce unit vector."""
        vec = np.array([3.0, 4.0], dtype=np.float32)
        encoder = Encoder(model_name="test", dimension=2)
        result = encoder._normalise(vec)
        expected = np.array([0.6, 0.8], dtype=np.float32)
        np.testing.assert_array_almost_equal(result, expected, decimal=5)
    
    def test_normalise_3d_vector(self):
        """Normalisation should work for any dimension."""
        vec = np.array([1.0, 2.0, 2.0], dtype=np.float32)  # norm = 3
        encoder = Encoder(model_name="test", dimension=3)
        result = encoder._normalise(vec)
        expected = np.array([1/3, 2/3, 2/3], dtype=np.float32)
        np.testing.assert_array_almost_equal(result, expected, decimal=5)
    
    def test_normalise_preserves_dtype(self):
        """Normalisation should preserve float32 dtype."""
        vec = np.array([1.0, 2.0], dtype=np.float32)
        encoder = Encoder(model_name="test", dimension=2)
        result = encoder._normalise(vec)
        assert result.dtype == np.float32
