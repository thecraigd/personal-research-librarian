"""Embedding service using sentence-transformers."""

from typing import Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from prl.config import get_config


class EmbeddingService:
    """Service for generating text embeddings using sentence-transformers."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        batch_size: Optional[int] = None,
    ):
        """Initialize the embedding service.

        Args:
            model_name: Name of the sentence-transformer model.
            device: Device to use ('cpu', 'cuda', 'mps').
            batch_size: Batch size for embedding.
        """
        config = get_config()

        self.model_name = model_name or config.embedding.model
        self.device = device or config.embedding.device
        self.batch_size = batch_size or config.embedding.batch_size

        self._model: Optional[SentenceTransformer] = None

    @property
    def model(self) -> SentenceTransformer:
        """Lazy load the embedding model."""
        if self._model is None:
            self._model = SentenceTransformer(
                self.model_name, device=self.device
            )
        return self._model

    @property
    def embedding_dimension(self) -> int:
        """Get the embedding dimension for the current model."""
        return self.model.get_sentence_embedding_dimension()

    def embed_text(self, text: str) -> np.ndarray:
        """Embed a single text string.

        Args:
            text: The text to embed.

        Returns:
            Normalized embedding vector.
        """
        embedding = self.model.encode(
            text, convert_to_numpy=True, normalize_embeddings=True
        )
        return embedding

    def embed_texts(
        self,
        texts: list[str],
        show_progress: bool = False,
    ) -> np.ndarray:
        """Embed multiple texts in batches.

        Args:
            texts: List of texts to embed.
            show_progress: Whether to show a progress bar.

        Returns:
            Array of normalized embedding vectors (n_texts, embedding_dim).
        """
        embeddings = self.model.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return embeddings

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a query string.

        This is a convenience method that may apply query-specific
        transformations in the future.

        Args:
            query: The query text to embed.

        Returns:
            Normalized embedding vector.
        """
        return self.embed_text(query)

    def similarity(
        self, embedding1: np.ndarray, embedding2: np.ndarray
    ) -> float:
        """Compute cosine similarity between two embeddings.

        Since embeddings are normalized, this is just the dot product.

        Args:
            embedding1: First embedding vector.
            embedding2: Second embedding vector.

        Returns:
            Cosine similarity score (0-1 for normalized vectors).
        """
        return float(np.dot(embedding1, embedding2))

    def similarities(
        self, query_embedding: np.ndarray, embeddings: np.ndarray
    ) -> np.ndarray:
        """Compute similarities between a query and multiple embeddings.

        Args:
            query_embedding: Query embedding vector.
            embeddings: Array of embedding vectors (n, dim).

        Returns:
            Array of similarity scores.
        """
        return np.dot(embeddings, query_embedding)
