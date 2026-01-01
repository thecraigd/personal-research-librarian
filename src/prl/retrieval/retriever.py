"""Retrieval engine with MMR diversity filtering."""

from typing import Optional
import numpy as np

from prl.config import get_config
from prl.embedding import EmbeddingService
from prl.storage import VectorStore
from prl.models.schemas import DocumentMetadata, ChunkMetadata, RetrievalResult


class Retriever:
    """Retrieval engine for finding relevant document chunks."""

    def __init__(
        self,
        vector_store: Optional[VectorStore] = None,
        embedding_service: Optional[EmbeddingService] = None,
        top_k: Optional[int] = None,
        final_k: Optional[int] = None,
        mmr_lambda: Optional[float] = None,
        min_score: Optional[float] = None,
    ):
        """Initialize the retriever.

        Args:
            vector_store: Vector store instance.
            embedding_service: Embedding service instance.
            top_k: Number of initial candidates to retrieve.
            final_k: Number of results after MMR filtering.
            mmr_lambda: Balance between relevance and diversity (0-1).
            min_score: Minimum similarity score threshold.
        """
        config = get_config()

        self.vector_store = vector_store or VectorStore()
        self.embedding_service = embedding_service or EmbeddingService()
        self.top_k = top_k or config.retrieval.top_k
        self.final_k = final_k or config.retrieval.final_k
        self.mmr_lambda = mmr_lambda or config.retrieval.mmr_lambda
        self.min_score = min_score or config.retrieval.min_score

    def retrieve(self, query: str) -> list[RetrievalResult]:
        """Retrieve relevant chunks for a query.

        Args:
            query: The user's query string.

        Returns:
            List of RetrievalResult with chunks, documents, and scores.
        """
        # Embed the query
        query_embedding = self.embedding_service.embed_query(query)

        # Get initial candidates
        candidates = self.vector_store.search_similar(
            query_embedding=query_embedding,
            top_k=self.top_k,
            min_score=self.min_score,
        )

        if not candidates:
            return []

        # Apply MMR for diversity
        selected = self._apply_mmr(
            query_embedding=query_embedding,
            candidates=candidates,
            final_k=self.final_k,
            lambda_param=self.mmr_lambda,
        )

        # Build results with document metadata
        results = []
        for chunk_data, score in selected:
            # Get document metadata
            doc = self.vector_store.get_document(chunk_data["document_id"])
            if doc is None:
                continue

            # Build chunk metadata
            chunk = ChunkMetadata(
                id=chunk_data["id"],
                document_id=chunk_data["document_id"],
                chunk_index=chunk_data["chunk_index"],
                text=chunk_data["text"],
                token_count=chunk_data["token_count"],
                page_number=chunk_data["page_number"] if chunk_data["page_number"] else None,
                section_title=chunk_data["section_title"] if chunk_data["section_title"] else None,
                start_char=chunk_data["start_char"],
                end_char=chunk_data["end_char"],
            )

            results.append(RetrievalResult(
                chunk=chunk,
                document=doc,
                score=score,
            ))

        return results

    def _apply_mmr(
        self,
        query_embedding: np.ndarray,
        candidates: list[tuple[dict, float]],
        final_k: int,
        lambda_param: float,
    ) -> list[tuple[dict, float]]:
        """Apply Maximal Marginal Relevance for diversity.

        MMR formula:
        MMR(q, C, S) = argmax[λ · sim(q, c) - (1-λ) · max(sim(c, s) for s in S)]

        Args:
            query_embedding: Query embedding vector.
            candidates: List of (chunk_data, score) tuples.
            final_k: Number of results to select.
            lambda_param: Balance between relevance (1) and diversity (0).

        Returns:
            Selected candidates with MMR-adjusted scores.
        """
        if len(candidates) <= final_k:
            return candidates

        # Extract embeddings from candidates
        candidate_embeddings = np.array([
            c[0]["vector"] for c in candidates
        ])

        selected: list[tuple[dict, float]] = []
        selected_embeddings: list[np.ndarray] = []
        remaining_indices = list(range(len(candidates)))

        for _ in range(final_k):
            if not remaining_indices:
                break

            best_score = float("-inf")
            best_idx = -1

            for idx in remaining_indices:
                candidate_data, relevance_score = candidates[idx]
                candidate_embedding = candidate_embeddings[idx]

                # Compute relevance term (using original score)
                relevance = relevance_score

                # Compute diversity term (max similarity to selected)
                if selected_embeddings:
                    selected_matrix = np.array(selected_embeddings)
                    similarities = np.dot(selected_matrix, candidate_embedding)
                    max_similarity = np.max(similarities)
                else:
                    max_similarity = 0.0

                # MMR score
                mmr_score = (
                    lambda_param * relevance
                    - (1 - lambda_param) * max_similarity
                )

                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx

            if best_idx >= 0:
                selected.append(candidates[best_idx])
                selected_embeddings.append(candidate_embeddings[best_idx])
                remaining_indices.remove(best_idx)

        return selected

    def search_fulltext(self, terms: str, limit: int = 10) -> list[RetrievalResult]:
        """Simple full-text search (no LLM).

        This is a basic implementation that searches for terms in chunk text.

        Args:
            terms: Search terms.
            limit: Maximum results to return.

        Returns:
            List of matching results.
        """
        # For now, use embedding-based search
        # A future version could implement true full-text search
        return self.retrieve(terms)[:limit]

    def find_similar_documents(
        self, doc_id: str, limit: int = 5
    ) -> list[DocumentMetadata]:
        """Find documents similar to a given document.

        Args:
            doc_id: ID of the reference document.
            limit: Maximum number of similar documents to return.

        Returns:
            List of similar documents.
        """
        # Get chunks from the reference document
        # and use them to find similar chunks from other documents
        results = self.vector_store.search_similar(
            query_embedding=np.zeros(384),  # Placeholder - needs document embedding
            top_k=limit * 3,
        )

        # Filter to unique documents, excluding the reference
        seen_docs = {doc_id}
        similar_docs = []

        for chunk_data, score in results:
            other_doc_id = chunk_data["document_id"]
            if other_doc_id not in seen_docs:
                doc = self.vector_store.get_document(other_doc_id)
                if doc:
                    similar_docs.append(doc)
                    seen_docs.add(other_doc_id)

                if len(similar_docs) >= limit:
                    break

        return similar_docs
