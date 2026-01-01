"""LanceDB vector store for document storage and retrieval."""

from pathlib import Path
from typing import Optional
from datetime import datetime
import numpy as np
import lancedb
import pyarrow as pa

from prl.config import get_config
from prl.models.schemas import DocumentMetadata, ChunkMetadata


class VectorStore:
    """LanceDB-based vector store for documents and chunks."""

    DOCUMENTS_TABLE = "documents"
    CHUNKS_TABLE = "chunks"

    def __init__(self, db_path: Optional[Path] = None):
        """Initialize the vector store.

        Args:
            db_path: Path to the LanceDB database directory.
        """
        config = get_config()
        self.db_path = db_path or config.db_path
        self.db_path.mkdir(parents=True, exist_ok=True)

        self._db: Optional[lancedb.DBConnection] = None

    @property
    def db(self) -> lancedb.DBConnection:
        """Lazy load the database connection."""
        if self._db is None:
            self._db = lancedb.connect(str(self.db_path))
        return self._db

    def _ensure_tables(self, embedding_dim: int = 384) -> None:
        """Ensure required tables exist."""
        # Create documents table if it doesn't exist
        if self.DOCUMENTS_TABLE not in self.db.table_names():
            schema = pa.schema([
                pa.field("id", pa.string()),
                pa.field("source_path", pa.string()),
                pa.field("filename", pa.string()),
                pa.field("file_type", pa.string()),
                pa.field("title", pa.string()),
                pa.field("created_at", pa.timestamp("us")),
                pa.field("indexed_at", pa.timestamp("us")),
                pa.field("hash", pa.string()),
                pa.field("page_count", pa.int32()),
                pa.field("word_count", pa.int32()),
                pa.field("tags", pa.list_(pa.string())),
            ])
            self.db.create_table(self.DOCUMENTS_TABLE, schema=schema)

        # Create chunks table if it doesn't exist
        if self.CHUNKS_TABLE not in self.db.table_names():
            schema = pa.schema([
                pa.field("id", pa.string()),
                pa.field("document_id", pa.string()),
                pa.field("chunk_index", pa.int32()),
                pa.field("text", pa.string()),
                pa.field("token_count", pa.int32()),
                pa.field("page_number", pa.int32()),
                pa.field("section_title", pa.string()),
                pa.field("start_char", pa.int32()),
                pa.field("end_char", pa.int32()),
                pa.field("vector", pa.list_(pa.float32(), embedding_dim)),
            ])
            self.db.create_table(self.CHUNKS_TABLE, schema=schema)

    def add_document(
        self,
        metadata: DocumentMetadata,
        chunks: list[ChunkMetadata],
        embeddings: np.ndarray,
    ) -> None:
        """Add a document and its chunks to the store.

        Args:
            metadata: Document metadata.
            chunks: List of chunk metadata.
            embeddings: Embedding vectors for each chunk (n_chunks, dim).
        """
        self._ensure_tables(embedding_dim=embeddings.shape[1])

        # Add document
        doc_table = self.db.open_table(self.DOCUMENTS_TABLE)
        doc_data = {
            "id": metadata.id,
            "source_path": metadata.source_path,
            "filename": metadata.filename,
            "file_type": metadata.file_type,
            "title": metadata.title,
            "created_at": metadata.created_at,
            "indexed_at": metadata.indexed_at,
            "hash": metadata.hash,
            "page_count": metadata.page_count,
            "word_count": metadata.word_count,
            "tags": metadata.tags,
        }
        doc_table.add([doc_data])

        # Add chunks with embeddings
        chunk_table = self.db.open_table(self.CHUNKS_TABLE)
        chunk_data = []
        for i, chunk in enumerate(chunks):
            chunk_data.append({
                "id": chunk.id,
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "text": chunk.text,
                "token_count": chunk.token_count,
                "page_number": chunk.page_number or 0,
                "section_title": chunk.section_title or "",
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "vector": embeddings[i].tolist(),
            })
        chunk_table.add(chunk_data)

    def get_document(self, doc_id: str) -> Optional[DocumentMetadata]:
        """Get a document by ID."""
        if self.DOCUMENTS_TABLE not in self.db.table_names():
            return None

        table = self.db.open_table(self.DOCUMENTS_TABLE)
        results = table.search().where(f"id = '{doc_id}'").limit(1).to_list()

        if not results:
            return None

        row = results[0]
        return DocumentMetadata(
            id=row["id"],
            source_path=row["source_path"],
            filename=row["filename"],
            file_type=row["file_type"],
            title=row["title"],
            created_at=row["created_at"],
            indexed_at=row["indexed_at"],
            hash=row["hash"],
            page_count=row["page_count"],
            word_count=row["word_count"],
            tags=row["tags"] or [],
        )

    def get_document_by_path(self, source_path: str) -> Optional[DocumentMetadata]:
        """Get a document by source path."""
        if self.DOCUMENTS_TABLE not in self.db.table_names():
            return None

        table = self.db.open_table(self.DOCUMENTS_TABLE)
        # Escape single quotes in path
        escaped_path = source_path.replace("'", "''")
        results = table.search().where(f"source_path = '{escaped_path}'").limit(1).to_list()

        if not results:
            return None

        row = results[0]
        return DocumentMetadata(
            id=row["id"],
            source_path=row["source_path"],
            filename=row["filename"],
            file_type=row["file_type"],
            title=row["title"],
            created_at=row["created_at"],
            indexed_at=row["indexed_at"],
            hash=row["hash"],
            page_count=row["page_count"],
            word_count=row["word_count"],
            tags=row["tags"] or [],
        )

    def get_document_by_hash(self, file_hash: str) -> Optional[DocumentMetadata]:
        """Get a document by file hash."""
        if self.DOCUMENTS_TABLE not in self.db.table_names():
            return None

        table = self.db.open_table(self.DOCUMENTS_TABLE)
        results = table.search().where(f"hash = '{file_hash}'").limit(1).to_list()

        if not results:
            return None

        row = results[0]
        return DocumentMetadata(
            id=row["id"],
            source_path=row["source_path"],
            filename=row["filename"],
            file_type=row["file_type"],
            title=row["title"],
            created_at=row["created_at"],
            indexed_at=row["indexed_at"],
            hash=row["hash"],
            page_count=row["page_count"],
            word_count=row["word_count"],
            tags=row["tags"] or [],
        )

    def remove_document(self, doc_id: str) -> bool:
        """Remove a document and its chunks from the store.

        Args:
            doc_id: ID of the document to remove.

        Returns:
            True if document was found and removed.
        """
        if self.DOCUMENTS_TABLE not in self.db.table_names():
            return False

        # Remove chunks first
        if self.CHUNKS_TABLE in self.db.table_names():
            chunk_table = self.db.open_table(self.CHUNKS_TABLE)
            chunk_table.delete(f"document_id = '{doc_id}'")

        # Remove document
        doc_table = self.db.open_table(self.DOCUMENTS_TABLE)
        doc_table.delete(f"id = '{doc_id}'")

        return True

    def search_similar(
        self,
        query_embedding: np.ndarray,
        top_k: int = 10,
        min_score: float = 0.0,
    ) -> list[tuple[dict, float]]:
        """Search for similar chunks.

        Args:
            query_embedding: Query embedding vector.
            top_k: Number of results to return.
            min_score: Minimum similarity score threshold.

        Returns:
            List of (chunk_data, score) tuples.
        """
        if self.CHUNKS_TABLE not in self.db.table_names():
            return []

        table = self.db.open_table(self.CHUNKS_TABLE)

        results = (
            table.search(query_embedding.tolist())
            .metric("cosine")
            .limit(top_k)
            .to_list()
        )

        # Filter by minimum score and convert distance to similarity
        # LanceDB returns distance, we want similarity (1 - distance for cosine)
        filtered = []
        for row in results:
            # For cosine distance, score = 1 - distance
            distance = row.get("_distance", 0)
            score = 1 - distance
            if score >= min_score:
                filtered.append((row, score))

        return filtered

    def get_all_documents(self) -> list[DocumentMetadata]:
        """Get all documents in the store."""
        if self.DOCUMENTS_TABLE not in self.db.table_names():
            return []

        table = self.db.open_table(self.DOCUMENTS_TABLE)
        results = table.to_pandas().to_dict("records")

        documents = []
        for row in results:
            tags = row.get("tags")
            if tags is None or (hasattr(tags, "__len__") and len(tags) == 0):
                tags = []
            else:
                tags = list(tags) if hasattr(tags, "__iter__") else []
            documents.append(DocumentMetadata(
                id=row["id"],
                source_path=row["source_path"],
                filename=row["filename"],
                file_type=row["file_type"],
                title=row["title"],
                created_at=row["created_at"],
                indexed_at=row["indexed_at"],
                hash=row["hash"],
                page_count=row["page_count"],
                word_count=row["word_count"],
                tags=tags,
            ))

        return documents

    def get_stats(self) -> dict:
        """Get statistics about the store."""
        stats = {
            "document_count": 0,
            "chunk_count": 0,
            "total_words": 0,
            "file_types": {},
        }

        if self.DOCUMENTS_TABLE in self.db.table_names():
            doc_table = self.db.open_table(self.DOCUMENTS_TABLE)
            docs = doc_table.to_pandas()
            stats["document_count"] = len(docs)
            stats["total_words"] = int(docs["word_count"].sum()) if len(docs) > 0 else 0

            if len(docs) > 0:
                stats["file_types"] = docs["file_type"].value_counts().to_dict()

        if self.CHUNKS_TABLE in self.db.table_names():
            chunk_table = self.db.open_table(self.CHUNKS_TABLE)
            stats["chunk_count"] = len(chunk_table.to_pandas())

        return stats

    def clear(self) -> None:
        """Clear all data from the store."""
        if self.DOCUMENTS_TABLE in self.db.table_names():
            self.db.drop_table(self.DOCUMENTS_TABLE)
        if self.CHUNKS_TABLE in self.db.table_names():
            self.db.drop_table(self.CHUNKS_TABLE)
