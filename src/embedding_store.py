"""FAISS-based embedding store for vector storage and retrieval.

This module provides an EmbeddingStore class that uses FAISS with CPU backend
for efficient similarity search operations in a RAG system.
"""

import faiss
import numpy as np
import re
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field


@dataclass
class SearchResult:
    """Represents a single search result."""
    content: str
    distance: float
    metadata: Dict[str, Any] = field(default_factory=dict)
    lexical_score: float = 0.0


class EmbeddingStore:
    """FAISS-based embedding store for vector storage and retrieval.
    
    This class manages persistent or in-memory FAISS index operations for
    similarity search and document retrieval in a RAG pipeline.
    
    Attributes:
        dimension: Number of dimensions per embedding vector
        device: Device to use ('cpu' or 'cuda') - defaults to 'cpu'
        
    Features:
        - add_documents(): Add documents with embeddings to the index
        - search(query): Search for similar documents given a query text
        - clear(): Clear all stored data from the index
        - get_store_size(): Get current number of stored vectors
    """
    
    def __init__(self, 
                 dimension: int = 384,
                 device: str = "cpu",
                 use_gpu: bool = False):
        """Initialize embedding store.
        
        Args:
            dimension: Dimensionality of embeddings (e.g., 384 for all-MiniLM-L6-v2)
            device: Device to use ('cpu' or 'cuda')
            use_gpu: Whether to use GPU if available (only works with 'cuda' device)
            
        Raises:
            ValueError: If dimension is not positive
        """
        if dimension <= 0:
            raise ValueError("Dimension must be a positive integer")
        
        self.dimension = dimension
        self.device = "cuda" if use_gpu and device == "cuda" else "cpu"
        self._store_size = 0
        self._texts: List[str] = []
        self._metadata: List[Dict[str, Any]] = []
        self._vectors: List[np.ndarray] = []
        self._embedding_model = None
        
        # Initialize FAISS index with flat index for CPU (good for smaller datasets)
        # or IVFFlat for larger datasets. For this demo, we use flat index.
        self._index = faiss.IndexFlatL2(self.dimension) if not use_gpu else \
            faiss.IndexHNSWFlat(self.dimension, 16)  # HNSW for better speed/accuracy
        
    @property
    def store_size(self) -> int:
        """Get current number of stored vectors."""
        return self._store_size
    
    def _build_index_if_needed(self):
        """Build FAISS index if not already built."""
        if self._index.is_trained:
            pass  # Index is ready
        else:
            raise RuntimeError(
                "FAISS index needs to be trained before adding vectors.\n\n"
                "This should happen automatically during first add_documents() call."
            )
    
    def _create_batch_embedding(self, texts: List[str]) -> np.ndarray:
        """Create embeddings for a batch of texts using cached model.
        
        Args:
            texts: List of text strings to embed
            
        Returns:
            NumPy array of shape (len(texts), dimension) with float32 values
        """
        if self._embedding_model is None:
            from src.config import get_embedding_model

            self._embedding_model = get_embedding_model()
        
        embeddings = self._embedding_model.encode(
            texts, 
            convert_to_numpy=True,
            normalize_embeddings=True,  # Cosine similarity works better with normalized vectors
            show_progress_bar=False
        )
        
        return embeddings.astype(np.float32)
    
    def add_documents(
        self, 
        documents: List[Dict[str, Any]],
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        batch_size: int = 16
    ) -> int:
        """Add documents to the embedding store with chunking.
        
        This method parses text content from each document dictionary, chunks it
        using the configured parameters, computes embeddings for each chunk,
        and adds them to the FAISS index.
        
        Args:
            documents: List of dictionaries containing 'content' key (and optional metadata)
            chunk_size: Maximum characters per chunk (default: 500 from chunking.py)
            chunk_overlap: Overlap between consecutive chunks (default: 50 from chunking.py)
            batch_size: Number of embeddings to encode in parallel for batching
            
        Returns:
            int: Total number of chunks added across all documents
            
        Note:
            - Empty content is skipped
            - Metadata is stored alongside each embedding vector
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be non-negative and less than chunk_size")
        if not documents:
            return 0
        
        all_chunks = []
        
        # Process each document and chunk
        for doc in documents:
            content = doc.get('content', '')
            
            if content:
                from src.chunking import split_text
                
                chunks = split_text(content, chunk_size=chunk_size, overlap=chunk_overlap)
                
                for chunk in chunks:
                    if chunk.text.strip():
                        metadata = dict(doc.get("metadata", {}))
                        metadata.update(chunk.metadata)
                        all_chunks.append((chunk.text, metadata))
        
        if not all_chunks:
            return 0
        
        texts = [entry[0] for entry in all_chunks]
        embeddings = self._create_batch_embedding(texts)
        
        # Add to FAISS index
        self._index.add(embeddings)
        self._vectors.extend(
            np.asarray(embedding, dtype=np.float32) for embedding in embeddings
        )
        self._texts.extend(texts)
        self._metadata.extend(metadata for _, metadata in all_chunks)
        
        # Update store size
        self._store_size = self._index.ntotal
        
        return len(all_chunks)
    
    def search(
        self, 
        query: str, 
        k: int = 5,
        min_similarity: Optional[float] = None,
        threshold_distance: Optional[float] = None
    ) -> List[SearchResult]:
        """Search for similar documents using vector similarity.
        
        Args:
            query: Query text to embed and search against
            k: Number of top results to return (default: 5)
            min_similarity: Minimum cosine similarity threshold (0-1), alternative filter
            threshold_distance: Maximum L2 distance threshold for filtering results
            
        Returns:
            List[SearchResult]: Top-k most similar documents with metadata
            
        Note:
            - Uses normalized embeddings, so squared L2 distance is 2 * (1 - cosine similarity)
            - Results sorted by distance (ascending) = similarity (descending)
            - Empty result if store has no vectors
        """
        if k <= 0:
            raise ValueError("k must be greater than zero")
        if self._store_size == 0:
            return []
        
        # Embed query
        if self._embedding_model is None:
            from src.config import get_embedding_model

            self._embedding_model = get_embedding_model()

        query_embedding = self._embedding_model.encode(
            [query], convert_to_numpy=True, normalize_embeddings=True
        )[0]
        query_embedding = query_embedding.astype(np.float32).reshape(1, -1)
        
        # Search in FAISS index
        candidate_count = min(max(k * 4, k), self._store_size)
        distances, indices = self._index.search(query_embedding, candidate_count)
        
        # Filter by thresholds if provided
        candidates = []
        
        for dist, idx in zip(distances[0], indices[0]):
            if idx < 0:
                continue
            similarity = max(0.0, min(1.0, 1.0 - float(dist) / 2.0))
            if min_similarity is not None and similarity < min_similarity:
                continue
            if threshold_distance is not None and dist > threshold_distance:
                continue
            candidates.append((int(idx), float(dist), similarity))

        lexical_scores = self._lexical_scores(query, [
            index for index, _, _ in candidates
        ])
        filtered_results = []
        for index, distance, similarity in candidates:
            lexical_score = lexical_scores[index]
            hybrid_score = similarity + 0.25 * lexical_score
            filtered_results.append((
                hybrid_score,
                SearchResult(
                    content=self._store_text(index),
                    distance=distance,
                    metadata=self._reconstruct_metadata(index),
                    lexical_score=lexical_score,
                ),
            ))

        filtered_results.sort(key=lambda item: item[0], reverse=True)
        return [result for _, result in filtered_results[:k]]

    def _lexical_scores(
        self,
        query: str,
        candidate_indices: List[int],
    ) -> Dict[int, float]:
        """Return normalized BM25 scores for candidate chunks."""
        stop_words = {
            "a", "an", "and", "are", "at", "by", "did", "do", "does",
            "for", "from", "how", "i", "in", "is", "my", "of", "on",
            "or", "the", "to", "what", "when", "where", "which", "who",
            "with", "you", "your",
        }

        def tokenize(text: str) -> List[str]:
            return [
                token
                for token in re.findall(r"[a-z0-9]+", text.lower())
                if token not in stop_words
            ]

        query_terms = tokenize(query)
        if not query_terms:
            return {index: 0.0 for index in candidate_indices}

        document_terms = [tokenize(text) for text in self._texts]
        document_frequency: Dict[str, int] = {}
        for terms in document_terms:
            for term in set(terms):
                document_frequency[term] = document_frequency.get(term, 0) + 1

        average_length = (
            sum(len(terms) for terms in document_terms) / len(document_terms)
            if document_terms
            else 1.0
        )
        raw_scores: Dict[int, float] = {}
        for index in candidate_indices:
            terms = document_terms[index]
            term_frequency: Dict[str, int] = {}
            for term in terms:
                term_frequency[term] = term_frequency.get(term, 0) + 1
            score = 0.0
            for term in query_terms:
                frequency = term_frequency.get(term, 0)
                if frequency == 0:
                    continue
                inverse_document_frequency = np.log(
                    (len(document_terms) + 1)
                    / (document_frequency.get(term, 0) + 1)
                ) + 1.0
                denominator = frequency + 1.2 * (
                    1.0 - 0.75
                    + 0.75 * len(terms) / average_length
                )
                score += (
                    inverse_document_frequency
                    * frequency
                    * 2.2
                    / denominator
                )
            raw_scores[index] = float(score)

        maximum = max(raw_scores.values(), default=0.0)
        if maximum == 0.0:
            return {index: 0.0 for index in candidate_indices}
        return {
            index: score / maximum
            for index, score in raw_scores.items()
        }
    
    def _reconstruct_metadata(self, idx: int) -> Dict[str, Any]:
        """Return metadata associated with a stored vector."""
        return self._metadata[idx]
    
    def _store_text(self, idx: int) -> str:
        """Return text associated with a stored vector."""
        return self._texts[idx]
    
    def clear(self) -> bool:
        """Clear all data from the embedding store.
        
        Returns:
            bool: True if successfully cleared
            
        Note:
            - Resets index to empty state
            - Does not deallocate underlying memory (optimization for performance)
        """
        self._index = faiss.IndexFlatL2(self.dimension)
        self._store_size = 0
        self._texts.clear()
        self._metadata.clear()
        self._vectors.clear()
        return True

    def export_cached_data(
        self,
    ) -> tuple[np.ndarray, List[str], List[Dict[str, Any]]]:
        """Return vectors, text, and metadata for persistent caching."""
        vectors = (
            np.asarray(self._vectors, dtype=np.float32)
            if self._vectors
            else np.empty((0, self.dimension), dtype=np.float32)
        )
        return vectors.copy(), list(self._texts), list(self._metadata)

    @classmethod
    def from_cached_data(
        cls,
        vectors: np.ndarray,
        texts: List[str],
        metadata: List[Dict[str, Any]],
        device: str = "cpu",
    ) -> "EmbeddingStore":
        """Create a store from vectors persisted by the knowledge cache."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim != 2:
            raise ValueError("Cached vectors must be a two-dimensional array")
        if len(vectors) != len(texts) or len(texts) != len(metadata):
            raise ValueError("Cached vectors, texts, and metadata must align")
        store = cls(dimension=vectors.shape[1], device=device)
        if len(vectors):
            store._index.add(vectors)
            store._vectors.extend(
                np.asarray(vector, dtype=np.float32) for vector in vectors
            )
        store._store_size = len(vectors)
        store._texts = list(texts)
        store._metadata = list(metadata)
        return store
    
    def get_store_stats(self) -> Dict[str, Any]:
        """Get statistics about the embedding store.
        
        Returns:
            Dict with:
                - store_size: Current number of stored vectors
                - dimension: Embedding dimensionality
                - index_type: Type of FAISS index in use
        """
        return {
            "store_size": self._store_size,
            "dimension": self.dimension,
            "index_type": type(self._index).__name__,
            "device": self.device
        }

