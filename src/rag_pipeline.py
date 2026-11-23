"""RAG pipeline implementation combining retrieval and generation.

This module provides a RagPipeline class that integrates document parsing,
chunking, embedding, retrieval from FAISS store, and LLM generation for
the complete RAG workflow.
"""

from typing import List, Optional, Dict, Any
import inspect


class RagPipeline:
    """Retrieval-Augmented Generation (RAG) pipeline.
    
    This class orchestrates the full RAG workflow:
    1. Parse documents from various formats
    2. Chunk parsed text into manageable pieces
    3. Generate embeddings and store in FAISS
    4. Retrieve relevant chunks for a query
    5. Generate responses using an LLM
    
    Attributes:
        chunk_size: Maximum characters per chunk (default: 500)
        chunk_overlap: Overlap between consecutive chunks (default: 50)
        model_name: Name of embedding model to use (default: "all-MiniLM-L6-v2")
        
    Dependencies:
        - sentence-transformers for embeddings
        - faiss for vector storage
        - python-docx, PyMuPDF, markdown (optional parsing libraries)
    """
    
    def __init__(
        self, 
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        model_name: str = "all-MiniLM-L6-v2"
    ):
        """Initialize RAG pipeline.
        
        Args:
            chunk_size: Maximum characters per chunk (default: 500)
            chunk_overlap: Overlap between consecutive chunks (default: 50)
            model_name: Name of embedding model (default: "all-MiniLM-L6-v2")
            
        Note:
            - Will automatically load embedding model on first use
            - Uses CPU by default, can be configured in EmbeddingStore
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.model_name = model_name
        
        # Import and initialize components lazily
        self._embedding_store = None
        self._model_loaded = False
    
    @property
    def embedding_store(self):
        """Get or create the embedding store instance."""
        if self._embedding_store is None:
            from src.embedding_store import EmbeddingStore
            self._embedding_store = EmbeddingStore(
                dimension=384,  # Matches all-MiniLM-L6-v2
                device="cpu"
            )
        return self._embedding_store
    
    def add_documents(
        self,
        documents: List[Dict[str, Any]],
        replace_existing: bool = False
    ) -> int:
        """Add documents to the RAG system.
        
        Args:
            documents: List of dictionaries with 'content' key and optional metadata
            replace_existing: If True, clear existing documents before adding
            
        Returns:
            int: Number of chunks successfully added
            
        Example:
            >>> pipeline = RagPipeline()
            >>> n_chunks = pipeline.add_documents([{
            ...     'content': 'This is the document content.',
            ...     'filename': 'example.txt'
            ... }])
            >>> print(f"Added {n_chunks} chunks")
        """
        if replace_existing:
            self.embedding_store.clear()
        
        return self.embedding_store.add_documents(documents, 
                                                   chunk_size=self.chunk_size,
                                                   chunk_overlap=self.chunk_overlap)
    
    def retrieve(
        self,
        query: str,
        k: int = 3,
        min_similarity: Optional[float] = None
    ) -> List[Dict[str, Any]]:
        """Retrieve relevant chunks for a query.
        
        Args:
            query: Search query string
            k: Number of results to retrieve (default: 3)
            min_similarity: Minimum cosine similarity threshold (0-1)
            
        Returns:
            List[Dict]: List of retrieved chunks with metadata
            
        Each result contains:
            - content: The chunk text
            - distance: Similarity score (lower = more similar)
            - metadata: Original document metadata
        """
        results = self.embedding_store.search(query, k=k, min_similarity=min_similarity)
        
        # Convert SearchResult objects to dicts for API compatibility
        return [
            {
                'content': result.content,
                'distance': result.distance,
                'metadata': result.metadata
            }
            for result in results
        ]
    
    def generate_response(
        self,
        query: str,
        context: List[Dict[str, Any]],
        max_tokens: int = 500,
        prompt_template: Optional[str] = None
    ) -> Dict[str, Any]:
        """Generate response using RAG context.
        
        Args:
            query: Original user query
            context: List of retrieved chunks (from retrieve() method)
            max_tokens: Maximum length for generated response
            prompt_template: Optional custom prompt template
            
        Returns:
            Dict with 'response' and optionally 'tokens_used' keys
            
        Note:
            Uses a simple context window approach - concatenates retrieved chunks
            and appends to a base prompt. Production should use more sophisticated
            prompting strategies.
        """
        sources = []
        context_parts = []
        for item in context:
            metadata = item.get("metadata", {})
            file_path = metadata.get("file_path") or metadata.get("filename", "document")
            page = metadata.get("page")
            citation = f"({file_path}:page {page})" if page else f"({file_path})"
            context_parts.append(f"{citation}\n{item['content']}")
            sources.append(citation)

        context_text = "\n\n".join(context_parts)
        if prompt_template:
            user_prompt = prompt_template.format(context=context_text, query=query)
        elif context_text:
            user_prompt = (
                "Answer the question using the context below. Cite supporting "
                "claims using the citation shown next to each passage. If the "
                "context does not support an answer, say so.\n\n"
                f"Context:\n{context_text}\n\nQuestion: {query}"
            )
        else:
            user_prompt = (
                "No documents were found. Answer the question using general "
                f"knowledge, and do not invent document citations.\n\nQuestion: {query}"
            )

        from src.config import get_llm

        llm = get_llm()
        if llm["provider"] == "openai":
            completion = llm["client"].chat.completions.create(
                model=llm["model"],
                messages=[
                    {"role": "system", "content": "You are a helpful, accurate assistant."},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=max_tokens,
            )
            response_text = completion.choices[0].message.content or ""
        else:
            chat_options = {
                "model": llm["model"],
                "messages": [
                    {"role": "system", "content": "You are a helpful, accurate assistant."},
                    {"role": "user", "content": user_prompt},
                ],
                "options": {"num_predict": max_tokens},
            }
            if "think" in inspect.signature(llm["client"].chat).parameters:
                chat_options["think"] = False
            completion = llm["client"].chat(
                **chat_options
            )
            response_text = completion.message.content or ""

        if not response_text.strip():
            raise RuntimeError(
                f"The {llm['provider']} model returned an empty answer. "
                "Check the selected model and generation settings."
            )

        return {
            "response": response_text,
            "context_chunks_used": len(context),
            "tokens_estimated": len(user_prompt) // 4,
            "model_used": f"{llm['provider']}/{llm['model']}",
            "citations": sources,
        }
    
    def process_query(
        self,
        query: str,
        k: int = 3,
        min_similarity: Optional[float] = None
    ) -> Dict[str, Any]:
        """Process a query through the full RAG pipeline.
        
        This is the main entry point for RAG queries. It handles retrieval
        and generation in a single call.
        
        Args:
            query: User query string
            k: Number of chunks to retrieve (default: 3)
            min_similarity: Minimum similarity threshold
            
        Returns:
            Dict with keys:
                - response: Generated answer
                - context_chunks: Retrieved chunks (for debugging/logging)
                - retrieval_metadata: Additional metadata if available
                
        Example:
            >>> result = pipeline.process_query("What is machine learning?", k=5)
            >>> print(result['response'])
        """
        retrieved = self.retrieve(query, k=k, min_similarity=min_similarity)
        
        response_data = self.generate_response(
            query=query,
            context=retrieved
        )
        
        response_data['context_chunks'] = retrieved
        response_data['retrieval_metadata'] = {
            'num_context_chunks': len(retrieved),
            'query_length': len(query)
        }
        
        return response_data
    
    def clear(self):
        """Clear the embedding store."""
        if self._embedding_store:
            self._embedding_store.clear()
            self._model_loaded = False
    
    @property
    def statistics(self) -> Dict[str, Any]:
        """Get RAG system statistics."""
        stats = {
            'chunk_size': self.chunk_size,
            'chunk_overlap': self.chunk_overlap,
            'model_name': self.model_name,
            'store_stats': self.embedding_store.get_store_stats()
        }
        
        if not self._model_loaded:
            stats['note'] = "Embedding model loaded lazily on first use"
        
        return stats
    
    def __enter__(self):
        """Context manager entry - ensures proper initialization."""
        self.embedding_store  # Trigger lazy initialization
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - optional cleanup."""
        pass


# Convenience function for quick pipeline creation
def create_rag_pipeline(
    chunk_size: int = 500,
    chunk_overlap: int = 50,
    model_name: str = "all-MiniLM-L6-v2"
) -> RagPipeline:
    """Create and return a new RAG pipeline instance.
    
    Args:
        chunk_size: Maximum characters per chunk
        chunk_overlap: Overlap between chunks
        model_name: Embedding model name
        
    Returns:
        RagPipeline: New pipeline instance
    """
    return RagPipeline(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        model_name=model_name
    )