"""Text chunking utilities for preparing documents for embedding.

This module provides fixed-size whitespace-split chunking with overlap support,
suitable for vector storage and RAG retrieval.
"""

import re
from dataclasses import dataclass
from typing import Optional, List


@dataclass
class Chunk:
    """Represents a text chunk."""
    text: str
    metadata: dict = None
    
    def __post_init__(self):
        self.metadata = self.metadata or {}


def split_text(
    text: str,
    chunk_size: int = 500,
    overlap: int = 50
) -> List[Chunk]:
    """Split text into chunks with fixed size and overlap.
    
    This function splits text at whitespace boundaries while respecting
    the chunk size limit and maintaining overlap between consecutive chunks.
    
    Args:
        text: The text to split
        chunk_size: Maximum number of characters per chunk (default: 500)
        overlap: Number of characters to overlap between chunks (default: 50)
        
    Returns:
        List[Chunk]: List of Chunk objects with text and metadata
        
    Note:
        - Chunks are split at whitespace boundaries (spaces, tabs, newlines)
        - Overlap ensures context is preserved across chunk boundaries
        - Last chunk may be smaller than chunk_size
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            f"Overlap ({overlap}) must be non-negative and less than chunk_size ({chunk_size})"
        )
    
    if not text.strip():
        return [Chunk(text="")]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = min(start + chunk_size, len(text))
        
        # Try to find a whitespace boundary before the hard limit
        if end < len(text):
            whitespace_before_end = text.rfind(" ", start, end)
            newline_before_end = text.rfind("\n", start, end)
            tab_before_end = text.rfind("\t", start, end)
            
            best_boundary = max(whitespace_before_end, newline_before_end, tab_before_end)
            
            if best_boundary >= start + overlap:
                end = best_boundary + 1
        
        chunk_text = text[start:end]
        
        chunks.append(Chunk(
            text=chunk_text,
            metadata={
                'start_position': start,
                'end_position': end,
                'size': len(chunk_text)
            }
        ))
        
        if end == len(text):
            break
        start = end - overlap
    
    return chunks


def chunk_documents(documents: List[dict], 
                     chunk_size: int = 500,
                     overlap: int = 50
) -> List[Chunk]:
    """Split multiple documents into chunks.
    
    Args:
        documents: List of dictionaries with 'content' key and optional 'metadata'
        chunk_size: Maximum characters per chunk
        overlap: Overlap between consecutive chunks
        
    Returns:
        List[Chunk]: All chunks from all documents
    """
    all_chunks = []
    
    for doc in documents:
        content = doc.get('content', '')
        doc_metadata = doc.get('metadata', {})
        
        chunks = split_text(content, chunk_size=chunk_size, overlap=overlap)
        
        for chunk in chunks:
            chunk.metadata.update({
                'source_file': doc_metadata.get('filename', 'unknown'),
                'doc_metadata': doc_metadata
            })
            all_chunks.append(chunk)
    
    return all_chunks


def calculate_chunk_boundaries(text_length: int, chunk_size: int, overlap: int) -> List[int]:
    """Calculate start positions for chunks.
    
    Args:
        text_length: Length of text to chunk
        chunk_size: Size per chunk
        overlap: Overlap between chunks
        
    Returns:
        List[int]: Start positions for each chunk
    """
    if overlap >= chunk_size:
        return []
    
    start = 0
    boundaries = [start]
    
    while start + chunk_size < text_length:
        start += chunk_size - overlap
        boundaries.append(start)
    
    return boundaries