"""Document parsing utilities for various file formats.

This module provides a unified Document class and parser dispatcher to handle
different document formats (PDF, TXT, DOCX, MD) with consistent interfaces.
"""

import io
import json
import os
import re
from abc import ABC, abstractmethod
from typing import Optional, List, Dict, BinaryIO, Any


# Type alias for supported document types
SupportedType = str


class Document:
    """Represents a parsed document with text content and metadata."""
    
    def __init__(self, content: str, metadata: Dict[str, any], 
                 chunks: List[str] = None):
        self.content = content.rstrip()  # Remove trailing whitespace
        self.metadata = metadata.copy() if metadata else {}
        self._chunks: Optional[List[str]] = chunks
        
    @property
    def chunks(self) -> Optional[List[str]]:
        """Get chunks if available, otherwise return [content]."""
        return self._chunks if self._chunks is not None else [self.content]
    
    @property
    def chunk_count(self) -> int:
        """Return number of chunks."""
        return len(self.chunks) if hasattr(self, 'chunks') and self.chunks else 1
    
    @classmethod
    def from_content(cls, content: str, metadata: Dict[str, any], 
                     chunks: List[str] = None):
        """Create Document instance directly from parsed content."""
        return cls(content=content, metadata=metadata, chunks=chunks)


class BaseParser(ABC):
    """Abstract base class for document parsers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
    
    @abstractmethod
    def parse(self, file_path: str, stream: BinaryIO) -> Document:
        """Parse a document file and return a Document object."""
        pass


class PlainTextParser(BaseParser):
    """Parser for plain text files (.txt)."""
    
    def parse(self, file_path: str, stream: BinaryIO) -> Document:
        text = stream.read().decode('utf-8', errors='ignore')
        metadata = {
            'filename': os.path.basename(file_path),
            'original_filename': file_path.split('/')[-1].split('\\')[-1],
            'content_type': 'text/plain',
            'parser': 'plaintext'
        }
        
        return Document(
            content=text,
            metadata=metadata
        )


class MarkdownParser(BaseParser):
    """Parser for Markdown files (.md)."""
    
    def parse(self, file_path: str, stream: BinaryIO) -> Document:
        text = stream.read().decode('utf-8', errors='ignore')
        frontmatter_match = re.match(
            r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|$)",
            text,
            re.DOTALL,
        )
        frontmatter: Dict[str, Any] = {}
        if frontmatter_match:
            for line in frontmatter_match.group(1).splitlines():
                key, separator, value = line.partition(":")
                if not separator or not key.strip():
                    continue
                value = value.strip()
                if value.startswith('"'):
                    try:
                        parsed_value = json.loads(value)
                    except json.JSONDecodeError:
                        parsed_value = value
                elif value.startswith(("[", "{")):
                    try:
                        parsed_value = json.loads(value)
                    except json.JSONDecodeError:
                        parsed_value = value
                elif len(value) >= 2 and value[0] == value[-1] == "'":
                    parsed_value = value[1:-1].replace("''", "'")
                elif re.fullmatch(r"-?\d+", value):
                    parsed_value = int(value)
                else:
                    parsed_value = value
                frontmatter[key.strip()] = parsed_value
            text = text[frontmatter_match.end():].lstrip("\r\n")

        title_match = re.search(r"(?m)^#\s+(.+?)\s*#*\s*$", text)
        metadata = {
            'filename': os.path.basename(file_path),
            'original_filename': file_path.split('/')[-1].split('\\')[-1],
            'content_type': 'text/markdown',
            'parser': 'markdown'
        }
        metadata.update(frontmatter)
        if not metadata.get("article_title") and title_match:
            metadata["article_title"] = title_match.group(1).strip()
        
        return Document(
            content=text,
            metadata=metadata
        )


class PDFParser(BaseParser):
    """Parser for PDF files (.pdf) using pdfplumber."""
    
    def parse(self, file_path: str, stream: BinaryIO) -> Document:
        try:
            import pdfplumber
        except ImportError as exc:
            raise ImportError("pdfplumber not installed. Run: pip install pdfplumber") from exc

        with pdfplumber.open(stream) as pdf_document:
            text_pages = [page.extract_text() or "" for page in pdf_document.pages]
            page_count = len(pdf_document.pages)
        
        content = "\n\n---\n\n".join(text_pages)
        metadata = {
            'filename': os.path.basename(file_path),
            'original_filename': file_path.split('/')[-1].split('\\')[-1],
            'content_type': 'application/pdf',
            'parser': 'pdfplumber',
            'num_pages': page_count,
            'page_texts': text_pages
        }
        
        return Document(
            content=content,
            metadata=metadata
        )


class DocxParser(BaseParser):
    """Parser for Microsoft Word documents (.docx) using python-docx."""
    
    def parse(self, file_path: str, stream: BinaryIO) -> Document:
        try:
            import docx
        except ImportError:
            raise ImportError("python-docx not installed. Run: pip install python-docx")
        
        from docx.table import Table
        from docx.text.paragraph import Paragraph

        doc_bytes = stream.read()
        doc = docx.Document(io.BytesIO(doc_bytes))
        content_parts = []
        for block in doc.iter_inner_content():
            if isinstance(block, Paragraph):
                text = block.text.strip()
                if text:
                    content_parts.append(text)
            elif isinstance(block, Table):
                for row in block.rows:
                    cells = [cell.text.strip() for cell in row.cells]
                    if any(cells):
                        content_parts.append(" | ".join(cells))

        content = "\n\n".join(content_parts)
        metadata = {
            'filename': os.path.basename(file_path),
            'original_filename': file_path.split('/')[-1].split('\\')[-1],
            'content_type': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'parser': 'python-docx'
        }
        
        return Document(
            content=content,
            metadata=metadata
        )


class RtfParser(BaseParser):
    """Parser for Rich Text Format files (.rtf)."""

    def parse(self, file_path: str, stream: BinaryIO) -> Document:
        try:
            from striprtf.striprtf import rtf_to_text
        except ImportError as exc:
            raise ImportError("striprtf not installed. Run: pip install striprtf") from exc

        text = rtf_to_text(stream.read().decode("utf-8", errors="ignore"))
        metadata = {
            "filename": os.path.basename(file_path),
            "original_filename": file_path.split("/")[-1].split("\\")[-1],
            "content_type": "application/rtf",
            "parser": "striprtf",
        }
        return Document(content=text, metadata=metadata)


def _parse_document(file_path: str) -> Document:
    """Parse a document based on its file extension."""
    with open(file_path, "rb") as stream:
        return get_parser(file_path).parse(file_path, stream)


def parse_document(file_path: str) -> Document:
    """Parse a document file and return a Document object."""
    try:
        # Read file and parse
        parser_result = _parse_document(file_path)
        
        return parser_result
        
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {file_path}")
    except PermissionError:
        raise PermissionError(f"Permission denied reading: {file_path}")
    except Exception as e:
        raise RuntimeError(
            f"Failed to parse document '{file_path}': {str(e)}\n\n"
            "Supported formats:\n"
            "  - .txt (plain text)\n"
            "  - .md (markdown)\n"
            "  - .pdf (PDF documents, requires pdfplumber)\n"
            "  - .docx (Word documents, requires python-docx)"
        ) from e


def get_parser(file_path: str) -> BaseParser:
    """Get a parser instance for the given file type."""
    parser_map = {
        ".txt": PlainTextParser,
        ".md": MarkdownParser,
        ".pdf": PDFParser,
        ".docx": DocxParser,
        ".rtf": RtfParser,
    }
    ext = os.path.splitext(file_path)[1].lower()
    if ext not in parser_map:
        raise ValueError(
            f"Unsupported file type: {ext}. "
            f"Supported types: {', '.join(parser_map)}"
        )
    return parser_map[ext]()


# Export public API
__all__ = ['Document', 'SupportedType', 'parse_document']
