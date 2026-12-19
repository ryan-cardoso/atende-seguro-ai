"""Motor RAG híbrido: parser, chunker, indexação e recuperação."""

from app.rag.chunker import Chunk, chunk_document
from app.rag.indexer import (
    DocumentNotFoundError,
    IndexingError,
    KnowledgeBaseNotFoundError,
    ensure_seed_documents_indexed,
    index_document,
    reindex_document,
    seed_document_id,
)
from app.rag.parser import (
    SUPPORTED_EXTENSIONS,
    DocumentParseError,
    ParsedDocument,
    parse_document,
)
from app.rag.retriever import (
    FastEmbedDenseBackend,
    HybridKnowledgeRetriever,
    KnowledgeRetriever,
    normalize_search_text,
    tokenize,
)

__all__ = [
    "Chunk",
    "DocumentNotFoundError",
    "DocumentParseError",
    "FastEmbedDenseBackend",
    "HybridKnowledgeRetriever",
    "IndexingError",
    "KnowledgeBaseNotFoundError",
    "KnowledgeRetriever",
    "ParsedDocument",
    "SUPPORTED_EXTENSIONS",
    "chunk_document",
    "ensure_seed_documents_indexed",
    "index_document",
    "normalize_search_text",
    "parse_document",
    "reindex_document",
    "seed_document_id",
    "tokenize",
]
