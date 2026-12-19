"""Indexação de documentos e seed idempotente no SQLite."""

from __future__ import annotations

import hashlib
from datetime import datetime
from pathlib import Path

from app.config import get_settings
from app.rag.chunker import Chunk, chunk_document
from app.rag.parser import SUPPORTED_EXTENSIONS, parse_document
from app.schemas.knowledge import KnowledgeDocument
from app.storage.database import SEED_KNOWLEDGE_BASES, Database, to_iso
from app.storage.repositories import new_id

SEED_KB_IDS: tuple[str, ...] = tuple(
    str(item["id"]) for item in SEED_KNOWLEDGE_BASES
)


class IndexingError(ValueError):
    """Falha de indexação de conhecimento."""


class KnowledgeBaseNotFoundError(IndexingError):
    """Base de conhecimento inexistente."""


class DocumentNotFoundError(IndexingError):
    """Documento inexistente na base informada."""


def seed_document_id(kb_id: str, filename: str) -> str:
    """ID determinístico de documento para garantir seed idempotente."""
    digest = hashlib.sha1(f"{kb_id}/{filename}".encode()).hexdigest()[:20]
    return f"doc_seed_{digest}"


def _resolve_chunking(
    max_chars: int | None, overlap_chars: int | None
) -> tuple[int, int]:
    settings = get_settings()
    resolved_max = settings.chunk_max_chars if max_chars is None else max_chars
    resolved_overlap = settings.chunk_overlap_chars if overlap_chars is None else overlap_chars
    return resolved_max, resolved_overlap


def _ensure_kb_exists(database: Database, kb_id: str) -> None:
    with database.connect() as connection:
        row = connection.execute(
            "SELECT 1 FROM knowledge_bases WHERE id = ?", (kb_id,)
        ).fetchone()
    if row is None:
        raise KnowledgeBaseNotFoundError(f"Base de conhecimento não encontrada: {kb_id}")


def _write_document(
    database: Database,
    *,
    doc_id: str,
    kb_id: str,
    filename: str,
    title: str,
    raw_text: str,
    chunks: list[Chunk],
) -> KnowledgeDocument:
    created_at = to_iso()
    chunks_created_at = created_at
    with database.connect() as connection:
        existing = connection.execute(
            "SELECT created_at FROM knowledge_docs WHERE id = ?", (doc_id,)
        ).fetchone()
        if existing is not None:
            created_at = existing["created_at"]
        connection.execute(
            """
            INSERT INTO knowledge_docs
                (id, kb_id, filename, title, raw_text, chunk_count, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                kb_id = excluded.kb_id,
                filename = excluded.filename,
                title = excluded.title,
                raw_text = excluded.raw_text,
                chunk_count = excluded.chunk_count
            """,
            (doc_id, kb_id, filename, title, raw_text, len(chunks), created_at),
        )
        connection.execute("DELETE FROM knowledge_chunks WHERE doc_id = ?", (doc_id,))
        rows = [
            (
                f"{doc_id}_chunk_{chunk.chunk_index:04d}",
                kb_id,
                doc_id,
                chunk.section_title,
                chunk.policy_code,
                chunk.chunk_index,
                chunk.content,
                chunks_created_at,
            )
            for chunk in chunks
        ]
        if rows:
            connection.executemany(
                """
                INSERT INTO knowledge_chunks
                    (id, kb_id, doc_id, section_title, policy_code, chunk_index,
                     content, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
    return KnowledgeDocument(
        id=doc_id,
        kb_id=kb_id,
        filename=filename,
        title=title,
        chunk_count=len(chunks),
        created_at=datetime.fromisoformat(created_at),
    )


def index_document(
    database: Database,
    *,
    kb_id: str,
    filename: str,
    content: bytes | str,
    title: str | None = None,
    max_chars: int | None = None,
    overlap_chars: int | None = None,
    doc_id: str | None = None,
) -> KnowledgeDocument:
    """Lê, divide em chunks e persiste um documento de forma atômica."""
    _ensure_kb_exists(database, kb_id)
    parsed = parse_document(filename, content)
    resolved_max, resolved_overlap = _resolve_chunking(max_chars, overlap_chars)
    chunks = chunk_document(
        parsed.text,
        doc_title=title or parsed.title,
        max_chars=resolved_max,
        overlap_chars=resolved_overlap,
    )
    resolved_id = doc_id or new_id("doc")
    return _write_document(
        database,
        doc_id=resolved_id,
        kb_id=kb_id,
        filename=parsed.filename,
        title=title or parsed.title,
        raw_text=parsed.text,
        chunks=chunks,
    )


def reindex_document(
    database: Database,
    doc_id: str,
    *,
    max_chars: int | None = None,
    overlap_chars: int | None = None,
) -> KnowledgeDocument:
    """Recria os chunks de um documento já armazenado a partir do texto original."""
    with database.connect() as connection:
        row = connection.execute(
            "SELECT * FROM knowledge_docs WHERE id = ?", (doc_id,)
        ).fetchone()
    if row is None:
        raise DocumentNotFoundError(f"Documento não encontrado: {doc_id}")
    resolved_max, resolved_overlap = _resolve_chunking(max_chars, overlap_chars)
    chunks = chunk_document(
        row["raw_text"],
        doc_title=row["title"],
        max_chars=resolved_max,
        overlap_chars=resolved_overlap,
    )
    return _write_document(
        database,
        doc_id=doc_id,
        kb_id=row["kb_id"],
        filename=row["filename"],
        title=row["title"],
        raw_text=row["raw_text"],
        chunks=chunks,
    )


def ensure_seed_documents_indexed(
    database: Database,
    *,
    knowledge_bases_dir: str | Path | None = None,
    max_chars: int | None = None,
    overlap_chars: int | None = None,
) -> int:
    """Garante schema, bases e os 5 documentos Markdown do seed indexados.

    A operação é idempotente: documentos usam IDs determinísticos, chunks são
    substituídos no lugar e reinicializações não duplicam registros.
    """
    settings = get_settings()
    database.initialize()
    base_dir = (
        Path(knowledge_bases_dir)
        if knowledge_bases_dir is not None
        else settings.resolve_path(settings.knowledge_bases_dir)
    )
    indexed = 0
    for kb_id in SEED_KB_IDS:
        kb_dir = base_dir / kb_id
        if not kb_dir.is_dir():
            continue
        for path in sorted(kb_dir.iterdir()):
            if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            index_document(
                database,
                kb_id=kb_id,
                filename=path.name,
                content=path.read_bytes(),
                doc_id=seed_document_id(kb_id, path.name),
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
            indexed += 1
    return indexed
