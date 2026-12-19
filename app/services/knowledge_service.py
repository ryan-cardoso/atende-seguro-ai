"""Serviço de orquestração da base de conhecimento (upload, busca e remoção)."""

from __future__ import annotations

from pathlib import Path

from app.config import Settings, get_settings
from app.rag.indexer import index_document, seed_document_id
from app.rag.parser import SUPPORTED_EXTENSIONS, DocumentParseError
from app.rag.retriever import HybridKnowledgeRetriever
from app.schemas.audit import AuditAction, AuditActor
from app.schemas.knowledge import (
    KnowledgeBase,
    KnowledgeBaseSummary,
    KnowledgeChunk,
    KnowledgeDocument,
    RetrievedChunk,
)
from app.services.errors import BadRequestError, ForbiddenError, NotFoundError, ValidationError
from app.storage.database import Database
from app.storage.repositories import (
    AuditRepository,
    KnowledgeBaseRepository,
    KnowledgeChunkRepository,
    KnowledgeDocumentRepository,
)


class KnowledgeService:
    """Listagem, ingestão, recuperação e remoção de conhecimento indexado."""

    def __init__(
        self,
        database: Database,
        retriever: HybridKnowledgeRetriever | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.protect_seed_docs = bool(getattr(self.settings, "protect_seed_docs", False))
        self.database = database
        self.retriever = retriever or HybridKnowledgeRetriever(
            database,
            enable_dense_embeddings=self.settings.enable_dense_embeddings,
            dense_model_name=self.settings.dense_embedding_model,
        )
        self.knowledge_bases = KnowledgeBaseRepository(database)
        self.documents = KnowledgeDocumentRepository(database)
        self.chunks = KnowledgeChunkRepository(database)
        self.audit = AuditRepository(database)

    # ------------------------------------------------------------------
    # Consultas
    # ------------------------------------------------------------------
    def list_knowledge_bases(self) -> list[KnowledgeBaseSummary]:
        """Lista bases de conhecimento com contagem de documentos e chunks."""
        return self.knowledge_bases.list_summaries()

    def get_knowledge_base(self, kb_id: str) -> KnowledgeBase:
        """Retorna metadados da base ou erro 404 amigável."""
        base = self.knowledge_bases.get(kb_id)
        if base is None:
            raise NotFoundError(f"Base de conhecimento não encontrada: {kb_id}")
        return base

    def list_documents(self, kb_id: str) -> list[KnowledgeDocument]:
        """Lista documentos indexados na base informada."""
        self.get_knowledge_base(kb_id)
        return self.documents.list_by_kb(kb_id)

    def list_chunks(self, kb_id: str, *, limit: int = 500) -> list[KnowledgeChunk]:
        """Lista chunks indexados da base, respeitando o limite informado."""
        self.get_knowledge_base(kb_id)
        return self.chunks.list_by_kb(kb_id, limit=max(1, min(limit, 2000)))

    def search_chunks(
        self,
        kb_id: str,
        query: str,
        *,
        top_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Consulta diretamente o índice RAG em memória para a base informada."""
        self.get_knowledge_base(kb_id)
        cleaned = (query or "").strip()
        if not cleaned:
            raise ValidationError("Informe um termo de busca não vazio.")
        resolved_top_k = self.settings.top_k if top_k is None else top_k
        if resolved_top_k < 1 or resolved_top_k > 20:
            raise ValidationError("top_k deve estar entre 1 e 20.")
        return self.retriever.search(kb_id, cleaned, top_k=resolved_top_k)

    # ------------------------------------------------------------------
    # Ingestão
    # ------------------------------------------------------------------
    def upload_document(
        self,
        kb_id: str,
        filename: str,
        content: bytes | str,
        *,
        title: str | None = None,
    ) -> KnowledgeDocument:
        """Valida, faz parsing, chunking, persiste no SQLite e reindexa o RAG."""
        self.get_knowledge_base(kb_id)
        clean_filename = Path(filename or "").name.strip()
        if not clean_filename:
            raise BadRequestError("O nome do arquivo é obrigatório.")
        extension = Path(clean_filename).suffix.lower()
        if extension not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise BadRequestError(
                f"Formato '{extension or 'sem extensão'}' não suportado. "
                f"Envie arquivos {supported}."
            )
        if content is None:
            raise BadRequestError("O arquivo enviado está vazio.")
        if isinstance(content, bytes) and len(content) == 0:
            raise BadRequestError(f"O arquivo '{clean_filename}' está vazio.")
        if isinstance(content, str) and not content.strip():
            raise BadRequestError(f"O arquivo '{clean_filename}' está vazio.")

        try:
            document = index_document(
                self.database,
                kb_id=kb_id,
                filename=clean_filename,
                content=content,
                title=title,
                max_chars=self.settings.chunk_max_chars,
                overlap_chars=self.settings.chunk_overlap_chars,
            )
        except DocumentParseError as error:
            raise BadRequestError(str(error)) from error
        except ValueError as error:
            raise BadRequestError(f"Não foi possível processar o documento: {error}") from error

        self.retriever.reindex(kb_id)
        self.audit.add(
            actor=AuditActor.SYSTEM,
            action=AuditAction.DOCUMENT_INDEXED.value,
            details={
                "kb_id": kb_id,
                "document_id": document.id,
                "filename": document.filename,
                "title": document.title,
                "chunk_count": document.chunk_count,
            },
        )
        return document

    def delete_document(self, kb_id: str, doc_id: str) -> KnowledgeDocument:
        """Remove documento e chunks, reindexa o RAG e registra auditoria.

        Quando ``protect_seed_docs`` está ativo, documentos originais do seed
        (IDs ``doc_seed_*``) não podem ser excluídos (HTTP 403).
        """
        self.get_knowledge_base(kb_id)
        document = self.documents.get(doc_id)
        if document is None or document.kb_id != kb_id:
            raise NotFoundError(f"Documento não encontrado na base '{kb_id}': {doc_id}")
        if self.protect_seed_docs and doc_id.startswith("doc_seed_"):
            raise ForbiddenError(
                f"Documento '{doc_id}' faz parte da base oficial (seed) e não pode "
                f"ser excluído enquanto PROTECT_SEED_DOCS=true. Use /restore-seed "
                f"para reverter alterações ou envie documentos novos."
            )
        deleted = self.documents.delete(doc_id)
        if not deleted:  # pragma: no cover - proteção contra corrida
            raise NotFoundError(f"Documento não encontrado: {doc_id}")
        self.retriever.reindex(kb_id)
        remaining_chunks = self.chunks.count_by_kb(kb_id)
        self.audit.add(
            actor=AuditActor.SYSTEM,
            action=AuditAction.DOCUMENT_DELETED.value,
            details={
                "kb_id": kb_id,
                "document_id": doc_id,
                "filename": document.filename,
                "remaining_chunks": remaining_chunks,
                "seed_protected": self.protect_seed_docs,
            },
        )
        return document

    def restore_seed(self, kb_id: str) -> dict[str, object]:
        """Reindexa todos os documentos originais do seed da base informada.

        Recria os chunks dos documentos Markdown presentes no diretório de
        conhecimento, usando IDs determinísticos (doc_seed_*). Documentos
        enviados pelo usuário (IDs doc_*) são preservados.
        """
        self.get_knowledge_base(kb_id)
        from app.config import get_settings as _gs

        settings = _gs()
        base_dir = settings.resolve_path(settings.knowledge_bases_dir)
        kb_dir = base_dir / kb_id
        indexed = 0
        if kb_dir.is_dir():
            for path in sorted(kb_dir.iterdir()):
                if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
                    continue
                doc_id = seed_document_id(kb_id, path.name)
                index_document(
                    self.database,
                    kb_id=kb_id,
                    filename=path.name,
                    content=path.read_bytes(),
                    doc_id=doc_id,
                )
                indexed += 1
        self.retriever.reindex(kb_id)
        self.audit.add(
            actor=AuditActor.SYSTEM,
            action=AuditAction.DOCUMENT_INDEXED.value,
            details={
                "kb_id": kb_id,
                "action": "restore_seed",
                "indexed": indexed,
            },
        )
        return {
            "kb_id": kb_id,
            "restored": True,
            "indexed": indexed,
            "remaining_chunks": self.chunks.count_by_kb(kb_id),
        }

    def remaining_chunks(self, kb_id: str) -> int:
        """Retorna a quantidade atual de chunks persistidos na base."""
        return self.chunks.count_by_kb(kb_id)
