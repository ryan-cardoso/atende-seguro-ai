"""Montagem compartilhada dos serviços usados pela API, CLI e testes."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import Settings, get_settings
from app.rag.indexer import ensure_seed_documents_indexed
from app.rag.retriever import HybridKnowledgeRetriever
from app.services.eval_service import EvalService
from app.services.knowledge_service import KnowledgeService
from app.services.triage_service import TriageService
from app.storage.database import Database


@dataclass(slots=True)
class ServiceContainer:
    """Conjunto de dependências inicializadas da aplicação."""

    settings: Settings
    database: Database
    retriever: HybridKnowledgeRetriever
    knowledge: KnowledgeService
    triage: TriageService
    evals: EvalService


def build_container(
    *,
    settings: Settings | None = None,
    database: Database | None = None,
    initialize: bool = True,
) -> ServiceContainer:
    """Cria banco, índice RAG em memória e serviços orquestradores."""
    resolved_settings = settings or get_settings()
    resolved_database = database or Database(
        resolved_settings.resolve_path(resolved_settings.database_path)
    )
    if initialize:
        ensure_seed_documents_indexed(
            resolved_database,
            knowledge_bases_dir=resolved_settings.resolve_path(
                resolved_settings.knowledge_bases_dir
            ),
            max_chars=resolved_settings.chunk_max_chars,
            overlap_chars=resolved_settings.chunk_overlap_chars,
        )
    retriever = HybridKnowledgeRetriever(
        resolved_database,
        enable_dense_embeddings=resolved_settings.enable_dense_embeddings,
        dense_model_name=resolved_settings.dense_embedding_model,
    )
    retriever.reindex()
    knowledge = KnowledgeService(
        resolved_database, retriever=retriever, settings=resolved_settings
    )
    triage = TriageService(
        resolved_database, retriever=retriever, settings=resolved_settings
    )
    evals = EvalService(
        resolved_database,
        triage_service=triage,
        knowledge_service=knowledge,
        settings=resolved_settings,
    )
    return ServiceContainer(
        settings=resolved_settings,
        database=resolved_database,
        retriever=retriever,
        knowledge=knowledge,
        triage=triage,
        evals=evals,
    )
