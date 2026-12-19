"""Schemas Pydantic do domínio de base de conhecimento."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class KnowledgeBase(BaseModel):
    """Metadados de uma base de conhecimento operacional."""

    id: str
    name: str
    description: str = ""
    refund_limit_brl: float = Field(default=0.0, ge=0.0)
    created_at: datetime


class KnowledgeBaseSummary(KnowledgeBase):
    """Base de conhecimento acrescida de contagens agregadas."""

    document_count: int = 0
    chunk_count: int = 0


class KnowledgeDocument(BaseModel):
    """Documento indexado em uma base de conhecimento."""

    id: str
    kb_id: str
    filename: str
    title: str
    chunk_count: int = 0
    created_at: datetime


class KnowledgeChunk(BaseModel):
    """Trecho de documento preservado com metadados de rastreabilidade."""

    id: str
    kb_id: str
    doc_id: str
    section_title: str
    policy_code: str | None = None
    chunk_index: int = 0
    content: str
    created_at: datetime


class RetrievedChunk(BaseModel):
    """Resultado de busca no motor de recuperação híbrido."""

    chunk_id: str
    kb_id: str
    doc_id: str
    doc_title: str
    filename: str
    section_title: str
    policy_code: str | None = None
    chunk_index: int = 0
    content: str
    score: float = Field(default=0.0, ge=0.0)
    method: str = "lexical"
