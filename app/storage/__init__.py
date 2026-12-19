"""Camada de persistência (SQLite) do AtendeSeguro AI."""

from app.storage.database import Database
from app.storage.repositories import (
    AuditRepository,
    EvalRunRepository,
    KnowledgeBaseRepository,
    KnowledgeChunkRepository,
    KnowledgeDocumentRepository,
    TicketRepository,
)

__all__ = [
    "AuditRepository",
    "Database",
    "EvalRunRepository",
    "KnowledgeBaseRepository",
    "KnowledgeChunkRepository",
    "KnowledgeDocumentRepository",
    "TicketRepository",
]
