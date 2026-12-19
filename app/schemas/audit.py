"""Schemas Pydantic do domínio de auditoria."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class AuditActor(StrEnum):
    """Ator responsável por uma ação registrada na trilha imutável."""

    SYSTEM = "SYSTEM"
    ATTENDANT = "ATTENDANT"
    SUPERVISOR = "SUPERVISOR"


class AuditAction(StrEnum):
    """Ações relevantes registradas na trilha de auditoria."""

    KNOWLEDGE_BASE_SEEDED = "KNOWLEDGE_BASE_SEEDED"
    DOCUMENT_INDEXED = "DOCUMENT_INDEXED"
    DOCUMENT_DELETED = "DOCUMENT_DELETED"
    TICKET_TRIAGED = "TICKET_TRIAGED"
    TICKET_CREATED = "TICKET_CREATED"
    TICKET_APPROVED = "TICKET_APPROVED"
    TICKET_EDITED_AND_APPROVED = "TICKET_EDITED_AND_APPROVED"
    TICKET_ESCALATED = "TICKET_ESCALATED"
    TICKET_REJECTED = "TICKET_REJECTED"
    EVALS_EXECUTED = "EVALS_EXECUTED"


class AuditLog(BaseModel):
    """Registro imutável de uma ação do sistema ou de um atendente."""

    id: str
    ticket_id: str | None = None
    actor: AuditActor
    action: str
    details: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
