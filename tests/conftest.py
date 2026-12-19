"""Fixtures compartilhadas dos testes."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from app.storage.database import Database
from app.storage.repositories import (
    AuditRepository,
    EvalRunRepository,
    KnowledgeBaseRepository,
    KnowledgeChunkRepository,
    KnowledgeDocumentRepository,
    TicketRepository,
)


@pytest.fixture()
def database(tmp_path: Path) -> Database:
    """Banco SQLite temporário já inicializado e com seed aplicado."""
    db = Database(tmp_path / "atendeseguro_test.db")
    db.initialize()
    return db


@pytest.fixture()
def repositories(
    database: Database,
) -> Iterator[dict[str, object]]:
    """Conjunto de repositórios conectados ao banco de teste."""
    yield {
        "knowledge_bases": KnowledgeBaseRepository(database),
        "documents": KnowledgeDocumentRepository(database),
        "chunks": KnowledgeChunkRepository(database),
        "tickets": TicketRepository(database),
        "audit": AuditRepository(database),
        "evals": EvalRunRepository(database),
    }
