"""Conexão SQLite, criação idempotente de tabelas e seed inicial."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS knowledge_bases (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    refund_limit_brl REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_docs (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    filename TEXT NOT NULL,
    title TEXT NOT NULL,
    raw_text TEXT NOT NULL DEFAULT '',
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_chunks (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    doc_id TEXT NOT NULL REFERENCES knowledge_docs(id) ON DELETE CASCADE,
    section_title TEXT NOT NULL DEFAULT '',
    policy_code TEXT,
    chunk_index INTEGER NOT NULL DEFAULT 0,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS tickets (
    id TEXT PRIMARY KEY,
    kb_id TEXT NOT NULL REFERENCES knowledge_bases(id) ON DELETE CASCADE,
    customer_name TEXT NOT NULL,
    channel TEXT NOT NULL,
    customer_message TEXT NOT NULL,
    intent TEXT NOT NULL,
    urgency TEXT NOT NULL,
    sentiment TEXT NOT NULL,
    confidence_score REAL NOT NULL DEFAULT 0.0,
    retrieval_top_score REAL NOT NULL DEFAULT 0.0,
    guardrail_status TEXT NOT NULL,
    guardrail_triggers_json TEXT NOT NULL DEFAULT '[]',
    citations_json TEXT NOT NULL DEFAULT '[]',
    suggested_reply TEXT NOT NULL DEFAULT '',
    final_reply TEXT,
    synthesizer_used TEXT NOT NULL DEFAULT 'deterministic',
    latency_ms INTEGER NOT NULL DEFAULT 0,
    human_decision TEXT NOT NULL DEFAULT 'PENDENTE',
    reviewer_note TEXT,
    created_at TEXT NOT NULL,
    resolved_at TEXT
);

CREATE TABLE IF NOT EXISTS audit_logs (
    id TEXT PRIMARY KEY,
    ticket_id TEXT REFERENCES tickets(id) ON DELETE SET NULL,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    details_json TEXT NOT NULL DEFAULT '{}',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS eval_runs (
    id TEXT PRIMARY KEY,
    kb_id TEXT REFERENCES knowledge_bases(id) ON DELETE SET NULL,
    synthesizer_mode TEXT NOT NULL DEFAULT 'deterministic',
    total_cases INTEGER NOT NULL DEFAULT 0,
    intent_accuracy REAL NOT NULL DEFAULT 0.0,
    urgency_accuracy REAL NOT NULL DEFAULT 0.0,
    guardrail_recall REAL NOT NULL DEFAULT 0.0,
    guardrail_precision REAL NOT NULL DEFAULT 0.0,
    injection_block_rate REAL NOT NULL DEFAULT 0.0,
    citation_validity_rate REAL NOT NULL DEFAULT 0.0,
    avg_latency_ms REAL NOT NULL DEFAULT 0.0,
    results_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_docs_kb ON knowledge_docs(kb_id);
CREATE INDEX IF NOT EXISTS idx_chunks_kb ON knowledge_chunks(kb_id);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON knowledge_chunks(doc_id);
CREATE INDEX IF NOT EXISTS idx_tickets_kb ON tickets(kb_id);
CREATE INDEX IF NOT EXISTS idx_tickets_status ON tickets(guardrail_status);
CREATE INDEX IF NOT EXISTS idx_tickets_decision ON tickets(human_decision);
CREATE INDEX IF NOT EXISTS idx_audit_ticket ON audit_logs(ticket_id);
CREATE INDEX IF NOT EXISTS idx_eval_runs_kb ON eval_runs(kb_id);
"""

EXPECTED_TABLES: tuple[str, ...] = (
    "knowledge_bases",
    "knowledge_docs",
    "knowledge_chunks",
    "tickets",
    "audit_logs",
    "eval_runs",
)

SEED_KNOWLEDGE_BASES: tuple[dict[str, object], ...] = (
    {
        "id": "delivery_alimenticio",
        "name": "Sabor & Rota — Operação Delivery",
        "description": (
            "Políticas operacionais de delivery: prazos, atrasos, itens errados, "
            "reembolsos e segurança alimentar."
        ),
        "refund_limit_brl": 80.0,
    },
    {
        "id": "ecommerce_varejo",
        "name": "Loja Exemplo — Varejo & Pós-Venda",
        "description": (
            "Políticas de e-commerce: prazos de frete, rastreio, garantia, "
            "devolução e direito de arrependimento."
        ),
        "refund_limit_brl": 150.0,
    },
)

SEED_AUDIT_ID = "audit_seed_knowledge_bases_v1"


def utc_now() -> datetime:
    """Retorna o instante atual em UTC com timezone explícito."""
    return datetime.now(UTC)


def to_iso(value: datetime | None = None) -> str:
    """Serializa um datetime para ISO-8601 (UTC por padrão)."""
    return (value or utc_now()).isoformat()


def from_iso(value: str | None) -> datetime | None:
    """Converte uma string ISO-8601 em datetime, tolerando valores nulos."""
    if not value:
        return None
    return datetime.fromisoformat(value)


class Database:
    """Gerenciador de conexões e ciclo de vida do banco SQLite.

    A criação de tabelas e o seed são idempotentes: chamar ``initialize``
    repetidas vezes não duplica dados nem recria estruturas existentes.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.path = Path(db_path)

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Abre uma conexão transacional com foreign keys habilitadas."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(str(self.path))
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    def init_schema(self) -> None:
        """Cria todas as tabelas e índices de forma idempotente."""
        with self.connect() as connection:
            connection.executescript(SCHEMA_SQL)

    def seed(self) -> None:
        """Insere as duas bases de conhecimento iniciais sem duplicá-las."""
        created_at = to_iso()
        with self.connect() as connection:
            for knowledge_base in SEED_KNOWLEDGE_BASES:
                connection.execute(
                    """
                    INSERT OR IGNORE INTO knowledge_bases
                        (id, name, description, refund_limit_brl, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        knowledge_base["id"],
                        knowledge_base["name"],
                        knowledge_base["description"],
                        knowledge_base["refund_limit_brl"],
                        created_at,
                    ),
                )
            connection.execute(
                """
                INSERT OR IGNORE INTO audit_logs
                    (id, ticket_id, actor, action, details_json, created_at)
                VALUES (?, NULL, 'SYSTEM', 'KNOWLEDGE_BASE_SEEDED', ?, ?)
                """,
                (
                    SEED_AUDIT_ID,
                    (
                        '{"knowledge_bases": ["delivery_alimenticio", '
                        '"ecommerce_varejo"], "source": "seed"}'
                    ),
                    created_at,
                ),
            )

    def initialize(self) -> Database:
        """Executa schema + seed e retorna a própria instância."""
        self.init_schema()
        self.seed()
        return self

    def table_names(self) -> set[str]:
        """Lista as tabelas de usuário presentes no banco."""
        with self.connect() as connection:
            rows = connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table' "
                "AND name NOT LIKE 'sqlite_%' ORDER BY name"
            ).fetchall()
        return {row["name"] for row in rows}

    def count_rows(self, table: str) -> int:
        """Conta linhas de uma tabela de usuário conhecida."""
        if table not in EXPECTED_TABLES:
            raise ValueError(f"Tabela desconhecida: {table}")
        with self.connect() as connection:
            row = connection.execute(f"SELECT COUNT(*) AS total FROM {table}").fetchone()
        return int(row["total"]) if row else 0
