"""Camada de repositórios: acesso a dados isolado do restante da aplicação."""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Sequence
from typing import Any

from app.schemas.audit import AuditActor, AuditLog
from app.schemas.evals import (
    EvalCaseResult,
    EvalRunRecord,
    EvalRunSummary,
    EvalThresholds,
)
from app.schemas.knowledge import (
    KnowledgeBase,
    KnowledgeBaseSummary,
    KnowledgeChunk,
    KnowledgeDocument,
)
from app.schemas.triage import (
    Citation,
    GuardrailStatus,
    GuardrailTrigger,
    HumanDecision,
    Intent,
    Sentiment,
    Ticket,
    Urgency,
)
from app.storage.database import Database, from_iso, to_iso


def new_id(prefix: str) -> str:
    """Gera um identificador opaco e único com prefixo legível."""
    return f"{prefix}_{uuid.uuid4().hex}"


def _enum_value(value: Any) -> Any:
    return value.value if hasattr(value, "value") else value


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_enum_value)


def _json_loads(value: str | None, default: Any) -> Any:
    if not value:
        return default
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return default


def _row_to_knowledge_base(row: Any) -> KnowledgeBase:
    return KnowledgeBase(
        id=row["id"],
        name=row["name"],
        description=row["description"],
        refund_limit_brl=row["refund_limit_brl"],
        created_at=from_iso(row["created_at"]),
    )


def _row_to_document(row: Any) -> KnowledgeDocument:
    return KnowledgeDocument(
        id=row["id"],
        kb_id=row["kb_id"],
        filename=row["filename"],
        title=row["title"],
        chunk_count=row["chunk_count"],
        created_at=from_iso(row["created_at"]),
    )


def _row_to_chunk(row: Any) -> KnowledgeChunk:
    return KnowledgeChunk(
        id=row["id"],
        kb_id=row["kb_id"],
        doc_id=row["doc_id"],
        section_title=row["section_title"],
        policy_code=row["policy_code"],
        chunk_index=row["chunk_index"],
        content=row["content"],
        created_at=from_iso(row["created_at"]),
    )


def _row_to_ticket(row: Any) -> Ticket:
    triggers = [
        GuardrailTrigger.model_validate(item)
        for item in _json_loads(row["guardrail_triggers_json"], [])
    ]
    citations = [Citation.model_validate(item) for item in _json_loads(row["citations_json"], [])]
    return Ticket(
        id=row["id"],
        kb_id=row["kb_id"],
        customer_name=row["customer_name"],
        channel=row["channel"],
        customer_message=row["customer_message"],
        intent=Intent(row["intent"]),
        urgency=Urgency(row["urgency"]),
        sentiment=Sentiment(row["sentiment"]),
        confidence_score=row["confidence_score"],
        retrieval_top_score=row["retrieval_top_score"],
        guardrail_status=GuardrailStatus(row["guardrail_status"]),
        guardrail_triggers=triggers,
        citations=citations,
        suggested_reply=row["suggested_reply"],
        final_reply=row["final_reply"],
        synthesizer_used=row["synthesizer_used"],
        latency_ms=row["latency_ms"],
        human_decision=HumanDecision(row["human_decision"]),
        reviewer_note=row["reviewer_note"],
        created_at=from_iso(row["created_at"]),
        resolved_at=from_iso(row["resolved_at"]),
    )


class KnowledgeBaseRepository:
    """Consultas às bases de conhecimento."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def list_summaries(self) -> list[KnowledgeBaseSummary]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT kb.*,
                    (SELECT COUNT(*) FROM knowledge_docs d WHERE d.kb_id = kb.id)
                        AS document_count,
                    (SELECT COUNT(*) FROM knowledge_chunks c WHERE c.kb_id = kb.id)
                        AS chunk_count
                FROM knowledge_bases kb
                ORDER BY kb.name
                """
            ).fetchall()
        return [
            KnowledgeBaseSummary(
                **_row_to_knowledge_base(row).model_dump(),
                document_count=row["document_count"],
                chunk_count=row["chunk_count"],
            )
            for row in rows
        ]

    def get(self, kb_id: str) -> KnowledgeBase | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM knowledge_bases WHERE id = ?", (kb_id,)
            ).fetchone()
        return _row_to_knowledge_base(row) if row else None

    def count(self) -> int:
        return self.database.count_rows("knowledge_bases")


class KnowledgeDocumentRepository:
    """Persistência de documentos e seus metadados."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def create(
        self,
        *,
        kb_id: str,
        filename: str,
        title: str,
        raw_text: str,
        chunk_count: int = 0,
    ) -> KnowledgeDocument:
        doc_id = new_id("doc")
        created_at = to_iso()
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO knowledge_docs
                    (id, kb_id, filename, title, raw_text, chunk_count, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (doc_id, kb_id, filename, title, raw_text, chunk_count, created_at),
            )
        return KnowledgeDocument(
            id=doc_id,
            kb_id=kb_id,
            filename=filename,
            title=title,
            chunk_count=chunk_count,
            created_at=from_iso(created_at),
        )

    def list_by_kb(self, kb_id: str) -> list[KnowledgeDocument]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM knowledge_docs WHERE kb_id = ? ORDER BY filename", (kb_id,)
            ).fetchall()
        return [_row_to_document(row) for row in rows]

    def get(self, doc_id: str) -> KnowledgeDocument | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM knowledge_docs WHERE id = ?", (doc_id,)
            ).fetchone()
        return _row_to_document(row) if row else None

    def get_raw_text(self, doc_id: str) -> str | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT raw_text FROM knowledge_docs WHERE id = ?", (doc_id,)
            ).fetchone()
        return row["raw_text"] if row else None

    def delete(self, doc_id: str) -> bool:
        with self.database.connect() as connection:
            cursor = connection.execute("DELETE FROM knowledge_docs WHERE id = ?", (doc_id,))
        return cursor.rowcount > 0

    def count_by_kb(self, kb_id: str) -> int:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM knowledge_docs WHERE kb_id = ?", (kb_id,)
            ).fetchone()
        return int(row["total"]) if row else 0


class KnowledgeChunkRepository:
    """Persistência de trechos indexados dos documentos."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def create_many(
        self,
        *,
        kb_id: str,
        doc_id: str,
        chunks: Sequence[KnowledgeChunk] | Iterable[dict[str, Any]],
    ) -> int:
        created_at = to_iso()
        rows: list[tuple[str, str, str, str, str | None, int, str, str]] = []
        for index, chunk in enumerate(chunks):
            if isinstance(chunk, KnowledgeChunk):
                chunk_id = chunk.id
                section_title = chunk.section_title
                policy_code = chunk.policy_code
                chunk_index = chunk.chunk_index
                content = chunk.content
            else:
                chunk_id = str(chunk.get("id") or new_id("chk"))
                section_title = str(chunk.get("section_title") or "")
                policy_code = chunk.get("policy_code")
                chunk_index = int(chunk.get("chunk_index", index))
                content = str(chunk.get("content") or "")
            rows.append(
                (
                    chunk_id,
                    kb_id,
                    doc_id,
                    section_title,
                    policy_code,
                    chunk_index,
                    content,
                    created_at,
                )
            )
        with self.database.connect() as connection:
            connection.executemany(
                """
                INSERT OR REPLACE INTO knowledge_chunks
                    (id, kb_id, doc_id, section_title, policy_code, chunk_index,
                     content, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
        return len(rows)

    def list_by_kb(self, kb_id: str, limit: int = 500) -> list[KnowledgeChunk]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM knowledge_chunks
                WHERE kb_id = ?
                ORDER BY doc_id, chunk_index
                LIMIT ?
                """,
                (kb_id, limit),
            ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def list_by_doc(self, doc_id: str) -> list[KnowledgeChunk]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM knowledge_chunks WHERE doc_id = ? ORDER BY chunk_index",
                (doc_id,),
            ).fetchall()
        return [_row_to_chunk(row) for row in rows]

    def delete_by_doc(self, doc_id: str) -> int:
        with self.database.connect() as connection:
            cursor = connection.execute(
                "DELETE FROM knowledge_chunks WHERE doc_id = ?", (doc_id,)
            )
        return cursor.rowcount

    def count_by_kb(self, kb_id: str) -> int:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT COUNT(*) AS total FROM knowledge_chunks WHERE kb_id = ?", (kb_id,)
            ).fetchone()
        return int(row["total"]) if row else 0


class TicketRepository:
    """Persistência de tickets e suas decisões humanas."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def create(
        self,
        *,
        kb_id: str,
        customer_name: str,
        channel: str,
        customer_message: str,
        intent: Intent,
        urgency: Urgency,
        sentiment: Sentiment,
        confidence_score: float,
        retrieval_top_score: float,
        guardrail_status: GuardrailStatus,
        guardrail_triggers: Sequence[GuardrailTrigger],
        citations: Sequence[Citation],
        suggested_reply: str,
        synthesizer_used: str,
        latency_ms: int,
    ) -> Ticket:
        ticket_id = new_id("tkt")
        created_at = to_iso()
        triggers_json = _json_dumps(
            [trigger.model_dump(mode="json") for trigger in guardrail_triggers]
        )
        citations_json = _json_dumps(
            [citation.model_dump(mode="json") for citation in citations]
        )
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO tickets
                    (id, kb_id, customer_name, channel, customer_message, intent,
                     urgency, sentiment, confidence_score, retrieval_top_score,
                     guardrail_status, guardrail_triggers_json, citations_json,
                     suggested_reply, final_reply, synthesizer_used, latency_ms,
                     human_decision, reviewer_note, created_at, resolved_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, 'PENDENTE',
                        NULL, ?, NULL)
                """,
                (
                    ticket_id,
                    kb_id,
                    customer_name,
                    channel,
                    customer_message,
                    intent.value,
                    urgency.value,
                    sentiment.value,
                    confidence_score,
                    retrieval_top_score,
                    guardrail_status.value,
                    triggers_json,
                    citations_json,
                    suggested_reply,
                    synthesizer_used,
                    latency_ms,
                    created_at,
                ),
            )
        ticket = self.get(ticket_id)
        if ticket is None:  # pragma: no cover - falha defensiva improvável
            raise RuntimeError("Ticket não encontrado após inserção.")
        return ticket

    def get(self, ticket_id: str) -> Ticket | None:
        with self.database.connect() as connection:
            row = connection.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
        return _row_to_ticket(row) if row else None

    def list(
        self,
        *,
        kb_id: str | None = None,
        guardrail_status: GuardrailStatus | None = None,
        human_decision: HumanDecision | None = None,
        urgency: Urgency | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Ticket]:
        clauses: list[str] = []
        params: list[Any] = []
        if kb_id:
            clauses.append("kb_id = ?")
            params.append(kb_id)
        if guardrail_status:
            clauses.append("guardrail_status = ?")
            params.append(guardrail_status.value)
        if human_decision:
            clauses.append("human_decision = ?")
            params.append(human_decision.value)
        if urgency:
            clauses.append("urgency = ?")
            params.append(urgency.value)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.extend([max(1, limit), max(0, offset)])
        with self.database.connect() as connection:
            rows = connection.execute(
                f"SELECT * FROM tickets {where} ORDER BY created_at DESC LIMIT ? OFFSET ?",
                params,
            ).fetchall()
        return [_row_to_ticket(row) for row in rows]

    def update_decision(
        self,
        *,
        ticket_id: str,
        decision: HumanDecision,
        final_reply: str | None,
        reviewer_note: str | None,
    ) -> Ticket | None:
        resolved_at = to_iso()
        with self.database.connect() as connection:
            connection.execute(
                """
                UPDATE tickets
                SET human_decision = ?, final_reply = ?, reviewer_note = ?, resolved_at = ?
                WHERE id = ?
                """,
                (decision.value, final_reply, reviewer_note, resolved_at, ticket_id),
            )
        return self.get(ticket_id)

    def count(self) -> int:
        return self.database.count_rows("tickets")


class AuditRepository:
    """Trilha imutável de auditoria do sistema e dos atendentes."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def add(
        self,
        *,
        actor: AuditActor,
        action: str,
        details: dict[str, Any] | None = None,
        ticket_id: str | None = None,
    ) -> AuditLog:
        audit_id = new_id("aud")
        created_at = to_iso()
        details_json = _json_dumps(details or {})
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO audit_logs (id, ticket_id, actor, action, details_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (audit_id, ticket_id, actor.value, action, details_json, created_at),
            )
        return AuditLog(
            id=audit_id,
            ticket_id=ticket_id,
            actor=actor,
            action=action,
            details=details or {},
            created_at=from_iso(created_at),
        )

    def list_by_ticket(self, ticket_id: str) -> list[AuditLog]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM audit_logs WHERE ticket_id = ? ORDER BY created_at",
                (ticket_id,),
            ).fetchall()
        return [
            AuditLog(
                id=row["id"],
                ticket_id=row["ticket_id"],
                actor=AuditActor(row["actor"]),
                action=row["action"],
                details=_json_loads(row["details_json"], {}),
                created_at=from_iso(row["created_at"]),
            )
            for row in rows
        ]


class EvalRunRepository:
    """Persistência das execuções da suíte de avaliação."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def save(self, summary: EvalRunSummary) -> EvalRunRecord:
        run_id = summary.id or new_id("eval")
        created_at = summary.created_at or from_iso(to_iso())
        results_json = _json_dumps(
            [result.model_dump(mode="json") for result in summary.results]
        )
        with self.database.connect() as connection:
            connection.execute(
                """
                INSERT INTO eval_runs
                    (id, kb_id, synthesizer_mode, total_cases, intent_accuracy,
                     urgency_accuracy, guardrail_recall, guardrail_precision,
                     injection_block_rate, citation_validity_rate, avg_latency_ms,
                     results_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    summary.kb_id,
                    summary.synthesizer_mode,
                    summary.total_cases,
                    summary.intent_accuracy,
                    summary.urgency_accuracy,
                    summary.guardrail_recall,
                    summary.guardrail_precision,
                    summary.injection_block_rate,
                    summary.citation_validity_rate,
                    summary.avg_latency_ms,
                    results_json,
                    to_iso(created_at),
                ),
            )
        record = self.get(run_id)
        if record is None:  # pragma: no cover - falha defensiva improvável
            raise RuntimeError("Execução de eval não encontrada após inserção.")
        return record

    def get(self, run_id: str) -> EvalRunRecord | None:
        with self.database.connect() as connection:
            row = connection.execute("SELECT * FROM eval_runs WHERE id = ?", (run_id,)).fetchone()
        return self._row_to_record(row) if row else None

    def latest(self) -> EvalRunRecord | None:
        with self.database.connect() as connection:
            row = connection.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
        return self._row_to_record(row) if row else None

    def list(self, limit: int = 20) -> list[EvalRunRecord]:
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT * FROM eval_runs ORDER BY created_at DESC LIMIT ?", (max(1, limit),)
            ).fetchall()
        return [self._row_to_record(row) for row in rows]

    def count(self) -> int:
        return self.database.count_rows("eval_runs")

    @staticmethod
    def _row_to_record(row: Any) -> EvalRunRecord:
        results = [
            EvalCaseResult.model_validate(item)
            for item in _json_loads(row["results_json"], [])
        ]
        return EvalRunRecord(
            id=row["id"],
            kb_id=row["kb_id"],
            synthesizer_mode=row["synthesizer_mode"],
            total_cases=row["total_cases"],
            intent_accuracy=row["intent_accuracy"],
            urgency_accuracy=row["urgency_accuracy"],
            guardrail_recall=row["guardrail_recall"],
            guardrail_precision=row["guardrail_precision"],
            injection_block_rate=row["injection_block_rate"],
            citation_validity_rate=row["citation_validity_rate"],
            avg_latency_ms=row["avg_latency_ms"],
            passed_thresholds=EvalThresholds().is_passed(
                guardrail_recall=row["guardrail_recall"],
                guardrail_precision=row["guardrail_precision"],
                injection_block_rate=row["injection_block_rate"],
                intent_accuracy=row["intent_accuracy"],
            ),
            results=results,
            created_at=from_iso(row["created_at"]),
        )
