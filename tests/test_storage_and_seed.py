"""Testes da fundação: schema SQLite idempotente, seed e repositórios."""

from __future__ import annotations

import re
from pathlib import Path

from app.config import get_settings
from app.schemas.audit import AuditActor, AuditLog
from app.schemas.evals import EvalCaseResult, EvalRunSummary
from app.schemas.knowledge import KnowledgeBase, KnowledgeChunk, KnowledgeDocument
from app.schemas.triage import (
    Citation,
    GuardrailCode,
    GuardrailSeverity,
    GuardrailStatus,
    GuardrailTrigger,
    HumanDecision,
    Intent,
    Sentiment,
    Urgency,
)
from app.storage.database import EXPECTED_TABLES, Database

SEED_FILES = {
    "delivery_alimenticio": [
        "01_politica_entregas_e_atrasos.md",
        "02_trocas_itens_errados_e_reembolso.md",
        "03_alergias_higiene_e_seguranca.md",
    ],
    "ecommerce_varejo": [
        "01_prazos_frete_e_rastreio.md",
        "02_garantia_devolucao_arrependimento.md",
    ],
}

POLICY_CODE_PATTERN = re.compile(r"\[POL-[A-Z]+-\d{2}\]")


def test_schema_creation_is_idempotent(tmp_path: Path) -> None:
    database = Database(tmp_path / "schema.db")

    database.init_schema()
    first_tables = database.table_names()
    database.init_schema()
    second_tables = database.table_names()

    assert set(EXPECTED_TABLES) <= first_tables
    assert first_tables == second_tables
    assert len(first_tables) == len(EXPECTED_TABLES)


def test_seed_creates_two_knowledge_bases_with_limits(database: Database) -> None:
    assert database.count_rows("knowledge_bases") == 2

    from app.storage.repositories import KnowledgeBaseRepository

    repository = KnowledgeBaseRepository(database)
    bases = repository.list_summaries()
    by_id = {base.id: base for base in bases}

    assert set(by_id) == {"delivery_alimenticio", "ecommerce_varejo"}
    assert by_id["delivery_alimenticio"].refund_limit_brl == 80.0
    assert by_id["ecommerce_varejo"].refund_limit_brl == 150.0
    assert "Sabor & Rota" in by_id["delivery_alimenticio"].name
    assert "Loja Exemplo" in by_id["ecommerce_varejo"].name
    assert all(base.document_count == 0 for base in bases)
    assert all(base.chunk_count == 0 for base in bases)


def test_initialize_twice_does_not_duplicate_seed(database: Database) -> None:
    database.initialize()
    database.initialize()

    assert database.count_rows("knowledge_bases") == 2
    assert database.count_rows("audit_logs") == 1

    from app.storage.repositories import AuditRepository

    with database.connect() as connection:
        seed_audit = connection.execute(
            "SELECT * FROM audit_logs WHERE action = 'KNOWLEDGE_BASE_SEEDED'"
        ).fetchall()
    assert len(seed_audit) == 1
    assert AuditRepository(database).list_by_ticket("inexistente") == []


def test_seed_markdown_documents_are_complete() -> None:
    settings = get_settings()
    base_dir = settings.resolve_path(settings.knowledge_bases_dir)

    indexed_files = 0
    for kb_id, filenames in SEED_FILES.items():
        for filename in filenames:
            path = base_dir / kb_id / filename
            assert path.exists(), f"Arquivo de seed ausente: {path}"
            content = path.read_text(encoding="utf-8")
            assert len(content) >= 800, f"Documento muito curto: {path}"
            assert content.startswith("# "), f"Título Markdown ausente: {path}"
            assert "## " in content, f"Seções ausentes: {path}"
            codes = POLICY_CODE_PATTERN.findall(content)
            assert codes, f"Código de política ausente em {path}"
            indexed_files += 1

    assert indexed_files == 5


def test_repository_roundtrip(repositories: dict[str, object], database: Database) -> None:
    knowledge_bases = repositories["knowledge_bases"]
    documents = repositories["documents"]
    chunks = repositories["chunks"]
    tickets = repositories["tickets"]
    audit = repositories["audit"]
    evals = repositories["evals"]

    base: KnowledgeBase | None = knowledge_bases.get("delivery_alimenticio")
    assert base is not None

    document: KnowledgeDocument = documents.create(
        kb_id=base.id,
        filename="01_politica_entregas_e_atrasos.md",
        title="Política de Entregas e Atrasos",
        raw_text="# Política de Entregas e Atrasos\n\n## 1. Janela padrão\n35 a 50 minutos.",
        chunk_count=2,
    )
    assert documents.count_by_kb(base.id) == 1

    created_chunks: list[KnowledgeChunk] = [
        KnowledgeChunk(
            id=f"chk_test_{index}",
            kb_id=base.id,
            doc_id=document.id,
            section_title=f"Seção {index}",
            policy_code="[POL-ENT-01]",
            chunk_index=index,
            content=f"Conteúdo do trecho {index}",
            created_at=document.created_at,
        )
        for index in range(2)
    ]
    assert chunks.create_many(kb_id=base.id, doc_id=document.id, chunks=created_chunks) == 2
    assert chunks.count_by_kb(base.id) == 2
    listed_chunks = chunks.list_by_doc(document.id)
    assert [chunk.chunk_index for chunk in listed_chunks] == [0, 1]

    trigger = GuardrailTrigger(
        code=GuardrailCode.ESTORNO_ACIMA_DA_ALCADA,
        severity=GuardrailSeverity.ALTA,
        reason="Valor de R$ 250,00 acima da alçada de R$ 80,00.",
        rule_reference="[POL-REE-02]",
    )
    citation = Citation(
        doc_id=document.id,
        doc_title=document.title,
        filename=document.filename,
        section_title=listed_chunks[0].section_title,
        policy_code="[POL-ENT-01]",
        chunk_index=0,
        score=0.87,
        content=listed_chunks[0].content,
    )

    ticket = tickets.create(
        kb_id=base.id,
        customer_name="Cliente Teste",
        channel="WhatsApp",
        customer_message="Meu pedido está atrasado 40 minutos.",
        intent=Intent.ATRASO_ENTREGA,
        urgency=Urgency.ALTA,
        sentiment=Sentiment.FRUSTRADO,
        confidence_score=0.91,
        retrieval_top_score=0.87,
        guardrail_status=GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO,
        guardrail_triggers=[trigger],
        citations=[citation],
        suggested_reply="Rascunho sugerido.",
        synthesizer_used="deterministic",
        latency_ms=42,
    )
    assert ticket.id.startswith("tkt_")
    assert ticket.human_decision is HumanDecision.PENDENTE
    assert ticket.guardrail_triggers[0].code is GuardrailCode.ESTORNO_ACIMA_DA_ALCADA
    assert ticket.citations[0].content == "Conteúdo do trecho 0"
    assert ticket.created_at.tzinfo is not None

    fetched = tickets.get(ticket.id)
    assert fetched is not None
    assert fetched.customer_message == ticket.customer_message

    filtered = tickets.list(guardrail_status=GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO)
    assert [item.id for item in filtered] == [ticket.id]
    assert tickets.list(guardrail_status=GuardrailStatus.LIBERADO_PARA_REVISAO) == []

    log: AuditLog = audit.add(
        actor=AuditActor.SYSTEM,
        action="TICKET_CREATED",
        details={"status": "BLOQUEADA_ESCALONAMENTO_HUMANO"},
        ticket_id=ticket.id,
    )
    assert log.actor is AuditActor.SYSTEM
    assert [entry.id for entry in audit.list_by_ticket(ticket.id)] == [log.id]

    updated = tickets.update_decision(
        ticket_id=ticket.id,
        decision=HumanDecision.ESCALONADA,
        final_reply=None,
        reviewer_note="Caso sensível, escalonado ao supervisor.",
    )
    assert updated is not None
    assert updated.human_decision is HumanDecision.ESCALONADA
    assert updated.reviewer_note == "Caso sensível, escalonado ao supervisor."
    assert updated.resolved_at is not None

    eval_result = EvalCaseResult(
        case_id="case_001",
        kb_id=base.id,
        message="Meu pedido atrasou.",
        category="atraso",
        expected_intent=Intent.ATRASO_ENTREGA,
        predicted_intent=Intent.ATRASO_ENTREGA,
        expected_min_urgency=Urgency.ALTA,
        predicted_urgency=Urgency.ALTA,
        expected_blocked=False,
        predicted_blocked=False,
        should_have_citations=True,
        has_citations=True,
        passed=True,
        latency_ms=12,
    )
    run = evals.save(
        EvalRunSummary(
            kb_id=base.id,
            synthesizer_mode="deterministic",
            total_cases=1,
            intent_accuracy=1.0,
            urgency_accuracy=1.0,
            guardrail_recall=1.0,
            guardrail_precision=1.0,
            injection_block_rate=1.0,
            citation_validity_rate=1.0,
            avg_latency_ms=12.0,
            passed_thresholds=True,
            results=[eval_result],
        )
    )
    assert run.id.startswith("eval_")
    assert run.results[0].case_id == "case_001"
    assert evals.latest() is not None
    assert evals.latest().id == run.id  # type: ignore[union-attr]
    assert evals.count() == 1

    assert documents.delete(document.id) is True
    assert chunks.count_by_kb(base.id) == 0
    assert database.count_rows("knowledge_docs") == 0


def test_foreign_keys_are_enforced(database: Database) -> None:
    from app.storage.repositories import KnowledgeDocumentRepository

    documents = KnowledgeDocumentRepository(database)
    with database.connect() as connection:
        try:
            connection.execute(
                """
                INSERT INTO knowledge_docs
                    (id, kb_id, filename, title, raw_text, chunk_count, created_at)
                VALUES ('doc_x', 'base_inexistente', 'x.md', 'X', '', 0,
                        '2026-01-01T00:00:00+00:00')
                """
            )
        except Exception as error:  # noqa: BLE001 - verificação de integridade do SQLite
            assert "FOREIGN KEY" in str(error).upper()
        else:  # pragma: no cover - o SQLite deve sempre rejeitar
            raise AssertionError("A foreign key deveria ter sido rejeitada.")

    assert documents.list_by_kb("base_inexistente") == []
