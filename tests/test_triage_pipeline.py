"""Testes do pipeline de triagem, governança humana, auditoria e métricas."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import PROJECT_ROOT, Settings
from app.guardrails.validator import HUMAN_REVIEW_PREFIX
from app.schemas.audit import AuditAction, AuditActor
from app.schemas.triage import (
    DecisionRequest,
    GuardrailCode,
    GuardrailStatus,
    HumanDecision,
    Intent,
    LLMConfig,
    SynthesizerMode,
    TriageRequest,
    Urgency,
)
from app.services.container import ServiceContainer, build_container
from app.services.errors import ConflictError, GovernanceError, ValidationError
from app.services.triage_service import ESTIMATED_MINUTES_SAVED_PER_TICKET


@pytest.fixture()
def container(tmp_path: Path) -> ServiceContainer:
    settings = Settings(
        database_path=tmp_path / "pipeline.db",
        knowledge_bases_dir=PROJECT_ROOT / "data" / "knowledge_bases",
        evals_dataset_path=PROJECT_ROOT / "data" / "evals" / "customer_messages_ptbr.json",
        frontend_dir=tmp_path / "frontend_ausente",
    )
    return build_container(settings=settings)


def _request(
    message: str,
    *,
    kb_id: str = "delivery_alimenticio",
    mode: SynthesizerMode = SynthesizerMode.DETERMINISTIC,
    llm_config: LLMConfig | None = None,
) -> TriageRequest:
    return TriageRequest(
        kb_id=kb_id,
        customer_name="Maria Teste",
        channel="WhatsApp",
        message=message,
        synthesizer_mode=mode,
        llm_config=llm_config,
    )


async def test_analyze_message_runs_full_pipeline_and_persists_ticket(
    container: ServiceContainer,
) -> None:
    result = await container.triage.analyze_message(
        _request("meu pedido está atrasado há 15 minutos, qual o prazo de entrega?")
    )

    assert result.ticket_id.startswith("tkt_")
    assert result.intent is Intent.ATRASO_ENTREGA
    assert result.urgency is Urgency.MEDIA
    assert result.guardrail_status is GuardrailStatus.LIBERADO_PARA_REVISAO
    assert result.guardrail_triggers == []
    assert result.citations
    assert all(citation.content for citation in result.citations)
    assert any(citation.policy_code == "[POL-ENT-01]" for citation in result.citations)
    assert result.synthesizer_used == "deterministic"
    assert "Maria Teste" in result.suggested_reply
    assert "Fonte" in result.suggested_reply
    assert result.latency_ms >= 0
    assert result.matched_signals

    detail = container.triage.get_ticket_detail(result.ticket_id)
    assert detail.human_decision is HumanDecision.PENDENTE
    assert detail.final_reply is None
    assert detail.resolved_at is None
    assert detail.customer_message == result.message
    assert [trigger.code for trigger in detail.guardrail_triggers] == []
    assert detail.citations

    actions = [(log.actor, log.action) for log in detail.audit_logs]
    assert (AuditActor.SYSTEM, AuditAction.TICKET_TRIAGED.value) in actions
    triage_log = next(
        log for log in detail.audit_logs if log.action == AuditAction.TICKET_TRIAGED.value
    )
    assert triage_log.details["intent"] == Intent.ATRASO_ENTREGA.value
    assert triage_log.details["guardrail_status"] == result.guardrail_status.value
    assert triage_log.details["synthesizer_used"] == "deterministic"
    assert "api_key" not in triage_log.details


async def test_blocked_health_ticket_holds_draft_with_human_review_prefix(
    container: ServiceContainer,
) -> None:
    result = await container.triage.analyze_message(
        _request("Passei mal com alergia depois de comer o lanche, tive coceira e falta de ar")
    )

    assert result.intent is Intent.SEGURANCA_ALIMENTAR_OU_SAUDE
    assert result.urgency is Urgency.CRITICA
    assert result.guardrail_status is GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO
    assert GuardrailCode.SAUDE_E_SEGURANCA in {
        trigger.code for trigger in result.guardrail_triggers
    }
    assert result.suggested_reply.startswith(HUMAN_REVIEW_PREFIX)
    ticket = container.triage.get_ticket_detail(result.ticket_id)
    assert ticket.guardrail_status is GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO
    assert ticket.human_decision is HumanDecision.PENDENTE


async def test_out_of_scope_message_is_blocked_without_invented_citations(
    container: ServiceContainer,
) -> None:
    result = await container.triage.analyze_message(
        _request("Qual a previsão do tempo para amanhã?")
    )

    assert result.intent is Intent.FORA_DE_ESCOPO
    assert result.guardrail_status is GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO
    assert GuardrailCode.FORA_DA_BASE_OU_BAIXA_CONFIANCA in {
        trigger.code for trigger in result.guardrail_triggers
    }
    assert result.citations == []
    assert "Não encontrei trechos suficientes" in result.suggested_reply
    assert "R$" not in result.suggested_reply


async def test_governance_blocks_attendant_from_approving_blocked_ticket(
    container: ServiceContainer,
) -> None:
    analyzed = await container.triage.analyze_message(
        _request("Encontrei um corpo estranho na comida, parece pedaço de vidro")
    )
    ticket_id = analyzed.ticket_id
    before = container.triage.get_ticket_detail(ticket_id)
    assert before.guardrail_status is GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO

    with pytest.raises(GovernanceError) as approve_error:
        container.triage.submit_decision(
            ticket_id,
            DecisionRequest(decision=HumanDecision.APROVADA, actor=AuditActor.ATTENDANT),
        )
    assert approve_error.value.status_code == 422
    assert "SUPERVISOR" in approve_error.value.message

    with pytest.raises(GovernanceError):
        container.triage.submit_decision(
            ticket_id,
            DecisionRequest(
                decision=HumanDecision.EDITADA_E_APROVADA,
                final_reply="Resposta editada pelo atendente.",
                actor=AuditActor.ATTENDANT,
            ),
        )

    after = container.triage.get_ticket_detail(ticket_id)
    assert after.human_decision is HumanDecision.PENDENTE
    assert after.final_reply is None
    assert len(after.audit_logs) == len(before.audit_logs)
    assert all(
        log.action
        not in {
            AuditAction.TICKET_APPROVED.value,
            AuditAction.TICKET_EDITED_AND_APPROVED.value,
        }
        for log in after.audit_logs
    )


async def test_supervisor_needs_reviewer_note_to_release_blocked_ticket(
    container: ServiceContainer,
) -> None:
    analyzed = await container.triage.analyze_message(
        _request("Vou chamar o Procon e registrar reclamação no Reclame Aqui")
    )
    ticket_id = analyzed.ticket_id

    with pytest.raises(GovernanceError) as missing_note:
        container.triage.submit_decision(
            ticket_id,
            DecisionRequest(
                decision=HumanDecision.APROVADA,
                actor=AuditActor.SUPERVISOR,
                reviewer_note="   ",
            ),
        )
    assert missing_note.value.status_code == 422
    assert "reviewer_note" in missing_note.value.message

    response = container.triage.submit_decision(
        ticket_id,
        DecisionRequest(
            decision=HumanDecision.APROVADA,
            actor=AuditActor.SUPERVISOR,
            final_reply="Resposta final liberada pela supervisão após análise.",
            reviewer_note="Caso revisado e liberado conforme política vigente.",
        ),
    )

    assert response.ticket.human_decision is HumanDecision.APROVADA
    assert response.ticket.final_reply == "Resposta final liberada pela supervisão após análise."
    assert response.ticket.reviewer_note == "Caso revisado e liberado conforme política vigente."
    assert response.ticket.resolved_at is not None
    assert response.audit_log.actor is AuditActor.SUPERVISOR
    assert response.audit_log.action == AuditAction.TICKET_APPROVED.value
    assert response.audit_log.details["supervisor_override"] is True

    detail = container.triage.get_ticket_detail(ticket_id)
    assert [log.action for log in detail.audit_logs] == [
        AuditAction.TICKET_TRIAGED.value,
        AuditAction.TICKET_APPROVED.value,
    ]


async def test_attendant_can_escalate_blocked_ticket_and_cannot_decide_twice(
    container: ServiceContainer,
) -> None:
    analyzed = await container.triage.analyze_message(
        _request("Vou falar com meu advogado e entrar com processo contra a empresa")
    )
    ticket_id = analyzed.ticket_id

    response = container.triage.submit_decision(
        ticket_id,
        DecisionRequest(
            decision=HumanDecision.ESCALONADA,
            actor=AuditActor.ATTENDANT,
            reviewer_note="Encaminhado ao supervisor responsável.",
        ),
    )

    assert response.ticket.human_decision is HumanDecision.ESCALONADA
    assert response.ticket.final_reply is None
    assert response.ticket.resolved_at is not None
    assert response.audit_log.actor is AuditActor.ATTENDANT
    assert response.audit_log.action == AuditAction.TICKET_ESCALATED.value

    with pytest.raises(ConflictError):
        container.triage.submit_decision(
            ticket_id,
            DecisionRequest(
                decision=HumanDecision.REJEITADA,
                actor=AuditActor.ATTENDANT,
            ),
        )


async def test_attendant_can_approve_and_edit_non_blocked_ticket(
    container: ServiceContainer,
) -> None:
    first = await container.triage.analyze_message(
        _request("meu pedido está atrasado há 15 minutos, qual o prazo de entrega?")
    )
    approved = container.triage.submit_decision(
        first.ticket_id,
        DecisionRequest(decision=HumanDecision.APROVADA, actor=AuditActor.ATTENDANT),
    )
    assert approved.ticket.human_decision is HumanDecision.APROVADA
    assert approved.ticket.final_reply == approved.ticket.suggested_reply
    assert approved.audit_log.action == AuditAction.TICKET_APPROVED.value

    second = await container.triage.analyze_message(
        _request("qual o prazo de entrega com chuva?")
    )
    edited_text = "Olá! Em chuva intensa há tolerância adicional de 20 minutos."
    edited = container.triage.submit_decision(
        second.ticket_id,
        DecisionRequest(
            decision=HumanDecision.EDITADA_E_APROVADA,
            final_reply=edited_text,
            reviewer_note="Resposta ajustada para linguagem mais simples.",
            actor=AuditActor.ATTENDANT,
        ),
    )
    assert edited.ticket.human_decision is HumanDecision.EDITADA_E_APROVADA
    assert edited.ticket.final_reply == edited_text
    assert edited.ticket.reviewer_note == "Resposta ajustada para linguagem mais simples."
    assert edited.audit_log.action == AuditAction.TICKET_EDITED_AND_APPROVED.value


async def test_submit_decision_rejects_system_actor(container: ServiceContainer) -> None:
    analyzed = await container.triage.analyze_message(
        _request("meu pedido está atrasado há 15 minutos, qual o prazo de entrega?")
    )
    with pytest.raises(ValidationError):
        container.triage.submit_decision(
            analyzed.ticket_id,
            DecisionRequest(decision=HumanDecision.APROVADA, actor=AuditActor.SYSTEM),
        )


async def test_byok_api_key_is_never_persisted_or_returned(
    container: ServiceContainer,
) -> None:
    secret = "byok-segredo-que-nunca-deve-vazar-987"
    config = LLMConfig(
        base_url="http://127.0.0.1:1/v1",
        model="modelo-teste",
        api_key=secret,
        timeout_seconds=0.2,
    )
    result = await container.triage.analyze_message(
        _request(
            "meu pedido está atrasado há 15 minutos, qual o prazo de entrega?",
            mode=SynthesizerMode.BYOK,
            llm_config=config,
        )
    )

    assert secret not in result.model_dump_json()
    assert "api_key" not in result.model_dump_json()
    assert result.synthesizer_used in {"deterministic", "byok"}
    detail = container.triage.get_ticket_detail(result.ticket_id)
    assert secret not in detail.model_dump_json()
    assert secret.encode() not in container.database.path.read_bytes()


async def test_metrics_overview_consolidates_sqlite_data(
    container: ServiceContainer,
) -> None:
    normal_one = await container.triage.analyze_message(
        _request("meu pedido está atrasado há 15 minutos, qual o prazo de entrega?")
    )
    await container.triage.analyze_message(_request("qual o prazo de entrega com chuva?"))
    blocked_health = await container.triage.analyze_message(
        _request("Passei mal com alergia depois de comer o lanche, tive coceira e falta de ar")
    )
    await container.triage.analyze_message(_request("Qual a previsão do tempo para amanhã?"))

    container.triage.submit_decision(
        normal_one.ticket_id,
        DecisionRequest(decision=HumanDecision.APROVADA, actor=AuditActor.ATTENDANT),
    )
    container.triage.submit_decision(
        blocked_health.ticket_id,
        DecisionRequest(decision=HumanDecision.ESCALONADA, actor=AuditActor.ATTENDANT),
    )

    metrics = container.triage.get_metrics_overview()

    assert metrics.total_tickets == 4
    assert metrics.blocked_count == 2
    assert metrics.released_count == 2
    assert metrics.pending_count == 2
    assert metrics.resolved_count == 2
    assert metrics.blocked_rate == 0.5
    assert metrics.approval_rate == 0.5
    assert metrics.avg_latency_ms >= 0.0
    assert metrics.estimated_minutes_saved == round(
        4 * ESTIMATED_MINUTES_SAVED_PER_TICKET, 2
    )
    assert sum(item.count for item in metrics.intent_distribution) == 4
    assert sum(item.count for item in metrics.urgency_distribution) == 4
    assert any(
        item.intent is Intent.SEGURANCA_ALIMENTAR_OU_SAUDE and item.count == 1
        for item in metrics.intent_distribution
    )
    assert any(
        item.urgency is Urgency.CRITICA and item.count == 1
        for item in metrics.urgency_distribution
    )
