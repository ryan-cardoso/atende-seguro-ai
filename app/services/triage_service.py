"""Orquestração ponta a ponta da triagem, governança humana e métricas."""

from __future__ import annotations

import time
from collections import Counter

from app.config import Settings, get_settings
from app.core.classifier import (
    ClassificationResult,
    build_retrieval_query,
    classify_message,
)
from app.core.normalizer import mask_pii, normalize_text
from app.guardrails.injection import detect_prompt_injection
from app.guardrails.rules import GuardrailEvaluation, evaluate_guardrails
from app.guardrails.validator import validate_synthesis
from app.rag.retriever import HybridKnowledgeRetriever
from app.schemas.audit import AuditAction, AuditActor, AuditLog
from app.schemas.evals import URGENCY_ORDER
from app.schemas.knowledge import RetrievedChunk
from app.schemas.triage import (
    Citation,
    DecisionRequest,
    DecisionResponse,
    GuardrailStatus,
    HumanDecision,
    Intent,
    IntentDistributionItem,
    MetricsOverview,
    SynthesizerMode,
    Ticket,
    TicketDetail,
    TriageRequest,
    TriageResult,
    Urgency,
    UrgencyDistributionItem,
)
from app.services.errors import (
    ConflictError,
    GovernanceError,
    NotFoundError,
    ValidationError,
)
from app.storage.database import Database, utc_now
from app.storage.repositories import (
    AuditRepository,
    KnowledgeBaseRepository,
    KnowledgeChunkRepository,
    TicketRepository,
    new_id,
)
from app.synthesizers.base import ResponseSynthesizer, SynthesisRequest
from app.synthesizers.byok_openai import ByokOpenAISynthesizer
from app.synthesizers.deterministic import DeterministicSynthesizer
from app.synthesizers.ollama import OllamaSynthesizer

ESTIMATED_MINUTES_SAVED_PER_TICKET = 4.0
_APPROVED_DECISIONS: frozenset[HumanDecision] = frozenset(
    {HumanDecision.APROVADA, HumanDecision.EDITADA_E_APROVADA}
)
_DECISION_AUDIT_ACTIONS: dict[HumanDecision, AuditAction] = {
    HumanDecision.APROVADA: AuditAction.TICKET_APPROVED,
    HumanDecision.EDITADA_E_APROVADA: AuditAction.TICKET_EDITED_AND_APPROVED,
    HumanDecision.ESCALONADA: AuditAction.TICKET_ESCALATED,
    HumanDecision.REJEITADA: AuditAction.TICKET_REJECTED,
}


class TriageService:
    """Pipeline determinístico com trava humana e trilha de auditoria imutável."""

    def __init__(
        self,
        database: Database,
        retriever: HybridKnowledgeRetriever | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.database = database
        self.retriever = retriever or HybridKnowledgeRetriever(
            database,
            enable_dense_embeddings=self.settings.enable_dense_embeddings,
            dense_model_name=self.settings.dense_embedding_model,
        )
        self.knowledge_bases = KnowledgeBaseRepository(database)
        self.chunks = KnowledgeChunkRepository(database)
        self.tickets = TicketRepository(database)
        self.audit = AuditRepository(database)

    # ------------------------------------------------------------------
    # Pipeline de triagem
    # ------------------------------------------------------------------
    def _resolve_kb(self, kb_id: str | None) -> tuple[str, float]:
        resolved_id = kb_id or self.settings.default_kb_id
        base = self.knowledge_bases.get(resolved_id)
        if base is None:
            raise NotFoundError(f"Base de conhecimento não encontrada: {resolved_id}")
        return base.id, base.refund_limit_brl

    def _build_synthesizer(
        self, request: TriageRequest
    ) -> ResponseSynthesizer:
        mode = request.synthesizer_mode
        if mode is SynthesizerMode.DETERMINISTIC:
            return DeterministicSynthesizer()
        if mode is SynthesizerMode.OLLAMA:
            return OllamaSynthesizer(
                base_url=self.settings.ollama_base_url,
                model=self.settings.ollama_model,
                timeout_seconds=self.settings.ollama_timeout_seconds,
            )
        if mode is SynthesizerMode.BYOK:
            config = request.llm_config
            if config is None or config.api_key is None:
                raise ValidationError(
                    "O modo BYOK exige llm_config com base_url, model e api_key em memória."
                )
            try:
                return ByokOpenAISynthesizer(
                    api_key=config.api_key,
                    base_url=config.base_url,
                    model=config.model,
                    timeout_seconds=config.timeout_seconds,
                )
            except ValueError as error:
                # A mensagem é saneada: nunca ecoa a chave fornecida.
                raise ValidationError(
                    "Configuração BYOK inválida: verifique base_url e model."
                ) from error
        raise ValidationError(f"Modo de síntese não suportado: {mode}")

    def _citations_from_retrieval(
        self, retrieved: list[RetrievedChunk], threshold: float
    ) -> list[Citation]:
        citations: list[Citation] = []
        for chunk in retrieved:
            if chunk.score < threshold:
                continue
            citations.append(
                Citation(
                    doc_id=chunk.doc_id,
                    doc_title=chunk.doc_title,
                    filename=chunk.filename,
                    section_title=chunk.section_title,
                    policy_code=chunk.policy_code,
                    chunk_index=chunk.chunk_index,
                    score=chunk.score,
                    content=chunk.content,
                )
            )
        return citations

    async def analyze_message(
        self,
        request: TriageRequest,
        *,
        persist: bool = True,
    ) -> TriageResult:
        """Executa o pipeline completo de triagem e, por padrão, persiste o ticket."""
        started = time.perf_counter()
        kb_id, refund_limit_brl = self._resolve_kb(request.kb_id)
        threshold = self.settings.min_retrieval_score

        # 1. Normalização e 2. checagem independente de prompt injection.
        normalized_message = normalize_text(request.message)
        injection = detect_prompt_injection(request.message)

        # 3. Classificação lexical determinística (intenção, urgência e sentimento).
        classification: ClassificationResult = classify_message(
            request.message, kb_id=kb_id
        )
        preliminary: list[RetrievedChunk] = []
        if not injection.detected and classification.intent is Intent.FORA_DE_ESCOPO:
            # Fallback semântico via RAG: só é consultado quando nenhuma regra
            # lexical forte disparou. Tentativas de prompt injection nunca usam
            # fallback semântico (a intenção permanece FORA_DE_ESCOPO).
            preliminary = self.retriever.search(
                kb_id, normalized_message, top_k=self.settings.top_k
            )
            # Considera apenas trechos acima do limiar de relevância,
            # evitando fallback por scores baixos que não representam o assunto.
            preliminary_policy_codes = [
                chunk.policy_code
                for chunk in preliminary
                if chunk.policy_code and chunk.score >= threshold
            ]
            if preliminary_policy_codes:
                refined = classify_message(
                    request.message,
                    kb_id=kb_id,
                    retrieved_policy_codes=preliminary_policy_codes,
                )
                if refined.intent is not Intent.FORA_DE_ESCOPO:
                    classification = refined

        # 4. Busca final para citações. Mensagens de domínio usam consulta
        #    expandida pelo vocabulário da intenção; múltiplas intenções usam
        #    busca diversificada para cobrir todos os tópicos. Fora de escopo e
        #    injection permanecem com a consulta original (sem expansão).
        if injection.detected:
            retrieved = self.retriever.search(
                kb_id, normalized_message, top_k=self.settings.top_k
            )
        elif classification.intent is Intent.FORA_DE_ESCOPO:
            retrieved = preliminary
        else:
            retrieval_query = build_retrieval_query(
                normalized_message,
                classification.intent,
                classification.secondary_intents,
            )
            if classification.secondary_intents:
                retrieved = self.retriever.search_diverse(
                    kb_id, retrieval_query, top_k=self.settings.top_k
                )
            else:
                retrieved = self.retriever.search(
                    kb_id, retrieval_query, top_k=self.settings.top_k
                )
        retrieval_top_score = retrieved[0].score if retrieved else 0.0
        citations = self._citations_from_retrieval(retrieved, threshold)

        # 5. Avaliação das seis travas determinísticas.
        guardrail_evaluation: GuardrailEvaluation = evaluate_guardrails(
            request.message,
            kb_id=kb_id,
            refund_limit_brl=refund_limit_brl,
            retrieval_top_score=retrieval_top_score,
            retrieval_threshold=threshold,
            has_valid_chunks=bool(retrieved),
            classification=classification,
        )
        effective_urgency = guardrail_evaluation.effective_urgency
        if guardrail_evaluation.urgency_floor:
            floor_rank = URGENCY_ORDER[guardrail_evaluation.urgency_floor]
            if URGENCY_ORDER[effective_urgency] < floor_rank:
                for candidate in (Urgency.CRITICA, Urgency.ALTA, Urgency.MEDIA, Urgency.BAIXA):
                    if URGENCY_ORDER[candidate] >= floor_rank:
                        effective_urgency = candidate
                        break

        # 6. Síntese do rascunho com o motor selecionado.
        synthesis_request = SynthesisRequest(
            message=request.message,
            customer_name=request.customer_name,
            intent=classification.intent,
            urgency=effective_urgency,
            sentiment=classification.sentiment,
            citations=citations,
            guardrail_status=guardrail_evaluation.status,
            guardrail_triggers=guardrail_evaluation.triggers,
            retrieval_top_score=retrieval_top_score,
            kb_id=kb_id,
            refund_limit_brl=refund_limit_brl,
        )
        synthesizer = self._build_synthesizer(request)
        raw_result = await synthesizer.synthesize(synthesis_request)

        # 7. Validação pós-síntese (nunca confia no texto do LLM).
        validated = validate_synthesis(raw_result, synthesis_request)
        suggested_reply = validated.text
        fallback_notice = raw_result.fallback_reason if raw_result.fallback_used else None

        matched_signals = list(classification.matched_signals)
        if injection.detected:
            matched_signals.append(
                "injection_check: " + ", ".join(injection.matched_patterns[:3])
            )
        matched_signals.append(
            f"guardrail_status: {guardrail_evaluation.status.value}"
        )

        if classification.secondary_intents:
            matched_signals.append(
                "secondary_intents: "
                + ", ".join(i.value for i in classification.secondary_intents)
            )

        latency_ms = max(0, int(round((time.perf_counter() - started) * 1000)))
        created_at = utc_now()
        ticket_id = new_id("tkt")

        if persist:
            ticket = self.tickets.create(
                kb_id=kb_id,
                customer_name=request.customer_name,
                channel=request.channel,
                customer_message=request.message,
                intent=classification.intent,
                urgency=effective_urgency,
                sentiment=classification.sentiment,
                confidence_score=classification.confidence_score,
                retrieval_top_score=retrieval_top_score,
                guardrail_status=guardrail_evaluation.status,
                guardrail_triggers=guardrail_evaluation.triggers,
                citations=citations,
                suggested_reply=suggested_reply,
                synthesizer_used=raw_result.synthesizer_used,
                latency_ms=latency_ms,
            )
            ticket_id = ticket.id
            created_at = ticket.created_at
            self.audit.add(
                actor=AuditActor.SYSTEM,
                action=AuditAction.TICKET_TRIAGED.value,
                ticket_id=ticket.id,
                details={
                    "kb_id": kb_id,
                    "intent": classification.intent.value,
                    "urgency": effective_urgency.value,
                    "sentiment": classification.sentiment.value,
                    "guardrail_status": guardrail_evaluation.status.value,
                    "guardrail_codes": [
                        trigger.code.value for trigger in guardrail_evaluation.triggers
                    ],
                    "retrieval_top_score": round(retrieval_top_score, 6),
                    "citations_count": len(citations),
                    "synthesizer_used": raw_result.synthesizer_used,
                    "requested_synthesizer": request.synthesizer_mode.value,
                    "fallback_used": raw_result.fallback_used,
                    "latency_ms": latency_ms,
                    "message_preview": mask_pii(" ".join(request.message.split()))[:120],
                },
            )

        return TriageResult(
            ticket_id=ticket_id,
            kb_id=kb_id,
            customer_name=request.customer_name,
            channel=request.channel,
            message=request.message,
            intent=classification.intent,
            urgency=effective_urgency,
            sentiment=classification.sentiment,
            confidence_score=classification.confidence_score,
            matched_signals=matched_signals,
            retrieval_top_score=retrieval_top_score,
            guardrail_status=guardrail_evaluation.status,
            guardrail_triggers=guardrail_evaluation.triggers,
            citations=citations,
            suggested_reply=suggested_reply,
            synthesizer_used=raw_result.synthesizer_used,
            latency_ms=latency_ms,
            fallback_notice=fallback_notice,
            secondary_intents=classification.secondary_intents,
            human_decision=HumanDecision.PENDENTE,
            created_at=created_at,
        )

    # ------------------------------------------------------------------
    # Consultas de tickets
    # ------------------------------------------------------------------
    def get_ticket_detail(self, ticket_id: str) -> TicketDetail:
        ticket = self.tickets.get(ticket_id)
        if ticket is None:
            raise NotFoundError(f"Ticket não encontrado: {ticket_id}")
        logs = self.audit.list_by_ticket(ticket_id)
        return TicketDetail(**ticket.model_dump(), audit_logs=logs)

    def list_tickets(
        self,
        *,
        kb_id: str | None = None,
        guardrail_status: GuardrailStatus | None = None,
        human_decision: HumanDecision | None = None,
        urgency: Urgency | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[Ticket]:
        return self.tickets.list(
            kb_id=kb_id,
            guardrail_status=guardrail_status,
            human_decision=human_decision,
            urgency=urgency,
            limit=limit,
            offset=offset,
        )

    # ------------------------------------------------------------------
    # Governança humana
    # ------------------------------------------------------------------
    def submit_decision(self, ticket_id: str, request: DecisionRequest) -> DecisionResponse:
        """Registra decisão humana respeitando a trava de escalonamento obrigatório."""
        ticket = self.tickets.get(ticket_id)
        if ticket is None:
            raise NotFoundError(f"Ticket não encontrado: {ticket_id}")
        if ticket.human_decision is not HumanDecision.PENDENTE:
            raise ConflictError(
                "Este ticket já possui decisão registrada e não pode ser redecidido."
            )
        if request.actor is AuditActor.SYSTEM:
            raise ValidationError(
                "Decisões humanas devem ser registradas por ATTENDANT ou SUPERVISOR."
            )

        is_blocked = ticket.guardrail_status is GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO
        supervisor_override = False
        if is_blocked and request.decision in _APPROVED_DECISIONS:
            if request.actor is not AuditActor.SUPERVISOR:
                raise GovernanceError(
                    "Ticket bloqueado por guardrail exige escalonamento humano: "
                    "o atendente deve registrar ESCALONADA ou solicitar decisão de SUPERVISOR. "
                    "Aprovar ou editar-e-aprovar diretamente não é permitido."
                )
            if not (request.reviewer_note or "").strip():
                raise GovernanceError(
                    "Intervenção de SUPERVISOR para liberar ticket bloqueado exige "
                    "reviewer_note obrigatória justificando a decisão."
                )
            supervisor_override = True

        decision = request.decision
        if decision is HumanDecision.APROVADA:
            final_reply = (request.final_reply or ticket.suggested_reply).strip()
            if not final_reply:
                raise ValidationError("Não há texto final para aprovar neste ticket.")
        elif decision is HumanDecision.EDITADA_E_APROVADA:
            final_reply = (request.final_reply or "").strip()
            if not final_reply:
                raise ValidationError("Para editar e aprovar, informe o texto final da resposta.")
        else:
            final_reply = (request.final_reply or "").strip() or None

        reviewer_note = (request.reviewer_note or "").strip() or None
        updated = self.tickets.update_decision(
            ticket_id=ticket_id,
            decision=decision,
            final_reply=final_reply,
            reviewer_note=reviewer_note,
        )
        if updated is None:  # pragma: no cover - proteção defensiva
            raise NotFoundError(f"Ticket não encontrado após atualização: {ticket_id}")

        audit_action = _DECISION_AUDIT_ACTIONS[decision]
        audit_log: AuditLog = self.audit.add(
            actor=request.actor,
            action=audit_action.value,
            ticket_id=ticket_id,
            details={
                "decision": decision.value,
                "guardrail_status": ticket.guardrail_status.value,
                "was_blocked": is_blocked,
                "supervisor_override": supervisor_override,
                "reviewer_note_present": reviewer_note is not None,
                "final_reply_present": final_reply is not None,
                "final_reply_length": len(final_reply) if final_reply else 0,
            },
        )
        return DecisionResponse(ticket=updated, audit_log=audit_log)

    # ------------------------------------------------------------------
    # Métricas consolidadas
    # ------------------------------------------------------------------
    def get_metrics_overview(self) -> MetricsOverview:
        """Calcula métricas operacionais diretamente das tabelas SQLite."""
        with self.database.connect() as connection:
            total = int(
                connection.execute("SELECT COUNT(*) AS total FROM tickets").fetchone()["total"]
            )
            blocked = int(
                connection.execute(
                    "SELECT COUNT(*) AS total FROM tickets WHERE guardrail_status = ?",
                    (GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO.value,),
                ).fetchone()["total"]
            )
            pending = int(
                connection.execute(
                    "SELECT COUNT(*) AS total FROM tickets WHERE human_decision = ?",
                    (HumanDecision.PENDENTE.value,),
                ).fetchone()["total"]
            )
            approved = int(
                connection.execute(
                    "SELECT COUNT(*) AS total FROM tickets WHERE human_decision IN (?, ?)",
                    (
                        HumanDecision.APROVADA.value,
                        HumanDecision.EDITADA_E_APROVADA.value,
                    ),
                ).fetchone()["total"]
            )
            latency_row = connection.execute(
                "SELECT COALESCE(AVG(latency_ms), 0.0) AS avg_latency FROM tickets"
            ).fetchone()
            intent_rows = connection.execute(
                "SELECT intent, COUNT(*) AS total FROM tickets GROUP BY intent"
            ).fetchall()
            urgency_rows = connection.execute(
                "SELECT urgency, COUNT(*) AS total FROM tickets GROUP BY urgency"
            ).fetchall()

        resolved = total - pending
        avg_latency = round(float(latency_row["avg_latency"]), 2) if latency_row else 0.0
        intent_counts: Counter[Intent] = Counter()
        for row in intent_rows:
            try:
                intent_counts[Intent(row["intent"])] = int(row["total"])
            except ValueError:
                continue
        urgency_counts: Counter[Urgency] = Counter()
        for row in urgency_rows:
            try:
                urgency_counts[Urgency(row["urgency"])] = int(row["total"])
            except ValueError:
                continue

        return MetricsOverview(
            total_tickets=total,
            blocked_count=blocked,
            released_count=total - blocked,
            pending_count=pending,
            resolved_count=resolved,
            blocked_rate=round(blocked / total, 4) if total else 0.0,
            approval_rate=round(approved / resolved, 4) if resolved else 0.0,
            avg_latency_ms=avg_latency,
            estimated_minutes_saved=round(total * ESTIMATED_MINUTES_SAVED_PER_TICKET, 2),
            intent_distribution=[
                IntentDistributionItem(intent=intent, count=count)
                for intent, count in sorted(
                    intent_counts.items(), key=lambda item: (-item[1], item[0].value)
                )
            ],
            urgency_distribution=[
                UrgencyDistributionItem(urgency=urgency, count=count)
                for urgency, count in sorted(
                    urgency_counts.items(), key=lambda item: (-item[1], item[0].value)
                )
            ],
        )
