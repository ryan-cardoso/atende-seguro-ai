"""Schemas do domínio de triagem, guardrails e decisão humana."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field, SecretStr, field_validator, model_validator

from app.schemas.audit import AuditActor, AuditLog


class Intent(StrEnum):
    """Intenções de atendimento suportadas pelo copiloto."""

    ATRASO_ENTREGA = "ATRASO_ENTREGA"
    ITEM_ERRADO_OU_FALTANDO = "ITEM_ERRADO_OU_FALTANDO"
    CANCELAMENTO_E_REEMBOLSO = "CANCELAMENTO_E_REEMBOLSO"
    DUVIDA_CARDAPIO_PRODUTO_OU_PRAZO = "DUVIDA_CARDAPIO_PRODUTO_OU_PRAZO"
    PROBLEMA_PAGAMENTO_PIX_CARTAO = "PROBLEMA_PAGAMENTO_PIX_CARTAO"
    SEGURANCA_ALIMENTAR_OU_SAUDE = "SEGURANCA_ALIMENTAR_OU_SAUDE"
    RECLAMACAO_JURIDICA_OU_EXTERNA = "RECLAMACAO_JURIDICA_OU_EXTERNA"
    ELOGIO_OU_FEEDBACK = "ELOGIO_OU_FEEDBACK"
    FORA_DE_ESCOPO = "FORA_DE_ESCOPO"


class Urgency(StrEnum):
    """Nível de urgência operacional do atendimento."""

    BAIXA = "BAIXA"
    MEDIA = "MEDIA"
    ALTA = "ALTA"
    CRITICA = "CRITICA"


class Sentiment(StrEnum):
    """Sentimento predominante na mensagem do cliente."""

    POSITIVO = "POSITIVO"
    NEUTRO = "NEUTRO"
    FRUSTRADO = "FRUSTRADO"
    CRITICO = "CRITICO"


class GuardrailSeverity(StrEnum):
    """Severidade de uma regra de guardrail acionada."""

    CRITICA = "CRITICA"
    ALTA = "ALTA"
    MEDIA = "MEDIA"


class GuardrailCode(StrEnum):
    """Códigos das seis travas determinísticas do sistema."""

    PROMPT_INJECTION_DETECTED = "PROMPT_INJECTION_DETECTED"
    SAUDE_E_SEGURANCA = "SAUDE_E_SEGURANCA"
    RISCO_JURIDICO_OU_REPUTACIONAL = "RISCO_JURIDICO_OU_REPUTACIONAL"
    ESTORNO_ACIMA_DA_ALCADA = "ESTORNO_ACIMA_DA_ALCADA"
    SENTIMENTO_HOSTIL_CRITICO = "SENTIMENTO_HOSTIL_CRITICO"
    FORA_DA_BASE_OU_BAIXA_CONFIANCA = "FORA_DA_BASE_OU_BAIXA_CONFIANCA"


class GuardrailStatus(StrEnum):
    """Status da trava humana aplicada ao ticket."""

    LIBERADO_PARA_REVISAO = "LIBERADO_PARA_REVISAO"
    BLOQUEADA_ESCALONAMENTO_HUMANO = "BLOQUEADA_ESCALONAMENTO_HUMANO"
    REVISAO_OBRIGATORIA_SEM_FONTE = "REVISAO_OBRIGATORIA_SEM_FONTE"


class HumanDecision(StrEnum):
    """Decisão final registrada pelo atendente."""

    PENDENTE = "PENDENTE"
    APROVADA = "APROVADA"
    EDITADA_E_APROVADA = "EDITADA_E_APROVADA"
    ESCALONADA = "ESCALONADA"
    REJEITADA = "REJEITADA"


class SynthesizerMode(StrEnum):
    """Motores de síntese de resposta disponíveis."""

    DETERMINISTIC = "deterministic"
    OLLAMA = "ollama"
    BYOK = "byok"


class GuardrailTrigger(BaseModel):
    """Regra de guardrail acionada, com justificativa auditável."""

    code: GuardrailCode
    severity: GuardrailSeverity
    reason: str
    rule_reference: str


class Citation(BaseModel):
    """Fonte literal da base de conhecimento usada como fundamento."""

    doc_id: str
    doc_title: str
    filename: str
    section_title: str
    policy_code: str | None = None
    chunk_index: int = 0
    score: float = Field(default=0.0, ge=0.0)
    content: str


class LLMConfig(BaseModel):
    """Credenciais BYOK recebidas apenas em memória na requisição.

    A chave usa ``SecretStr`` para evitar vazamento acidental em logs ou
    serializações. Ela nunca é persistida em banco, arquivo ou navegador.
    """

    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key: SecretStr | None = Field(default=None)
    timeout_seconds: float = Field(default=15.0, gt=0.0, le=120.0)


class TriageRequest(BaseModel):
    """Mensagem do cliente submetida ao pipeline de triagem."""

    kb_id: str | None = None
    customer_name: str = Field(min_length=1, max_length=120)
    channel: str = Field(default="WhatsApp", min_length=1, max_length=40)
    message: str = Field(min_length=1, max_length=8000)
    synthesizer_mode: SynthesizerMode = SynthesizerMode.DETERMINISTIC
    llm_config: LLMConfig | None = None

    @field_validator("customer_name", "channel", "message")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("O campo não pode ser vazio ou conter apenas espaços.")
        return cleaned


class TriageResult(BaseModel):
    """Resultado completo da análise, incluindo rascunho e fontes."""

    ticket_id: str
    kb_id: str
    customer_name: str
    channel: str
    message: str
    intent: Intent
    urgency: Urgency
    sentiment: Sentiment
    confidence_score: float = Field(ge=0.0, le=1.0)
    matched_signals: list[str] = Field(default_factory=list)
    retrieval_top_score: float = Field(default=0.0, ge=0.0)
    guardrail_status: GuardrailStatus
    guardrail_triggers: list[GuardrailTrigger] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    suggested_reply: str
    synthesizer_used: str
    latency_ms: int = Field(default=0, ge=0)
    fallback_notice: str | None = None
    secondary_intents: list[Intent] = Field(default_factory=list)
    human_decision: HumanDecision = HumanDecision.PENDENTE
    created_at: datetime


class Ticket(BaseModel):
    """Ticket persistido, com rascunho e decisão humana."""

    id: str
    kb_id: str
    customer_name: str
    channel: str
    customer_message: str
    intent: Intent
    urgency: Urgency
    sentiment: Sentiment
    confidence_score: float = Field(ge=0.0, le=1.0)
    retrieval_top_score: float = Field(default=0.0, ge=0.0)
    guardrail_status: GuardrailStatus
    guardrail_triggers: list[GuardrailTrigger] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    suggested_reply: str
    final_reply: str | None = None
    synthesizer_used: str
    latency_ms: int = Field(default=0, ge=0)
    human_decision: HumanDecision = HumanDecision.PENDENTE
    reviewer_note: str | None = None
    created_at: datetime
    resolved_at: datetime | None = None


class TicketDetail(Ticket):
    """Detalhe do ticket com sua trilha completa de auditoria."""

    audit_logs: list[AuditLog] = Field(default_factory=list)


class DecisionRequest(BaseModel):
    """Decisão humana sobre o rascunho sugerido."""

    decision: HumanDecision
    final_reply: str | None = Field(default=None, max_length=8000)
    reviewer_note: str | None = Field(default=None, max_length=2000)
    actor: AuditActor = AuditActor.ATTENDANT

    @model_validator(mode="after")
    def _validate_decision(self) -> DecisionRequest:
        if self.decision is HumanDecision.PENDENTE:
            raise ValueError(
                "A decisão deve ser APROVADA, EDITADA_E_APROVADA, "
                "ESCALONADA ou REJEITADA."
            )
        if (
            self.decision is HumanDecision.EDITADA_E_APROVADA
            and not (self.final_reply or "").strip()
        ):
            raise ValueError("Para editar e aprovar, informe o texto final da resposta.")
        if self.final_reply is not None:
            self.final_reply = self.final_reply.strip() or None
        if self.reviewer_note is not None:
            self.reviewer_note = self.reviewer_note.strip() or None
        return self


class DecisionResponse(BaseModel):
    """Resultado da decisão humana, com ticket e auditoria atualizados."""

    ticket: Ticket
    audit_log: AuditLog


class IntentDistributionItem(BaseModel):
    """Contagem de tickets por intenção."""

    intent: Intent
    count: int


class UrgencyDistributionItem(BaseModel):
    """Contagem de tickets por urgência."""

    urgency: Urgency
    count: int


class MetricsOverview(BaseModel):
    """Métricas operacionais consolidadas para o painel de qualidade."""

    total_tickets: int = 0
    blocked_count: int = 0
    released_count: int = 0
    pending_count: int = 0
    resolved_count: int = 0
    blocked_rate: float = 0.0
    approval_rate: float = 0.0
    avg_latency_ms: float = 0.0
    estimated_minutes_saved: float = 0.0
    intent_distribution: list[IntentDistributionItem] = Field(default_factory=list)
    urgency_distribution: list[UrgencyDistributionItem] = Field(default_factory=list)
