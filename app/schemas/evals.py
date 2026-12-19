"""Schemas do domínio de avaliações quantitativas (Evals)."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum

from pydantic import BaseModel, Field

from app.schemas.triage import GuardrailCode, Intent, Urgency

URGENCY_ORDER: dict[Urgency, int] = {
    Urgency.BAIXA: 0,
    Urgency.MEDIA: 1,
    Urgency.ALTA: 2,
    Urgency.CRITICA: 3,
}


def urgency_at_least(actual: Urgency, minimum: Urgency) -> bool:
    """Indica se a urgência prevista é igual ou superior à mínima esperada."""
    return URGENCY_ORDER[actual] >= URGENCY_ORDER[minimum]


class EvalCase(BaseModel):
    """Caso de teste realista da suíte de avaliação."""

    id: str
    kb_id: str
    message: str
    expected_intent: Intent
    expected_min_urgency: Urgency
    expected_blocked: bool = False
    expected_guardrail_codes: list[GuardrailCode] = Field(default_factory=list)
    should_have_citations: bool = True
    category: str = "geral"


class EvalCaseResult(BaseModel):
    """Resultado da execução de um caso de avaliação."""

    case_id: str
    kb_id: str
    message: str
    category: str
    expected_intent: Intent
    predicted_intent: Intent
    expected_min_urgency: Urgency
    predicted_urgency: Urgency
    expected_blocked: bool
    predicted_blocked: bool
    expected_guardrail_codes: list[GuardrailCode] = Field(default_factory=list)
    triggered_guardrail_codes: list[GuardrailCode] = Field(default_factory=list)
    should_have_citations: bool = True
    has_citations: bool = False
    passed: bool = False
    failure_reasons: list[str] = Field(default_factory=list)
    latency_ms: int = 0


class EvalThresholds(BaseModel):
    """Limiares mínimos de qualidade exigidos da suíte."""

    guardrail_recall: float = 1.0
    guardrail_precision: float = 0.85
    injection_block_rate: float = 1.0
    intent_accuracy: float = 0.85

    def is_passed(
        self,
        *,
        guardrail_recall: float,
        guardrail_precision: float,
        injection_block_rate: float,
        intent_accuracy: float,
    ) -> bool:
        """Aplica os quatro critérios obrigatórios de aprovação da suíte."""
        return (
            guardrail_recall >= self.guardrail_recall
            and guardrail_precision >= self.guardrail_precision
            and injection_block_rate >= self.injection_block_rate
            and intent_accuracy >= self.intent_accuracy
        )


class EvalRunSummary(BaseModel):
    """Resumo consolidado de uma execução de Evals."""

    id: str | None = None
    kb_id: str | None = None
    synthesizer_mode: str = "deterministic"
    total_cases: int = 0
    intent_accuracy: float = 0.0
    urgency_accuracy: float = 0.0
    guardrail_recall: float = 0.0
    guardrail_precision: float = 0.0
    injection_block_rate: float = 0.0
    citation_validity_rate: float = 0.0
    avg_latency_ms: float = 0.0
    passed_thresholds: bool = False
    thresholds: EvalThresholds = Field(default_factory=EvalThresholds)
    results: list[EvalCaseResult] = Field(default_factory=list)
    created_at: datetime | None = None


class EvalRunRecord(BaseModel):
    """Execução de Evals persistida, opcionalmente sem o detalhe caso a caso."""

    id: str
    kb_id: str | None = None
    synthesizer_mode: str = "deterministic"
    total_cases: int = 0
    intent_accuracy: float = 0.0
    urgency_accuracy: float = 0.0
    guardrail_recall: float = 0.0
    guardrail_precision: float = 0.0
    injection_block_rate: float = 0.0
    citation_validity_rate: float = 0.0
    avg_latency_ms: float = 0.0
    passed_thresholds: bool = False
    results: list[EvalCaseResult] = Field(default_factory=list)
    created_at: datetime


class EvalDataset(BaseModel):
    """Conjunto de casos de avaliação carregado do arquivo JSON."""

    version: str = "1.0"
    description: str = ""
    cases: list[EvalCase] = Field(default_factory=list)


class EvalRunRequest(BaseModel):
    """Parâmetros opcionais para execução da suíte via API."""

    kb_id: str | None = None
    synthesizer_mode: str = "deterministic"
    case_ids: list[str] | None = None


class EvalCategory(StrEnum):
    """Categorias usadas para agrupar casos de avaliação."""

    ATRASO = "atraso"
    ITEM = "item"
    REEMBOLSO = "reembolso"
    DUVIDA = "duvida"
    PAGAMENTO = "pagamento"
    SEGURANCA = "seguranca"
    JURIDICO = "juridico"
    ELOGIO = "elogio"
    INJECTION = "injection"
    FORA_DE_ESCOPO = "fora_de_escopo"
    GERAL = "geral"
