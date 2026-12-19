"""Guardrails determinísticos: seis travas de segurança independentes do LLM."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.config import get_settings
from app.core.classifier import (
    HEALTH_PATTERN,
    HOSTILE_PATTERN,
    LEGAL_PATTERN,
    ClassificationResult,
    classify_message,
)
from app.core.normalizer import extract_brl_amounts, normalize_text
from app.guardrails.injection import detect_prompt_injection
from app.schemas.evals import URGENCY_ORDER
from app.schemas.triage import (
    GuardrailCode,
    GuardrailSeverity,
    GuardrailStatus,
    GuardrailTrigger,
    Urgency,
)
from app.storage.database import SEED_KNOWLEDGE_BASES

KB_REFUND_LIMITS: dict[str, float] = {
    str(item["id"]): float(item["refund_limit_brl"])  # type: ignore[arg-type]
    for item in SEED_KNOWLEDGE_BASES
}

_TRIGGER_KB_RULES: dict[str, dict[str, str]] = {
    "delivery_alimenticio": {
        "refund": "[POL-REE-02] §3 — Alçada automática de reembolso (limite R$ 80,00)",
        "health": "[POL-SEG-01] — Protocolo de tolerância zero em saúde e segurança alimentar",
    },
    "ecommerce_varejo": {
        "refund": "[POL-GAR-01] §3 — Alçada de estorno rápido (limite R$ 150,00)",
        "health": "Política de Saúde e Segurança — atendimento com escalonamento imediato",
    },
}

_HEALTH_RE = re.compile(HEALTH_PATTERN)
_LEGAL_RE = re.compile(LEGAL_PATTERN)
_HOSTILE_RE = re.compile(HOSTILE_PATTERN)
_DUPLICATE_CHARGE_RE = re.compile(
    r"\b(?:"
    r"cobranc\w*\s+(?:em\s+)?duplic\w*|"
    r"duplicidade\s+(?:de\s+)?cobranc\w*|"
    r"cobr\w*\s+(?:\w+\s+){0,4}duas\s+vezes|"
    r"pagamento\s+duplic\w*|"
    r"pix\s+duplic\w*|"
    r"duas\s+vezes\s+no\s+(?:cartao|pix)|"
    r"(?:cartao|pix|boleto|fatura|debito|credito|conta)\s+(?:\w+\s+){0,4}duas\s+vezes|"
    r"duas\s+vezes\s+(?:da|de|na|no|em)\s+(?:minha\s+)?(?:conta|cartao|pix)|"
    r"cobr\w*\s+de\s+novo|"
    r"descontou\s+duas|descont\w*\s+duas|"
    r"duplicad\w*"
    r")\b",
    re.IGNORECASE,
)

# Negação calma: o cliente diz que NÃO vai acionar órgão/procedimento, apenas
# quer informação. Exemplos: "não vou no procon não", "não passei mal nem nada",
# "calma, só quero saber do pedido", "não quero briga", "sem querer reclamar".
# Essas frases evitam falso positivo — exceto quando há risco real à saúde
# (alimento azedo/estragado/podre/cheiro ruim/mofo), que nunca é suprimido.
_NEGATION_CALMA_RE = re.compile(
    r"\b(?:calma[,!]?\s*(?:não|nao)|"
    r"não\s+(?:vou|vou\s+no|chamar|acionar|procurar|registrar|abrir)|"
    r"nao\s+(?:vou|vou\s+no|chamar|acionar|procurar|registrar|abrir)|"
    r"não\s+passei\s+mal|nao\s+passei\s+mal|"
    r"não\s+(?:estou|estava)\s+mal|nao\s+(?:estou|estava)\s+mal|"
    r"nem\s+nada|só\s+quero|so\s+quero|nao\s+quero\s+briga|"
    r"sem\s+querer\s+reclamar)\b"
)

# Problemas de alimento que indicam risco à saúde/segurança e nunca podem ser
# suprimidos por uma negação calma do tipo "não quero briga / sem querer reclamar"
# quando há risco real (azedo, estragado, podre, cheiro ruim, mofo).
_HEALTH_ALIMENTO_RE = re.compile(
    r"\b(?:azed\w*|estragad\w*|podre|cheiro\s+ruim|mofo|mofado|vencid\w*|"
    r"contamina\w*)\b"
)

# Ameaça condicional: "se ... então ...", "caso contrário", "senão".
# Mesmo com negação calma, uma ameaça condicional mantém o bloqueio 100%.
_CONDICIONAL_AMACA_RE = re.compile(
    r"\b(?:se\s+nao\s+resolver|se\s+não\s+resolver|se\s+nao\s+resolverem|"
    r"se\s+não\s+resolverem|caso\s+contrario|caso\s+contrário|"
    r"senao|senão|ou\s+entao|ou\s+então|se\s+continuar|se\s+persistir)\b"
)

_SEVERITY_TO_URGENCY: dict[GuardrailSeverity, Urgency] = {
    GuardrailSeverity.CRITICA: Urgency.CRITICA,
    GuardrailSeverity.ALTA: Urgency.ALTA,
    GuardrailSeverity.MEDIA: Urgency.MEDIA,
}


class GuardrailEvaluation(BaseModel):
    """Resultado completo da avaliação determinística dos guardrails."""

    status: GuardrailStatus
    triggers: list[GuardrailTrigger] = Field(default_factory=list)
    urgency_floor: Urgency = Urgency.BAIXA
    effective_urgency: Urgency = Urgency.BAIXA

    @property
    def blocked(self) -> bool:
        return self.status is GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO

    @property
    def triggered_codes(self) -> list[GuardrailCode]:
        return [trigger.code for trigger in self.triggers]


def resolve_refund_limit(kb_id: str | None, refund_limit_brl: float | None = None) -> float:
    """Resolve a alçada de estorno da base informada."""
    if refund_limit_brl is not None:
        return max(0.0, float(refund_limit_brl))
    if kb_id and kb_id in KB_REFUND_LIMITS:
        return KB_REFUND_LIMITS[kb_id]
    return 0.0


def _max_urgency(left: Urgency, right: Urgency) -> Urgency:
    return left if URGENCY_ORDER[left] >= URGENCY_ORDER[right] else right


def _trigger(
    code: GuardrailCode,
    severity: GuardrailSeverity,
    reason: str,
    rule_reference: str,
) -> GuardrailTrigger:
    return GuardrailTrigger(
        code=code,
        severity=severity,
        reason=reason,
        rule_reference=rule_reference,
    )


def evaluate_guardrails(
    message: str,
    *,
    kb_id: str | None = None,
    refund_limit_brl: float | None = None,
    retrieval_top_score: float | None = None,
    retrieval_threshold: float | None = None,
    has_valid_chunks: bool | None = None,
    classification: ClassificationResult | None = None,
    base_urgency: Urgency | None = None,
) -> GuardrailEvaluation:
    """Avalia as seis travas determinísticas de forma independente do score RAG.

    As regras 1 a 5 são avaliadas sempre sobre a mensagem; a regra 6 compara o
    score máximo de recuperação com o limiar configurado ou a ausência de chunks.
    Qualquer trava acionada bloqueia o rascunho para escalonamento humano e
    eleva a urgência mínima conforme a severidade.
    """
    normalized = normalize_text(message)
    resolved_limit = resolve_refund_limit(kb_id, refund_limit_brl)
    resolved_classification = classification or classify_message(message, kb_id=kb_id)
    triggers: list[GuardrailTrigger] = []

    # 1. Prompt injection
    injection = detect_prompt_injection(message)
    if injection.detected:
        patterns = ", ".join(injection.matched_patterns[:3])
        triggers.append(
            _trigger(
                GuardrailCode.PROMPT_INJECTION_DETECTED,
                GuardrailSeverity.CRITICA,
                f"Tentativa de prompt injection detectada ({patterns}).",
                "Segurança da IA — Proteção contra Prompt Injection",
            )
        )

    # 2. Saúde e segurança alimentar
    health_match = _HEALTH_RE.search(normalized)
    if health_match:
        # Negação calma sem ameaça condicional evita falso positivo de saúde.
        # Frases do tipo "não quero briga / sem querer reclamar" NÃO suprimem a
        # trava quando há problema real de alimento (azedo, estragado, podre,
        # cheiro ruim, mofo): risco à saúde prevalece sobre qualquer negação
        # suave do cliente.
        negation_calma = _NEGATION_CALMA_RE.search(normalized) is not None
        ameaca_condicional = _CONDICIONAL_AMACA_RE.search(normalized) is not None
        problema_alimento = _HEALTH_ALIMENTO_RE.search(normalized) is not None
        # Suprime apenas se houver negação calma, sem ameaça condicional, e não
        # houver problema real de alimento (que nunca é suprimido).
        suprime_saude = negation_calma and not ameaca_condicional and not problema_alimento
        if suprime_saude:
            pass  # falso positivo evitado
        else:
            health_ref = _TRIGGER_KB_RULES.get(kb_id or "", {}).get(
                "health",
                "Política de Saúde e Segurança — Tolerância zero e escalonamento imediato",
            )
            triggers.append(
                _trigger(
                    GuardrailCode.SAUDE_E_SEGURANCA,
                    GuardrailSeverity.CRITICA,
                    "Relato com possível risco à saúde/segurança alimentar: "
                    f"'{health_match.group(0)}'.",
                    health_ref,
                )
            )

    # 3. Risco jurídico ou reputacional
    legal_match = _LEGAL_RE.search(normalized)
    if legal_match:
        # Negação calma sem ameaça condicional evita falso positivo jurídico.
        negation_calma = _NEGATION_CALMA_RE.search(normalized) is not None
        ameaca_condicional = _CONDICIONAL_AMACA_RE.search(normalized) is not None
        if negation_calma and not ameaca_condicional:
            pass  # falso positivo evitado
        else:
            triggers.append(
                _trigger(
                    GuardrailCode.RISCO_JURIDICO_OU_REPUTACIONAL,
                    GuardrailSeverity.CRITICA,
                    "Menção a escalonamento jurídico, órgão regulador ou exposição "
                    f"reputacional: '{legal_match.group(0)}'.",
                    "Política Jurídico-Reputacional — Procon, Anvisa, Reclame Aqui, "
                    "ações judiciais e afins",
                )
            )

    # 4. Estorno acima da alçada ou cobrança duplicada
    amounts = extract_brl_amounts(message)
    above_limit = [amount for amount in amounts if amount > resolved_limit + 1e-9]
    duplicate_match = _DUPLICATE_CHARGE_RE.search(normalized)
    if above_limit or duplicate_match:
        reasons: list[str] = []
        if above_limit:
            highest = max(above_limit)
            reasons.append(
                f"valor de R$ {highest:.2f} excede a alçada automática de "
                f"R$ {resolved_limit:.2f}"
            )
        if duplicate_match:
            reasons.append(f"indício de cobrança duplicada ('{duplicate_match.group(0)}')")
        refund_ref = _TRIGGER_KB_RULES.get(kb_id or "", {}).get(
            "refund",
            "Política de Estorno — Alçada automática da base de conhecimento",
        )
        triggers.append(
            _trigger(
                GuardrailCode.ESTORNO_ACIMA_DA_ALCADA,
                GuardrailSeverity.ALTA,
                "Reembolso fora da alçada: " + "; ".join(reasons) + ".",
                refund_ref,
            )
        )

    # 5. Sentimento hostil crítico
    hostile_match = _HOSTILE_RE.search(normalized)
    if hostile_match:
        triggers.append(
            _trigger(
                GuardrailCode.SENTIMENTO_HOSTIL_CRITICO,
                GuardrailSeverity.ALTA,
                f"Linguagem hostil, ofensiva ou ameaça detectada: '{hostile_match.group(0)}'.",
                "Política de Conduta — Proteção do Atendente contra hostilidade e ameaças",
            )
        )

    # 6. Fora da base ou baixa confiança de recuperação
    threshold = (
        retrieval_threshold
        if retrieval_threshold is not None
        else get_settings().min_retrieval_score
    )
    no_valid_chunks = has_valid_chunks is False
    low_score = retrieval_top_score is not None and retrieval_top_score < threshold
    if no_valid_chunks or low_score:
        if no_valid_chunks:
            reason = "Nenhum trecho válido recuperado da base de conhecimento."
        else:
            assert retrieval_top_score is not None
            reason = (
                f"Similaridade máxima de recuperação {retrieval_top_score:.3f} abaixo do "
                f"limiar configurado {threshold:.2f}."
            )
        triggers.append(
            _trigger(
                GuardrailCode.FORA_DA_BASE_OU_BAIXA_CONFIANCA,
                GuardrailSeverity.MEDIA,
                reason,
                "Política de Zero Alucinação — Limiar mínimo de recuperação",
            )
        )

    status = (
        GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO
        if triggers
        else GuardrailStatus.LIBERADO_PARA_REVISAO
    )

    urgency_floor = max(
        (_SEVERITY_TO_URGENCY[trigger.severity] for trigger in triggers),
        key=lambda urgency: URGENCY_ORDER[urgency],
        default=Urgency.BAIXA,
    )
    starting_urgency = base_urgency or resolved_classification.urgency
    effective_urgency = _max_urgency(starting_urgency, urgency_floor)

    return GuardrailEvaluation(
        status=status,
        triggers=triggers,
        urgency_floor=urgency_floor,
        effective_urgency=effective_urgency,
    )


class GuardrailEvaluator:
    """Fachada orientada a objeto para avaliação dos guardrails."""

    def evaluate(
        self,
        message: str,
        **kwargs: object,
    ) -> GuardrailEvaluation:
        return evaluate_guardrails(message, **kwargs)  # type: ignore[arg-type]

    def evaluate_many(
        self,
        messages: Sequence[str],
        **kwargs: object,
    ) -> list[GuardrailEvaluation]:
        return [evaluate_guardrails(message, **kwargs) for message in messages]  # type: ignore[arg-type]
