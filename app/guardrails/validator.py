"""Validador determinístico pós-síntese: trava humana e promessas indevidas."""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel, Field

from app.core.normalizer import extract_brl_amounts, normalize_text, strip_accents
from app.guardrails.rules import resolve_refund_limit
from app.schemas.triage import Citation, GuardrailCode, GuardrailStatus, GuardrailTrigger
from app.synthesizers.base import SynthesisRequest, SynthesisResult

HUMAN_REVIEW_PREFIX = (
    "⚠️ [TRAVA HUMANA ATIVADA — REVISÃO E ENVIO MANUAL OBRIGATÓRIOS]\n"
    "Rascunho retido para escalonamento humano. Não envie ao cliente sem aprovação "
    "do atendimento responsável.\n\n"
)
_HUMAN_MARKER = "[TRAVA HUMANA ATIVADA"

VALIDATION_NOTICE = (
    "⚠️ [RESPOSTA AJUSTADA PELO VALIDADOR PÓS-SÍNTESE] "
    "Promessas fora da alçada ou das políticas citadas foram removidas. "
    "Encaminhe o caso para aprovação de supervisor antes de confirmar valores."
)
_SAFE_FALLBACK_REPLY = (
    "Não posso confirmar essa condição sem aprovação humana. O caso foi encaminhado "
    "para análise e revisão do atendimento responsável."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•\d.)]+\s*")
_PERCENT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*(?:%|por\s+cento\b)")
_PROMISE_RE = re.compile(
    r"\b(?:vou|vamos|irei|iremos|posso|podemos|pode|podera|poderao|"
    r"garantimos|garanto|garantid[oa]s?|aprovad[oa]s?|autorizad[oa]s?|"
    r"conced\w*|reembolsar|estornar|confirmo|confirmad[oa]s?|oferecemos|"
    r"tem\s+direito|tera\s+direito|recebera|vai\s+receber|"
    r"sera\s+(?:reembolsad|estornad)\w*)\b"
)
_NEGATED_PROMISE_RE = re.compile(
    r"\b(?:nao\s+(?:vou|vamos|posso|podemos|irei|iremos|pode|garantimos|"
    r"aprovamos|autorizamos)|nunca\s+(?:vou|vamos|podemos|garantimos)|"
    r"proibid\w*|vedad\w*|nao\s+e\s+permitid\w*)\b"
)
_FINANCIAL_STEMS: tuple[str, ...] = (
    "estorn",
    "reembols",
    "cupom",
    "descont",
    "credito",
    "restitui",
    "devoluc",
)
_PROHIBITIVE_CODES = frozenset(
    {
        GuardrailCode.SAUDE_E_SEGURANCA,
        GuardrailCode.RISCO_JURIDICO_OU_REPUTACIONAL,
    }
)


class ValidationResult(BaseModel):
    """Resultado da validação pós-síntese."""

    reply: str
    modified: bool = False
    violations: list[str] = Field(default_factory=list)
    requires_human_review: bool = False

    @property
    def text(self) -> str:
        return self.reply


def _extract_percentages(text: str) -> list[float]:
    normalized = strip_accents(text).lower()
    values: list[float] = []
    for match in _PERCENT_RE.finditer(normalized):
        raw = match.group(1).replace(",", ".")
        try:
            values.append(round(float(raw), 4))
        except ValueError:
            continue
    return values


def _citation_texts(citations: Sequence[Citation]) -> list[str]:
    return [
        f"{citation.policy_code or ''} {citation.section_title} {citation.content}"
        for citation in citations
    ]


def _split_sentences(text: str) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    parts = _SENTENCE_SPLIT_RE.split(cleaned)
    return [part.strip() for part in parts if part.strip()]


def _has_promise(normalized_sentence: str) -> bool:
    if _NEGATED_PROMISE_RE.search(normalized_sentence):
        return False
    return bool(_PROMISE_RE.search(normalized_sentence))


def _financial_stems(normalized_sentence: str) -> list[str]:
    return [stem for stem in _FINANCIAL_STEMS if stem in normalized_sentence]


def _sentence_violations(
    sentence: str,
    *,
    cited_text_norm: str,
    cited_amounts: set[float],
    cited_percentages: set[float],
    limit: float,
    trigger_codes: frozenset[GuardrailCode],
) -> list[str]:
    normalized = normalize_text(sentence)
    if not normalized:
        return []
    normalized = _BULLET_PREFIX_RE.sub("", normalized).strip()
    if not normalized:
        return []
    grounded = bool(cited_text_norm) and normalized in cited_text_norm

    violations: list[str] = []
    amounts = extract_brl_amounts(sentence)
    percentages = _extract_percentages(sentence)
    stems = _financial_stems(normalized)
    has_promise = _has_promise(normalized)
    financial_context = bool(stems) or bool(amounts) or bool(percentages)

    for amount in amounts:
        rounded = round(amount, 2)
        if rounded > limit + 1e-9 and (has_promise or financial_context):
            violations.append(
                f"Valor prometido R$ {rounded:.2f} excede a alçada da base "
                f"(R$ {limit:.2f})."
            )
        elif has_promise and rounded not in cited_amounts:
            violations.append(
                f"Valor prometido R$ {rounded:.2f} não consta nas políticas citadas."
            )

    for percentage in percentages:
        if (has_promise or "descont" in stems) and percentage not in cited_percentages:
            label = f"{percentage:g}%"
            violations.append(
                f"Percentual prometido de {label} não consta nas políticas citadas."
            )

    if has_promise and not grounded:
        if trigger_codes & _PROHIBITIVE_CODES and financial_context:
            violations.append(
                "Promessa financeira incompatível com trava de saúde/segurança "
                "ou risco jurídico."
            )
        for stem in stems:
            if stem not in cited_text_norm:
                violations.append(
                    f"Promessa de '{stem}' sem respaldo nas políticas citadas."
                )

    # Remove duplicatas preservando a ordem.
    return list(dict.fromkeys(violations))


def validate_reply(
    reply: str,
    *,
    guardrail_status: GuardrailStatus = GuardrailStatus.LIBERADO_PARA_REVISAO,
    guardrail_triggers: Sequence[GuardrailTrigger] = (),
    kb_id: str | None = None,
    refund_limit_brl: float | None = None,
    citations: Sequence[Citation] = (),
) -> ValidationResult:
    """Valida e saneia uma resposta gerada antes da revisão humana."""
    limit = resolve_refund_limit(kb_id, refund_limit_brl)
    citation_texts = _citation_texts(citations)
    cited_text_norm = normalize_text(" ".join(citation_texts))
    cited_amounts = {
        round(amount, 2)
        for text in citation_texts
        for amount in extract_brl_amounts(text)
    }
    cited_percentages = {
        round(percentage, 4)
        for text in citation_texts
        for percentage in _extract_percentages(text)
    }
    trigger_codes = frozenset(trigger.code for trigger in guardrail_triggers)

    original_reply = reply.strip()
    sentences = _split_sentences(original_reply)
    violations: list[str] = []
    kept: list[str] = []
    for sentence in sentences:
        sentence_issues = _sentence_violations(
            sentence,
            cited_text_norm=cited_text_norm,
            cited_amounts=cited_amounts,
            cited_percentages=cited_percentages,
            limit=limit,
            trigger_codes=trigger_codes,
        )
        if sentence_issues:
            violations.extend(sentence_issues)
        else:
            kept.append(sentence)

    unique_violations = list(dict.fromkeys(violations))
    result_reply = original_reply
    modified = False
    if unique_violations:
        base_text = " ".join(kept).strip()
        if base_text:
            result_reply = f"{base_text}\n\n{VALIDATION_NOTICE}"
        else:
            result_reply = f"{_SAFE_FALLBACK_REPLY}\n\n{VALIDATION_NOTICE}"
        modified = True

    requires_human_review = (
        modified or guardrail_status is not GuardrailStatus.LIBERADO_PARA_REVISAO
    )
    if guardrail_status is not GuardrailStatus.LIBERADO_PARA_REVISAO:
        if not result_reply.strip():
            result_reply = _SAFE_FALLBACK_REPLY
            modified = True
        if not result_reply.startswith(HUMAN_REVIEW_PREFIX):
            result_reply = f"{HUMAN_REVIEW_PREFIX}{result_reply}"
            modified = True

    return ValidationResult(
        reply=result_reply,
        modified=modified,
        violations=unique_violations,
        requires_human_review=requires_human_review,
    )


def validate_synthesis(result: SynthesisResult, request: SynthesisRequest) -> SynthesisResult:
    """Aplica a validação pós-síntese a um ``SynthesisResult`` usando o pedido."""
    validation = validate_reply(
        result.text,
        guardrail_status=request.guardrail_status,
        guardrail_triggers=request.guardrail_triggers,
        kb_id=request.kb_id,
        refund_limit_brl=request.refund_limit_brl,
        citations=request.citations,
    )
    return result.model_copy(update={"text": validation.reply})


class PostSynthesisValidator:
    """Fachada orientada a objeto do validador pós-síntese."""

    def validate(self, reply: str, **kwargs: object) -> ValidationResult:
        return validate_reply(reply, **kwargs)  # type: ignore[arg-type]

    def validate_result(
        self, result: SynthesisResult, request: SynthesisRequest
    ) -> SynthesisResult:
        return validate_synthesis(result, request)
