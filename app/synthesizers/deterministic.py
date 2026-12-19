"""Sintetizador determinístico offline, estritamente fiel aos trechos recuperados."""

from __future__ import annotations

from app.schemas.triage import Intent, Sentiment
from app.synthesizers.base import (
    ResponseSynthesizer,
    SynthesisRequest,
    SynthesisResult,
)

_EMPATHY_BY_INTENT: dict[Intent, str] = {
    Intent.ATRASO_ENTREGA: "Entendemos a preocupação com o atraso do seu pedido.",
    Intent.ITEM_ERRADO_OU_FALTANDO: (
        "Lamentamos que o pedido não tenha chegado conforme solicitado."
    ),
    Intent.CANCELAMENTO_E_REEMBOLSO: (
        "Entendemos o seu pedido de cancelamento ou reembolso e vamos orientar o próximo passo."
    ),
    Intent.PROBLEMA_PAGAMENTO_PIX_CARTAO: (
        "Entendemos o problema relacionado ao pagamento e vamos verificar com cuidado."
    ),
    Intent.SEGURANCA_ALIMENTAR_OU_SAUDE: (
        "Sinto muito que você tenha passado por isso. Sua saúde e segurança são prioridade."
    ),
    Intent.RECLAMACAO_JURIDICA_OU_EXTERNA: (
        "Registramos a sua manifestação e vamos tratá-la com seriedade e prioridade."
    ),
    Intent.DUVIDA_CARDAPIO_PRODUTO_OU_PRAZO: (
        "Com prazer ajudamos com a sua dúvida."
    ),
    Intent.ELOGIO_OU_FEEDBACK: "Agradecemos muito pelo seu retorno e carinho.",
    Intent.FORA_DE_ESCOPO: (
        "Não localizamos orientação suficiente na base para esse assunto."
    ),
}

_MAX_EXCERPT_CHARS = 750
_MAX_CITATIONS = 4


def _excerpt(content: str, max_chars: int = _MAX_EXCERPT_CHARS) -> str:
    cleaned = " ".join(content.split())
    if len(cleaned) <= max_chars:
        return cleaned
    window = cleaned[:max_chars]
    boundary = max(window.rfind(". "), window.rfind("! "), window.rfind("? "))
    if boundary >= max_chars // 2:
        return window[: boundary + 1].strip()
    space = window.rfind(" ")
    if space >= max_chars // 2:
        window = window[:space]
    return window.rstrip(" ,;") + "…"


def _safe_customer_name(name: str) -> str:
    cleaned = " ".join(name.split()).strip()
    return cleaned[:80] if cleaned else "Cliente"


class DeterministicSynthesizer(ResponseSynthesizer):
    """Gera rascunho em PT-BR a partir apenas dos trechos citados."""

    name = "deterministic"

    def _build_text(self, request: SynthesisRequest) -> str:
        name = _safe_customer_name(request.customer_name)
        empathy = _EMPATHY_BY_INTENT.get(
            request.intent, "Vamos ajudar com a sua solicitação."
        )
        if request.sentiment is Sentiment.CRITICO:
            empathy = (
                "Lamentamos muito pela experiência relatada e vamos tratar o caso "
                "com prioridade."
            )
        lines = [f"Olá, {name}. {empathy}"]

        if not request.citations:
            lines.append(
                "Não encontrei trechos suficientes nas políticas disponíveis para responder "
                "com segurança, portanto não vou inventar uma solução. O ticket precisa de "
                "revisão humana antes de qualquer resposta ao cliente."
            )
            return "\n\n".join(lines)

        lines.append(
            "Com base nas políticas internas recuperadas para este atendimento, segue o "
            "rascunho fundamentado:"
        )
        for citation in request.citations[:_MAX_CITATIONS]:
            reference = citation.policy_code or citation.section_title or "Política interna"
            section = citation.section_title or "Seção sem título"
            excerpt = _excerpt(citation.content)
            lines.append(f'Fonte {reference} — {section}:\n"{excerpt}"')

        lines.append("Rascunho sujeito à revisão do atendente antes do envio ao cliente.")
        return "\n\n".join(lines)

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        return SynthesisResult(
            text=self._build_text(request),
            synthesizer_used=self.name,
            requested_synthesizer=self.name,
            fallback_used=False,
            fallback_reason=None,
        )
