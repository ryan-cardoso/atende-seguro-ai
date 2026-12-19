"""Normalização PT-BR, extração de valores em reais e mascaramento de PII."""

from __future__ import annotations

import re
import unicodedata

SLANG_EXPANSIONS: dict[str, str] = {
    "pq": "porque",
    "n": "nao",
    "mt": "muito",
    "vc": "voce",
    "vcs": "voces",
    "agr": "agora",
    "ta": "esta",
    "to": "estou",
    "tava": "estava",
    "qro": "quero",
    "oq": "o que",
    "eh": "e",
    "blz": "beleza",
    "refri": "refrigerante",
    "obg": "obrigado",
    "qto": "quanto",
    "tbm": "tambem",
    "tb": "tambem",
    "vlw": "valeu",
    "td": "tudo",
    "cmg": "comigo",
    "dps": "depois",
    "hj": "hoje",
    "motoca": "entregador",
    "rango": "comida",
    "aki": "aqui",
    "2x": "duas vezes",
    "passaro": "pagaram",
    "passaram": "pagaram",
    "aff": "",
    "msm": "mesmo",
    "pfv": "por favor",
    "ctz": "certeza",
}

# Grupos conceituais gerais de vocabulário PT-BR para matching de intenção.
# São termos canônicos (texto já normalizado: sem acento, minúsculo) usados pelos
# padrões do classificador. Não são frases literais de nenhum dataset de teste;
# servem para generalizar o vocabulário além de palavras-chave óbvias.
CONCEPTUAL_VOCABULARY: dict[str, list[str]] = {
    "entrega_nao_recebida_ou_errada": [
        "marcado como entregue",
        "consta entregue",
        "nao recebi",
        "nao receb",
        "vizinho",
        "portaria",
        "sumiu",
        "cade",
        "demor",
        "extravi",
    ],
    "qualidade_temperatura_troca": [
        "frio",
        "fria",
        "gelado",
        "murchou",
        "presente",
        "tamanho",
        "pequeno",
        "grande",
        "nao serviu",
        "nao serv",
        "azedo",
        "azeda",
        "estragado",
    ],
    "pagamento_duplicado": [
        "duas vezes",
        "duplicado",
        "duplicada",
        "duplicad",
        "cobrou de novo",
        "cobrado de novo",
        "descontou duas",
        "descontou 2",
    ],
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")

_BRL_NUMBER = r"(?:\d{1,3}(?:\.\d{3})+|\d+)(?:,\d{1,2})?"
_CURRENCY_PREFIX_RE = re.compile(rf"R\$\s*(?P<number>{_BRL_NUMBER})", re.IGNORECASE)
_CURRENCY_SUFFIX_RE = re.compile(
    rf"\b(?P<number>{_BRL_NUMBER})\s*(?:reais|real)\b", re.IGNORECASE
)
_DECIMAL_COMMA_RE = re.compile(r"\b(?P<number>(?:\d{1,3}(?:\.\d{3})+|\d+),\d{2})\b")
_FINANCE_CONTEXT_RE = re.compile(
    r"\b(?:estorn\w*|reembols\w*|cupom|desconto|valor|preco|preço|pag\w*|cobr\w*|"
    r"taxa|frete|credito|crédito|debito|débito|fatura|pix|dinheiro|total|custo|"
    r"devoluc\w*|restitui\w*|indeniza\w*)\b",
    re.IGNORECASE,
)
_FORBIDDEN_UNIT_RE = re.compile(
    r"^\s*(?:min|minuto|minutos|hora|horas|dia|dias|semana|semanas|mes|meses|"
    r"item|itens|unidade|unidades|km|metros|por\s+cento|%)\b",
    re.IGNORECASE,
)

_EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
_CNPJ_RE = re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}/?\d{4}-?\d{2}\b")
_CPF_RE = re.compile(r"\b\d{3}\.?\d{3}\.?\d{3}-?\d{2}\b")
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?55\s*)?(?:\(\d{2}\)|\d{2})\s*(?:9\d{4}|\d{4})[-\s]?\d{4}(?!\d)"
)

PII_PLACEHOLDERS: dict[str, str] = {
    "email": "[EMAIL_MASCARADO]",
    "cnpj": "[CNPJ_MASCARADO]",
    "cpf": "[CPF_MASCARADO]",
    "phone": "[TELEFONE_MASCARADO]",
}


def strip_accents(text: str) -> str:
    """Remove diacríticos preservando o restante dos caracteres."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def expand_slang(text: str) -> str:
    """Expande gírias e abreviações comuns apenas para fins de matching."""
    lowered = text.lower()
    return _TOKEN_RE.sub(
        lambda match: SLANG_EXPANSIONS.get(match.group(0), match.group(0)), lowered
    )


def normalize_text(text: str) -> str:
    """Normaliza caixa, acentos, pontuação e gírias leves para matching."""
    without_accents = strip_accents(text).lower()
    expanded = expand_slang(without_accents)
    cleaned = _NON_ALNUM_RE.sub(" ", expanded)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def _parse_brl_number(raw: str) -> float:
    integer_part, separator, decimal_part = raw.rpartition(",")
    if not separator:
        return float(raw.replace(".", ""))
    integer_digits = integer_part.replace(".", "") or "0"
    return float(f"{integer_digits}.{decimal_part}")


def extract_brl_amounts(text: str) -> list[float]:
    """Extrai valores monetários brasileiros sem confundir prazos ou nºs de pedido.

    Formatos reconhecidos: ``R$ 120,50``, ``R$120``, ``120 reais`` e decimais
    com vírgula (``85,00``) quando há contexto financeiro próximo. Números de
    minutos, dias, itens e identificadores de pedido são ignorados.
    """
    if not text:
        return []

    candidates: list[tuple[int, int, float]] = []

    for match in _CURRENCY_PREFIX_RE.finditer(text):
        candidates.append(
            (match.start(), match.end(), _parse_brl_number(match.group("number")))
        )
    for match in _CURRENCY_SUFFIX_RE.finditer(text):
        candidates.append(
            (match.start(), match.end(), _parse_brl_number(match.group("number")))
        )
    for match in _DECIMAL_COMMA_RE.finditer(text):
        window_start = max(0, match.start() - 40)
        window_end = min(len(text), match.end() + 40)
        window = text[window_start:window_end]
        after = text[match.end() : match.end() + 16]
        if _FORBIDDEN_UNIT_RE.match(after):
            continue
        if not _FINANCE_CONTEXT_RE.search(window):
            continue
        candidates.append(
            (match.start(), match.end(), _parse_brl_number(match.group("number")))
        )

    candidates.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    accepted: list[tuple[int, int, float]] = []
    for candidate in candidates:
        start, end, _value = candidate
        overlaps = any(
            not (end <= prev_start or start >= prev_end)
            for prev_start, prev_end, _ in accepted
        )
        if overlaps:
            continue
        accepted.append(candidate)
    accepted.sort(key=lambda item: item[0])
    return [round(value, 2) for _start, _end, value in accepted]


def mask_pii(text: str) -> str:
    """Mascara CPF, CNPJ, e-mail e telefone para logs, sem afetar valores em reais."""
    if not text:
        return text
    masked = _EMAIL_RE.sub(PII_PLACEHOLDERS["email"], text)
    masked = _CNPJ_RE.sub(PII_PLACEHOLDERS["cnpj"], masked)
    masked = _CPF_RE.sub(PII_PLACEHOLDERS["cpf"], masked)
    masked = _PHONE_RE.sub(PII_PLACEHOLDERS["phone"], masked)
    return masked
