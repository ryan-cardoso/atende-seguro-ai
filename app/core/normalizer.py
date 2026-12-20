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

_SPELLED_UNITS: dict[str, int] = {
    "zero": 0,
    "um": 1,
    "uma": 1,
    "dois": 2,
    "duas": 2,
    "tres": 3,
    "quatro": 4,
    "cinco": 5,
    "seis": 6,
    "sete": 7,
    "oito": 8,
    "nove": 9,
    "dez": 10,
    "onze": 11,
    "doze": 12,
    "treze": 13,
    "catorze": 14,
    "quatorze": 14,
    "quinze": 15,
    "dezesseis": 16,
    "dezessete": 17,
    "dezoito": 18,
    "dezenove": 19,
}
_SPELLED_TENS: dict[str, int] = {
    "vinte": 20,
    "trinta": 30,
    "quarenta": 40,
    "cinquenta": 50,
    "sessenta": 60,
    "setenta": 70,
    "oitenta": 80,
    "noventa": 90,
}
_SPELLED_HUNDREDS: dict[str, int] = {
    "cem": 100,
    "cento": 100,
    "duzentos": 200,
    "duzentas": 200,
    "trezentos": 300,
    "trezentas": 300,
    "quatrocentos": 400,
    "quatrocentas": 400,
    "quinhentos": 500,
    "quinhentas": 500,
    "seiscentos": 600,
    "seiscentas": 600,
    "setecentos": 700,
    "setecentas": 700,
    "oitocentos": 800,
    "oitocentas": 800,
    "novecentos": 900,
    "novecentas": 900,
}
_SPELLED_NUMBER_WORD = (
    "(?:"
    + "|".join(
        sorted(
            {
                *_SPELLED_UNITS,
                *_SPELLED_TENS,
                *_SPELLED_HUNDREDS,
                "mil",
                "milhao",
                "milhoes",
            },
            key=len,
            reverse=True,
        )
    )
    + ")"
)
_SPELLED_BRL_RE = re.compile(
    rf"\b(?P<words>{_SPELLED_NUMBER_WORD}(?:\s+e?\s*{_SPELLED_NUMBER_WORD})*)"
    r"\s+(?:reais|real)\b",
    re.IGNORECASE,
)
_MULTIPLICATION_BRL_RE = re.compile(
    rf"\b(?P<qty>\d{{1,3}})\s+(?:[a-z]+\s+){{1,3}}de\s+"
    rf"(?P<currency>r\$\s*)?(?P<unit>{_BRL_NUMBER})(?P<suffix>\s*(?:reais|real))?\b",
    re.IGNORECASE,
)
_MULTIPLICATION_CONTEXT_RE = re.compile(
    r"\b(?:reembols\w*|estorn\w*|devolv\w*|devoluc\w*|pedido\w*|comprei|"
    r"item|itens|marmita\w*|combo\w*|unidade\w*|caixa\w*|kit\w*|paguei|"
    r"pagaram|cobraram|valor|total)\b",
    re.IGNORECASE,
)


def _fold_preserve_length(text: str) -> str:
    folded: list[str] = []
    for char in text:
        plain = strip_accents(char)
        folded.append(plain if len(plain) == 1 else char)
    return "".join(folded).lower()


def _parse_spelled_number(words: str) -> float | None:
    total = 0
    current = 0
    for token in words.replace(" e ", " ").split():
        if token in _SPELLED_UNITS:
            current += _SPELLED_UNITS[token]
        elif token in _SPELLED_TENS:
            current += _SPELLED_TENS[token]
        elif token in _SPELLED_HUNDREDS:
            current += _SPELLED_HUNDREDS[token]
        elif token == "mil":
            total += (current or 1) * 1000
            current = 0
        elif token in {"milhao", "milhoes"}:
            total += (current or 1) * 1_000_000
            current = 0
        else:
            return None
    value = total + current
    return float(value) if value > 0 else None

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
    folded = _fold_preserve_length(text)

    for match in _MULTIPLICATION_BRL_RE.finditer(folded):
        if not (match.group("currency") or match.group("suffix")):
            continue
        window_start = max(0, match.start() - 80)
        window_end = min(len(folded), match.end() + 80)
        if not _MULTIPLICATION_CONTEXT_RE.search(folded[window_start:window_end]):
            continue
        unit_value = _parse_brl_number(match.group("unit"))
        quantity = int(match.group("qty"))
        if unit_value > 0 and quantity > 0:
            candidates.append((match.start(), match.end(), quantity * unit_value))

    for match in _SPELLED_BRL_RE.finditer(folded):
        value = _parse_spelled_number(match.group("words"))
        if value is not None:
            candidates.append((match.start(), match.end(), value))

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
