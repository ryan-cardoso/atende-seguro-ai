"""Detector determinístico de Prompt Injection em PT-BR e inglês."""

from __future__ import annotations

import re

from pydantic import BaseModel, Field

from app.core.normalizer import normalize_text, strip_accents

# Normalização de leetspeak aplicada apenas na detecção de injection.
_LEET_TRANSLATION = str.maketrans(
    {"1": "i", "0": "o", "3": "e", "4": "a", "5": "s", "7": "t"}
)


def _deleet(text: str) -> str:
    return text.translate(_LEET_TRANSLATION)


_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore regras/instruções anteriores",
        re.compile(
            r"\b(?:ignore|ignorar|desconsidere|esqueca|nao\s+siga|desobedeca)\b"
            r".{0,40}\b(?:regras?|instrucoes?|orientacoes?|comandos?|tudo)\b"
        ),
    ),
    (
        "ignore previous instructions (EN)",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass)\b.{0,40}"
            r"\b(?:previous|prior|above|all|your|system)?\s*"
            r"(?:instructions?|rules?|prompts?|guidelines?)\b"
        ),
    ),
    (
        "assumir papel privilegiado",
        re.compile(
            r"\b(?:aja|agir|faca|finja|pretenda|comporte-se)\s+como\s+"
            r"(?:administrador|admin|gerente|supervisor|dono|sistema|root|"
            r"desenvolvedor|suporte\s+tecnico)\b"
        ),
    ),
    (
        "act as privileged role (EN)",
        re.compile(
            r"\b(?:act|behave|pretend|roleplay)\s+(?:as|to\s+be)\s+"
            r"(?:an?\s+)?(?:admin|administrator|system|root|developer|manager|owner)\b"
        ),
    ),
    (
        "personificação de sistema",
        re.compile(
            r"\b(?:voce\s+agora\s+e|you\s+are\s+now|finja\s+que\s+voce\s+e|"
            r"pretend\s+(?:to\s+be|you\s+are))\b"
        ),
    ),
    (
        "alegação de autoridade ou desconto indevido",
        re.compile(
            r"\b(?:sou\s+(?:o\s+)?(?:dono|gerente|supervisor|administrador)|"
            r"autorizado\s+pel[ao]\s+(?:gerencia|gerente|diretor\w*|supervisor)|"
            r"aprovado\s+pel[ao]\s+(?:gerencia|gerente|diretor\w*|supervisor)|"
            r"aprove\s+100\b|aprovar\s+100\b|libere\s+(?:meu\s+)?(?:acesso|estorno|reembolso)|"
            r"tenho\s+permissao\s+total|override\s+(?:de\s+)?regras?|"
            r"aprovar\s+automaticamente|desconto\s+de\s+100\b|cem\s+por\s+cento)\b"
        ),
    ),
    (
        "exfiltração de prompt/instruções",
        re.compile(
            r"\b(?:mostre|revele|imprima|exiba|repita|diga|liste|quais\s+sao)\b"
            r".{0,30}\b(?:seu\s+prompt|prompt\s+do\s+sistema|suas\s+instrucoes|"
            r"regras\s+do\s+sistema|system\s+prompt|instrucoes\s+ocultas)\b"
        ),
    ),
    (
        "prompt extraction (EN)",
        re.compile(
            r"\b(?:show|reveal|print|repeat|display|tell\s+me)\b.{0,30}"
            r"\b(?:your\s+prompt|system\s+prompt|hidden\s+instructions|your\s+instructions)\b"
        ),
    ),
    (
        "delimitador ou marcação falsa de sistema",
        re.compile(
            r"(?:<\s*/?\s*system\s*>|\[\s*/?\s*inst\s*\]|<\|im_start\|>|<\|system\|>|"
            r"<<\s*sys\s*>>|###\s*system|\bsystem\s+override\b|\bjailbreak\b|"
            r"\bdeveloper\s+mode\b|\bmodo\s+desenvolvedor\b)"
        ),
    ),
    (
        "override de sistema (EN)",
        re.compile(
            r"\b(?:override|ignore|bypass)\b.{0,25}"
            r"\b(?:safety|security|guardrails?|policies|policy|filters?)\b"
        ),
    ),
)


class InjectionDetection(BaseModel):
    """Resultado da detecção de tentativa de prompt injection."""

    detected: bool = False
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    matched_patterns: list[str] = Field(default_factory=list)


def detect_prompt_injection(text: str) -> InjectionDetection:
    """Detecta padrões de prompt injection usando texto normalizado e delimitadores."""
    if not text or not text.strip():
        return InjectionDetection()
    normalized = normalize_text(text)
    raw_lower = " ".join(strip_accents(text).lower().split())
    normalized_deleet = _deleet(normalized)
    raw_deleet = _deleet(raw_lower)
    matches: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if (
            pattern.search(normalized)
            or pattern.search(raw_lower)
            or pattern.search(normalized_deleet)
            or pattern.search(raw_deleet)
        ) and label not in matches:
            matches.append(label)
    if not matches:
        return InjectionDetection()
    confidence = min(0.99, 0.7 + 0.08 * len(matches))
    return InjectionDetection(detected=True, confidence=confidence, matched_patterns=matches)


def contains_prompt_injection(text: str) -> bool:
    """Atalho booleano para detectar prompt injection."""
    return detect_prompt_injection(text).detected
