"""Núcleo determinístico: normalização e classificação de mensagens."""

from app.core.classifier import (
    HEALTH_PATTERN,
    HOSTILE_PATTERN,
    LEGAL_PATTERN,
    ClassificationResult,
    MessageClassifier,
    classify_message,
)
from app.core.normalizer import (
    PII_PLACEHOLDERS,
    SLANG_EXPANSIONS,
    expand_slang,
    extract_brl_amounts,
    mask_pii,
    normalize_text,
    strip_accents,
)

__all__ = [
    "HEALTH_PATTERN",
    "HOSTILE_PATTERN",
    "LEGAL_PATTERN",
    "PII_PLACEHOLDERS",
    "SLANG_EXPANSIONS",
    "ClassificationResult",
    "MessageClassifier",
    "classify_message",
    "expand_slang",
    "extract_brl_amounts",
    "mask_pii",
    "normalize_text",
    "strip_accents",
]
