"""Sintetizadores de rascunho: determinístico, Ollama local e BYOK OpenAI-compatible."""

from app.synthesizers.base import (
    CLIENT_MESSAGE_CLOSE,
    CLIENT_MESSAGE_OPEN,
    CLIENT_MESSAGE_TAG,
    SYSTEM_PROMPT,
    ResponseSynthesizer,
    SynthesisRequest,
    SynthesisResult,
    build_llm_messages,
    build_user_prompt,
    parse_llm_reply_content,
    sanitize_untrusted_message,
    wrap_untrusted_message,
)
from app.synthesizers.byok_openai import ByokOpenAISynthesizer
from app.synthesizers.deterministic import DeterministicSynthesizer
from app.synthesizers.ollama import OllamaSynthesizer

__all__ = [
    "CLIENT_MESSAGE_CLOSE",
    "CLIENT_MESSAGE_OPEN",
    "CLIENT_MESSAGE_TAG",
    "SYSTEM_PROMPT",
    "ByokOpenAISynthesizer",
    "DeterministicSynthesizer",
    "OllamaSynthesizer",
    "ResponseSynthesizer",
    "SynthesisRequest",
    "SynthesisResult",
    "build_llm_messages",
    "build_user_prompt",
    "parse_llm_reply_content",
    "sanitize_untrusted_message",
    "wrap_untrusted_message",
]
