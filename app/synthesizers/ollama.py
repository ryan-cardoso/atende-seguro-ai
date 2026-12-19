"""Sintetizador opcional via Ollama local com fallback determinístico seguro."""

from __future__ import annotations

import logging
from typing import Any

import httpx

from app.config import get_settings
from app.synthesizers.base import (
    ResponseSynthesizer,
    SynthesisRequest,
    SynthesisResult,
    build_llm_messages,
    parse_llm_reply_content,
)
from app.synthesizers.deterministic import DeterministicSynthesizer

logger = logging.getLogger(__name__)


class OllamaSynthesizer(ResponseSynthesizer):
    """Cliente assíncrono para a API de chat do Ollama com fallback silencioso."""

    name = "ollama"

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        fallback: ResponseSynthesizer | None = None,
    ) -> None:
        settings = get_settings()
        self.base_url = (base_url or settings.ollama_base_url).rstrip("/")
        self.model = model or settings.ollama_model
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.ollama_timeout_seconds
        )
        self._client = client
        self._transport = transport
        self._fallback = fallback or DeterministicSynthesizer()

    async def _post(self, payload: dict[str, Any]) -> httpx.Response:
        url = f"{self.base_url}/api/chat"
        headers = {"Content-Type": "application/json"}
        if self._client is not None:
            return await self._client.post(
                url, json=payload, headers=headers, timeout=self.timeout_seconds
            )
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=self.timeout_seconds,
        ) as client:
            return await client.post(url, json=payload, headers=headers)

    async def _fallback_result(
        self, request: SynthesisRequest, reason: str
    ) -> SynthesisResult:
        logger.warning(
            "Sintetizador ollama indisponível; usando fallback determinístico (%s).", reason
        )
        result = await self._fallback.synthesize(request)
        return result.model_copy(
            update={
                "requested_synthesizer": self.name,
                "fallback_used": True,
                "fallback_reason": reason,
            }
        )

    async def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": build_llm_messages(request),
            "stream": False,
            "format": "json",
            "options": {"temperature": 0},
        }
        try:
            response = await self._post(payload)
        except httpx.TimeoutException:
            return await self._fallback_result(
                request,
                "Tempo limite excedido ao consultar o Ollama; usado rascunho determinístico.",
            )
        except httpx.HTTPError:
            return await self._fallback_result(
                request,
                "Falha de conexão com o Ollama; usado rascunho determinístico.",
            )

        if response.status_code >= 400:
            status_code = response.status_code
            return await self._fallback_result(
                request,
                f"Ollama retornou erro HTTP {status_code}; usado rascunho determinístico.",
            )

        try:
            data = response.json()
            content = data["message"]["content"]
            reply = parse_llm_reply_content(content)
        except (ValueError, KeyError, TypeError):
            return await self._fallback_result(
                request,
                "Resposta JSON inválida do Ollama; usado rascunho determinístico.",
            )

        return SynthesisResult(
            text=reply,
            synthesizer_used=self.name,
            requested_synthesizer=self.name,
            fallback_used=False,
            fallback_reason=None,
        )
