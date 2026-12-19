"""Sintetizador BYOK via endpoint OpenAI-compatible, com chave só em memória."""

from __future__ import annotations

import logging
from typing import Any

import httpx
from pydantic import SecretStr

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


class ByokOpenAISynthesizer(ResponseSynthesizer):
    """Cliente BYOK que mantém a API key apenas em memória e nunca a registra."""

    name = "byok"

    def __init__(
        self,
        *,
        api_key: SecretStr | str,
        base_url: str | None = None,
        model: str | None = None,
        timeout_seconds: float | None = None,
        client: httpx.AsyncClient | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
        fallback: ResponseSynthesizer | None = None,
    ) -> None:
        settings = get_settings()
        secret = api_key if isinstance(api_key, SecretStr) else SecretStr(api_key)
        if not secret.get_secret_value().strip():
            raise ValueError("A chave de API BYOK é obrigatória.")
        resolved_base_url = base_url or settings.byok_base_url
        resolved_model = model or settings.byok_model
        if not resolved_base_url:
            raise ValueError("A URL base do provedor BYOK é obrigatória.")
        if not resolved_model:
            raise ValueError("O modelo do provedor BYOK é obrigatório.")

        self._api_key = secret
        self.base_url = resolved_base_url.rstrip("/")
        self.model = resolved_model
        self.timeout_seconds = (
            timeout_seconds if timeout_seconds is not None else settings.byok_timeout_seconds
        )
        self._client = client
        self._transport = transport
        self._fallback = fallback or DeterministicSynthesizer()

    def __repr__(self) -> str:
        return (
            f"<ByokOpenAISynthesizer base_url={self.base_url!r} "
            f"model={self.model!r} api_key=***>"
        )

    @property
    def endpoint(self) -> str:
        if self.base_url.endswith("/chat/completions"):
            return self.base_url
        return f"{self.base_url}/chat/completions"

    async def _post(self, payload: dict[str, Any]) -> httpx.Response:
        headers = {
            "Authorization": f"Bearer {self._api_key.get_secret_value()}",
            "Content-Type": "application/json",
        }
        if self._client is not None:
            return await self._client.post(
                self.endpoint, json=payload, headers=headers, timeout=self.timeout_seconds
            )
        async with httpx.AsyncClient(
            transport=self._transport,
            timeout=self.timeout_seconds,
        ) as client:
            return await client.post(self.endpoint, json=payload, headers=headers)

    async def _fallback_result(
        self, request: SynthesisRequest, reason: str
    ) -> SynthesisResult:
        logger.warning(
            "Sintetizador byok indisponível; usando fallback determinístico (%s).", reason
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
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
        try:
            response = await self._post(payload)
        except httpx.TimeoutException:
            return await self._fallback_result(
                request,
                "Tempo limite excedido ao consultar o provedor BYOK; "
                "usado rascunho determinístico.",
            )
        except httpx.HTTPError:
            return await self._fallback_result(
                request,
                "Falha de conexão com o provedor BYOK; usado rascunho determinístico.",
            )

        if response.status_code >= 400:
            status_code = response.status_code
            return await self._fallback_result(
                request,
                f"Provedor BYOK retornou erro HTTP {status_code}; "
                "usado rascunho determinístico.",
            )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
            reply = parse_llm_reply_content(content)
        except (ValueError, KeyError, IndexError, TypeError):
            return await self._fallback_result(
                request,
                "Resposta JSON inválida do provedor BYOK; usado rascunho determinístico.",
            )

        return SynthesisResult(
            text=reply,
            synthesizer_used=self.name,
            requested_synthesizer=self.name,
            fallback_used=False,
            fallback_reason=None,
        )
