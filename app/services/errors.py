"""Erros de negócio dos serviços da aplicação, com mapeamento HTTP claro."""

from __future__ import annotations


class ServiceError(Exception):
    """Erro base de serviço com status HTTP e código estável para a API."""

    status_code: int = 400
    code: str = "SERVICE_ERROR"

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code


class NotFoundError(ServiceError):
    """Recurso inexistente."""

    status_code = 404
    code = "NOT_FOUND"


class ValidationError(ServiceError):
    """Entrada inválida para uma operação de negócio."""

    status_code = 422
    code = "VALIDATION_ERROR"


class BadRequestError(ServiceError):
    """Requisição inválida (ex.: extensão ou conteúdo de arquivo)."""

    status_code = 400
    code = "BAD_REQUEST"


class GovernanceError(ServiceError):
    """Violação de regra de governança humana (trava de guardrail)."""

    status_code = 422
    code = "GOVERNANCE_RULE_VIOLATION"


class ConflictError(ServiceError):
    """Conflito de estado (ex.: ticket já decidido)."""

    status_code = 409
    code = "CONFLICT"


class ForbiddenError(ServiceError):
    """Operação proibida por regra de proteção (ex.: exclusão de documento seed)."""

    status_code = 403
    code = "FORBIDDEN"
