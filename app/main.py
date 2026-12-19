"""Aplicação FastAPI do AtendeSeguro AI com lifespan e montagem condicional."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.routes import router
from app.config import Settings, get_settings
from app.services.container import ServiceContainer, build_container
from app.services.errors import ServiceError
from app.storage.database import Database

_SENSITIVE_KEYS = frozenset({"api_key", "apikey", "authorization", "token", "secret"})


def _sanitize_validation_error(error: dict[str, Any]) -> dict[str, Any]:
    """Remove valores de entrada do erro de validação para nunca ecoar segredos."""
    location = [str(part) for part in error.get("loc", [])]
    safe: dict[str, Any] = {
        "loc": location,
        "msg": str(error.get("msg", "Valor inválido.")),
        "type": str(error.get("type", "value_error")),
    }
    if any(part.lower() in _SENSITIVE_KEYS for part in location):
        safe["msg"] = "Credencial inválida ou ausente (valor não exibido)."
    return safe


def create_app(
    *,
    settings: Settings | None = None,
    database: Database | None = None,
) -> FastAPI:
    """Cria a aplicação, com opção de injetar configuração/banco em testes."""
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        container: ServiceContainer = build_container(
            settings=resolved_settings,
            database=database,
            initialize=True,
        )
        app.state.container = container
        app.state.settings = resolved_settings
        yield

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description=(
            "Copiloto de triagem e atendimento com RAG citável, guardrails "
            "determinísticos e trava humana."
        ),
        lifespan=lifespan,
    )

    origins = resolved_settings.cors_origins_list
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=origins != ["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.exception_handler(ServiceError)
    async def service_error_handler(_request: Request, exc: ServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "code": exc.code},
        )

    @app.exception_handler(RequestValidationError)
    async def request_validation_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = [_sanitize_validation_error(error) for error in exc.errors()]
        return JSONResponse(status_code=422, content={"detail": errors})

    app.include_router(router)

    frontend_dir = resolved_settings.resolve_path(resolved_settings.frontend_dir)
    if frontend_dir.exists() and frontend_dir.is_dir():
        app.mount(
            "/",
            StaticFiles(directory=str(frontend_dir), html=True),
            name="frontend",
        )
    else:

        @app.get("/", include_in_schema=False)
        def root() -> dict[str, object]:
            return {
                "app": resolved_settings.app_name,
                "version": resolved_settings.app_version,
                "status": "ok",
                "api": "/api",
                "health": "/api/health",
                "docs": "/docs",
            }

    return app


app = create_app()
