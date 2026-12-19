"""Endpoints REST da API FastAPI do AtendeSeguro AI."""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, File, Form, Header, Query, Request, UploadFile, status
from pydantic import SecretStr

from app.schemas.evals import (
    EvalRunRecord,
    EvalRunRequest,
    EvalRunSummary,
)
from app.schemas.knowledge import (
    KnowledgeBaseSummary,
    KnowledgeChunk,
    KnowledgeDocument,
    RetrievedChunk,
)
from app.schemas.triage import (
    DecisionRequest,
    DecisionResponse,
    GuardrailStatus,
    HumanDecision,
    MetricsOverview,
    Ticket,
    TicketDetail,
    TriageRequest,
    TriageResult,
    Urgency,
)
from app.services.container import ServiceContainer
from app.services.errors import NotFoundError

router = APIRouter(prefix="/api")


def _container(request: Request) -> ServiceContainer:
    return request.app.state.container  # type: ignore[no-any-return]


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------


@router.get("/health", tags=["sistema"])
def health(request: Request) -> dict[str, object]:
    container = _container(request)
    settings = container.settings
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "mode": "offline_deterministic",
        "default_kb_id": settings.default_kb_id,
        "default_synthesizer_mode": settings.default_synthesizer_mode,
        "min_retrieval_score": settings.min_retrieval_score,
        "synthesizers": ["deterministic", "ollama", "byok"],
        "knowledge_base_count": len(container.knowledge.list_knowledge_bases()),
        "frontend_available": bool(
            settings.resolve_path(settings.frontend_dir).exists()
        ),
    }


# ---------------------------------------------------------------------------
# Base de conhecimento / RAG
# ---------------------------------------------------------------------------


@router.get(
    "/knowledge-bases",
    response_model=list[KnowledgeBaseSummary],
    tags=["conhecimento"],
)
def list_knowledge_bases(request: Request) -> list[KnowledgeBaseSummary]:
    return _container(request).knowledge.list_knowledge_bases()


@router.get(
    "/knowledge-bases/{kb_id}",
    response_model=KnowledgeBaseSummary,
    tags=["conhecimento"],
)
def get_knowledge_base(kb_id: str, request: Request) -> KnowledgeBaseSummary:
    service = _container(request).knowledge
    base = service.get_knowledge_base(kb_id)
    summaries = service.list_knowledge_bases()
    for summary in summaries:
        if summary.id == base.id:
            return summary
    return KnowledgeBaseSummary(**base.model_dump())


@router.get(
    "/knowledge-bases/{kb_id}/documents",
    response_model=list[KnowledgeDocument],
    tags=["conhecimento"],
)
def list_documents(kb_id: str, request: Request) -> list[KnowledgeDocument]:
    return _container(request).knowledge.list_documents(kb_id)


@router.post(
    "/knowledge-bases/{kb_id}/documents",
    response_model=KnowledgeDocument,
    status_code=status.HTTP_201_CREATED,
    tags=["conhecimento"],
)
async def upload_document(
    kb_id: str,
    request: Request,
    file: Annotated[UploadFile, File()],
    title: Annotated[str | None, Form()] = None,
) -> KnowledgeDocument:
    content = await file.read()
    return _container(request).knowledge.upload_document(
        kb_id,
        file.filename or "",
        content,
        title=title,
    )


@router.delete(
    "/knowledge-bases/{kb_id}/documents/{doc_id}",
    tags=["conhecimento"],
)
def delete_document(kb_id: str, doc_id: str, request: Request) -> dict[str, object]:
    service = _container(request).knowledge
    deleted = service.delete_document(kb_id, doc_id)
    return {
        "deleted": True,
        "document_id": deleted.id,
        "kb_id": kb_id,
        "filename": deleted.filename,
        "remaining_chunks": service.remaining_chunks(kb_id),
    }


@router.get(
    "/knowledge-bases/{kb_id}/chunks",
    response_model=list[KnowledgeChunk],
    tags=["conhecimento"],
)
def list_chunks(
    kb_id: str,
    request: Request,
    limit: Annotated[int, Query(ge=1, le=2000)] = 500,
) -> list[KnowledgeChunk]:
    return _container(request).knowledge.list_chunks(kb_id, limit=limit)


@router.get(
    "/knowledge-bases/{kb_id}/search",
    response_model=list[RetrievedChunk],
    tags=["conhecimento"],
)
def search_chunks(
    kb_id: str,
    request: Request,
    q: Annotated[str, Query(min_length=1)],
    top_k: Annotated[int | None, Query(ge=1, le=20)] = None,
) -> list[RetrievedChunk]:
    return _container(request).knowledge.search_chunks(kb_id, q, top_k=top_k)


# ---------------------------------------------------------------------------
# Triagem e tickets
# ---------------------------------------------------------------------------


@router.post(
    "/triage/analyze",
    response_model=TriageResult,
    tags=["triagem"],
)
async def analyze_message(
    payload: TriageRequest,
    request: Request,
    x_llm_api_key: Annotated[str | None, Header(alias="X-LLM-API-Key")] = None,
) -> TriageResult:
    header_key = (x_llm_api_key or "").strip()
    if payload.llm_config is not None and payload.llm_config.api_key is None and header_key:
        payload = payload.model_copy(
            update={
                "llm_config": payload.llm_config.model_copy(
                    update={"api_key": SecretStr(header_key)}
                )
            }
        )
    return await _container(request).triage.analyze_message(payload)


def _list_tickets_impl(
    request: Request,
    kb_id: str | None,
    guardrail_status: GuardrailStatus | None,
    human_decision: HumanDecision | None,
    urgency: Urgency | None,
    limit: int,
    offset: int,
) -> list[Ticket]:
    return _container(request).triage.list_tickets(
        kb_id=kb_id,
        guardrail_status=guardrail_status,
        human_decision=human_decision,
        urgency=urgency,
        limit=limit,
        offset=offset,
    )


@router.get("/tickets", response_model=list[Ticket], tags=["triagem"])
def list_tickets(
    request: Request,
    kb_id: Annotated[str | None, Query()] = None,
    guardrail_status: Annotated[GuardrailStatus | None, Query()] = None,
    human_decision: Annotated[HumanDecision | None, Query()] = None,
    urgency: Annotated[Urgency | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Ticket]:
    return _list_tickets_impl(
        request, kb_id, guardrail_status, human_decision, urgency, limit, offset
    )


@router.get(
    "/triage/tickets",
    response_model=list[Ticket],
    tags=["triagem"],
    include_in_schema=False,
)
def list_tickets_alias(
    request: Request,
    kb_id: Annotated[str | None, Query()] = None,
    guardrail_status: Annotated[GuardrailStatus | None, Query()] = None,
    human_decision: Annotated[HumanDecision | None, Query()] = None,
    urgency: Annotated[Urgency | None, Query()] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> list[Ticket]:
    return _list_tickets_impl(
        request, kb_id, guardrail_status, human_decision, urgency, limit, offset
    )


@router.get("/tickets/{ticket_id}", response_model=TicketDetail, tags=["triagem"])
def get_ticket(ticket_id: str, request: Request) -> TicketDetail:
    return _container(request).triage.get_ticket_detail(ticket_id)


@router.get(
    "/triage/tickets/{ticket_id}",
    response_model=TicketDetail,
    tags=["triagem"],
    include_in_schema=False,
)
def get_ticket_alias(ticket_id: str, request: Request) -> TicketDetail:
    return _container(request).triage.get_ticket_detail(ticket_id)


@router.post(
    "/tickets/{ticket_id}/decision",
    response_model=DecisionResponse,
    tags=["triagem"],
)
def submit_decision(
    ticket_id: str, payload: DecisionRequest, request: Request
) -> DecisionResponse:
    return _container(request).triage.submit_decision(ticket_id, payload)


@router.post(
    "/triage/tickets/{ticket_id}/decision",
    response_model=DecisionResponse,
    tags=["triagem"],
    include_in_schema=False,
)
def submit_decision_alias(
    ticket_id: str, payload: DecisionRequest, request: Request
) -> DecisionResponse:
    return _container(request).triage.submit_decision(ticket_id, payload)


# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------


@router.get(
    "/metrics/overview",
    response_model=MetricsOverview,
    tags=["métricas"],
)
def metrics_overview(request: Request) -> MetricsOverview:
    return _container(request).triage.get_metrics_overview()


@router.get(
    "/triage/metrics/overview",
    response_model=MetricsOverview,
    tags=["métricas"],
    include_in_schema=False,
)
def metrics_overview_alias(request: Request) -> MetricsOverview:
    return _container(request).triage.get_metrics_overview()


# ---------------------------------------------------------------------------
# Evals
# ---------------------------------------------------------------------------


@router.post(
    "/evals/run",
    response_model=EvalRunSummary,
    tags=["evals"],
)
async def run_evals(payload: EvalRunRequest, request: Request) -> EvalRunSummary:
    container = _container(request)
    return await container.evals.run_suite(
        kb_id=payload.kb_id,
        mode=payload.synthesizer_mode,
        case_ids=payload.case_ids,
        save=True,
    )


@router.get(
    "/evals/latest",
    response_model=EvalRunRecord,
    tags=["evals"],
)
def latest_eval(request: Request) -> EvalRunRecord:
    record = _container(request).evals.eval_runs.latest()
    if record is None:
        raise NotFoundError("Nenhuma execução de avaliação registrada até o momento.")
    return record


@router.get(
    "/evals/runs",
    response_model=list[EvalRunRecord],
    tags=["evals"],
)
def list_eval_runs(
    request: Request,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> list[EvalRunRecord]:
    return _container(request).evals.eval_runs.list(limit=limit)
