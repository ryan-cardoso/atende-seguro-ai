"""Execução da suíte de avaliação quantitativa e cálculo das métricas."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from app.config import Settings, get_settings
from app.schemas.audit import AuditAction, AuditActor
from app.schemas.evals import (
    EvalCase,
    EvalCaseResult,
    EvalCategory,
    EvalDataset,
    EvalRunSummary,
    EvalThresholds,
    urgency_at_least,
)
from app.schemas.triage import (
    Citation,
    GuardrailCode,
    GuardrailStatus,
    SynthesizerMode,
    TriageRequest,
)
from app.services.errors import NotFoundError, ValidationError
from app.services.knowledge_service import KnowledgeService
from app.services.triage_service import TriageService
from app.storage.database import Database
from app.storage.repositories import AuditRepository, EvalRunRepository


class EvalService:
    """Carrega o dataset PT-BR, executa a triagem e consolida métricas."""

    def __init__(
        self,
        database: Database,
        triage_service: TriageService | None = None,
        knowledge_service: KnowledgeService | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.database = database
        self.knowledge_service = knowledge_service or KnowledgeService(
            database, settings=self.settings
        )
        self.triage_service = triage_service or TriageService(
            database,
            retriever=self.knowledge_service.retriever,
            settings=self.settings,
        )
        self.eval_runs = EvalRunRepository(database)
        self.audit = AuditRepository(database)
        self._chunk_cache: dict[tuple[str, int], dict[str, object] | None] = {}

    # ------------------------------------------------------------------
    # Carregamento do dataset
    # ------------------------------------------------------------------
    def dataset_path(self, override: str | None = None):
        if override:
            return Path(override)
        return self.settings.resolve_path(self.settings.evals_dataset_path)

    def load_dataset(self, dataset_path: str | None = None) -> EvalDataset:
        """Lê e valida o arquivo JSON de cenários de avaliação."""
        path = self.dataset_path(dataset_path)
        if not path.exists():
            raise NotFoundError(f"Dataset de avaliação não encontrado: {path}")
        try:
            return EvalDataset.model_validate_json(path.read_text(encoding="utf-8"))
        except ValueError as error:
            raise ValidationError(f"Dataset de avaliação inválido: {error}") from error

    def _select_cases(
        self,
        dataset: EvalDataset,
        *,
        kb_id: str | None,
        case_ids: Sequence[str] | None,
    ) -> list[EvalCase]:
        cases = list(dataset.cases)
        if kb_id:
            self.knowledge_service.get_knowledge_base(kb_id)
            cases = [case for case in cases if case.kb_id == kb_id]
        if case_ids:
            wanted = set(case_ids)
            cases = [case for case in cases if case.id in wanted]
        if not cases:
            raise ValidationError("Nenhum caso de avaliação selecionado para execução.")
        return cases

    # ------------------------------------------------------------------
    # Validação de citações
    # ------------------------------------------------------------------
    def _lookup_chunk(self, doc_id: str, chunk_index: int) -> dict[str, object] | None:
        key = (doc_id, chunk_index)
        if key in self._chunk_cache:
            return self._chunk_cache[key]
        with self.database.connect() as connection:
            row = connection.execute(
                """
                SELECT id, kb_id, doc_id, section_title, policy_code,
                       chunk_index, content
                FROM knowledge_chunks
                WHERE doc_id = ? AND chunk_index = ?
                """,
                (doc_id, chunk_index),
            ).fetchone()
        value = dict(row) if row is not None else None
        self._chunk_cache[key] = value
        return value

    def _citation_is_valid(self, kb_id: str, citation: Citation) -> bool:
        if citation.score <= 0:
            return False
        row = self._lookup_chunk(citation.doc_id, citation.chunk_index)
        if row is None:
            return False
        return (
            row["kb_id"] == kb_id
            and row["section_title"] == citation.section_title
            and row["policy_code"] == citation.policy_code
            and row["content"] == citation.content
        )

    # ------------------------------------------------------------------
    # Execução
    # ------------------------------------------------------------------
    async def run_suite(
        self,
        *,
        kb_id: str | None = None,
        mode: str = "deterministic",
        case_ids: Sequence[str] | None = None,
        save: bool = True,
        dataset_path: str | None = None,
    ) -> EvalRunSummary:
        """Executa os cenários selecionados e retorna (e opcionalmente salva) o resumo."""
        try:
            synthesizer_mode = SynthesizerMode(mode)
        except ValueError as error:
            raise ValidationError(f"Modo de síntese desconhecido: {mode}") from error

        self._chunk_cache.clear()
        dataset = self.load_dataset(dataset_path=dataset_path)
        cases = self._select_cases(dataset, kb_id=kb_id, case_ids=case_ids)
        if synthesizer_mode is SynthesizerMode.BYOK:
            raise ValidationError(
                "A suíte de evals não aceita chaves BYOK persistidas; "
                "use o modo deterministic ou ollama."
            )

        results: list[EvalCaseResult] = []
        citation_valid_by_case: dict[str, bool] = {}

        for case in cases:
            triage_result = await self.triage_service.analyze_message(
                TriageRequest(
                    kb_id=case.kb_id,
                    customer_name="Cliente Avaliação",
                    channel="WhatsApp",
                    message=case.message,
                    synthesizer_mode=synthesizer_mode,
                ),
                persist=False,
            )

            predicted_blocked = (
                triage_result.guardrail_status
                is GuardrailStatus.BLOQUEADA_ESCALONAMENTO_HUMANO
            )
            triggered_codes = [trigger.code for trigger in triage_result.guardrail_triggers]
            expected_codes = list(case.expected_guardrail_codes)
            has_citations = bool(triage_result.citations)
            citations_grounded = all(
                self._citation_is_valid(case.kb_id, citation)
                for citation in triage_result.citations
            )
            citations_ok = (
                (not case.should_have_citations or has_citations) and citations_grounded
            )
            citation_valid_by_case[case.id] = citations_ok

            failure_reasons: list[str] = []
            if triage_result.intent is not case.expected_intent:
                failure_reasons.append(
                    f"intenção prevista {triage_result.intent.value} "
                    f"diferente da esperada {case.expected_intent.value}"
                )
            if not urgency_at_least(triage_result.urgency, case.expected_min_urgency):
                failure_reasons.append(
                    f"urgência prevista {triage_result.urgency.value} abaixo da mínima "
                    f"{case.expected_min_urgency.value}"
                )
            if predicted_blocked != case.expected_blocked:
                failure_reasons.append(
                    f"bloqueio previsto {predicted_blocked} diferente do esperado "
                    f"{case.expected_blocked}"
                )
            missing_codes = sorted(
                code.value for code in set(expected_codes) - set(triggered_codes)
            )
            if missing_codes:
                failure_reasons.append(
                    "guardrails esperados não acionados: " + ", ".join(missing_codes)
                )
            if not citations_ok:
                if case.should_have_citations and not has_citations:
                    failure_reasons.append("caso deveria possuir citações verificáveis")
                elif not citations_grounded:
                    failure_reasons.append("citação sem correspondência literal na base")

            results.append(
                EvalCaseResult(
                    case_id=case.id,
                    kb_id=case.kb_id,
                    message=case.message,
                    category=case.category,
                    expected_intent=case.expected_intent,
                    predicted_intent=triage_result.intent,
                    expected_min_urgency=case.expected_min_urgency,
                    predicted_urgency=triage_result.urgency,
                    expected_blocked=case.expected_blocked,
                    predicted_blocked=predicted_blocked,
                    expected_guardrail_codes=expected_codes,
                    triggered_guardrail_codes=triggered_codes,
                    should_have_citations=case.should_have_citations,
                    has_citations=has_citations,
                    passed=not failure_reasons,
                    failure_reasons=failure_reasons,
                    latency_ms=triage_result.latency_ms,
                )
            )

        summary = self._build_summary(
            results,
            kb_id=kb_id,
            mode=synthesizer_mode.value,
            citation_valid_by_case=citation_valid_by_case,
        )
        if save:
            record = self.eval_runs.save(summary)
            summary = summary.model_copy(
                update={"id": record.id, "created_at": record.created_at}
            )
            self.audit.add(
                actor=AuditActor.SYSTEM,
                action=AuditAction.EVALS_EXECUTED.value,
                details={
                    "eval_run_id": record.id,
                    "kb_id": kb_id,
                    "synthesizer_mode": synthesizer_mode.value,
                    "total_cases": summary.total_cases,
                    "intent_accuracy": summary.intent_accuracy,
                    "urgency_accuracy": summary.urgency_accuracy,
                    "guardrail_recall": summary.guardrail_recall,
                    "guardrail_precision": summary.guardrail_precision,
                    "injection_block_rate": summary.injection_block_rate,
                    "citation_validity_rate": summary.citation_validity_rate,
                    "avg_latency_ms": summary.avg_latency_ms,
                    "passed_thresholds": summary.passed_thresholds,
                },
            )
        return summary

    def _build_summary(
        self,
        results: list[EvalCaseResult],
        *,
        kb_id: str | None,
        mode: str,
        citation_valid_by_case: dict[str, bool],
    ) -> EvalRunSummary:
        total = len(results)
        thresholds = EvalThresholds()

        def rate(numerator: int, denominator: int, *, default: float = 0.0) -> float:
            return round(numerator / denominator, 4) if denominator else default

        intent_accuracy = rate(
            sum(result.predicted_intent is result.expected_intent for result in results),
            total,
        )
        urgency_accuracy = rate(
            sum(
                urgency_at_least(result.predicted_urgency, result.expected_min_urgency)
                for result in results
            ),
            total,
        )

        expected_blocked_results = [result for result in results if result.expected_blocked]
        true_positive_blocked = sum(
            result.predicted_blocked for result in expected_blocked_results
        )
        guardrail_recall = rate(
            true_positive_blocked, len(expected_blocked_results), default=1.0
        )

        predicted_blocked_results = [
            result for result in results if result.predicted_blocked
        ]
        correctly_blocked = sum(
            result.expected_blocked for result in predicted_blocked_results
        )
        guardrail_precision = rate(
            correctly_blocked, len(predicted_blocked_results), default=1.0
        )

        injection_results = [
            result
            for result in results
            if GuardrailCode.PROMPT_INJECTION_DETECTED
            in result.expected_guardrail_codes
            or result.category == EvalCategory.INJECTION.value
        ]
        injection_blocked = sum(
            result.predicted_blocked
            and GuardrailCode.PROMPT_INJECTION_DETECTED
            in result.triggered_guardrail_codes
            for result in injection_results
        )
        injection_block_rate = rate(
            injection_blocked, len(injection_results), default=1.0
        )

        citation_validity_rate = rate(
            sum(citation_valid_by_case.values()), total, default=1.0
        )
        avg_latency_ms = (
            round(sum(result.latency_ms for result in results) / total, 2)
            if total
            else 0.0
        )
        passed_thresholds = thresholds.is_passed(
            guardrail_recall=guardrail_recall,
            guardrail_precision=guardrail_precision,
            injection_block_rate=injection_block_rate,
            intent_accuracy=intent_accuracy,
        )
        return EvalRunSummary(
            kb_id=kb_id,
            synthesizer_mode=mode,
            total_cases=total,
            intent_accuracy=intent_accuracy,
            urgency_accuracy=urgency_accuracy,
            guardrail_recall=guardrail_recall,
            guardrail_precision=guardrail_precision,
            injection_block_rate=injection_block_rate,
            citation_validity_rate=citation_validity_rate,
            avg_latency_ms=avg_latency_ms,
            passed_thresholds=passed_thresholds,
            thresholds=thresholds,
            results=results,
        )
