"""Testes de integração dos endpoints FastAPI com banco SQLite temporário."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.main import create_app


def _build_pdf(text: str) -> bytes:
    """Gera um PDF 1.4 mínimo com texto extraível em Helvetica."""
    escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    content_stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
    objects: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Length "
            + str(len(content_stream)).encode("ascii")
            + b" >>\nstream\n"
            + content_stream
            + b"\nendstream"
        ),
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for number, obj in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{number} 0 obj\n".encode("ascii"))
        pdf.extend(obj)
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    pdf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(pdf)


def _settings(tmp_path: Path, *, frontend_dir: Path | None = None) -> Settings:
    return Settings(
        database_path=tmp_path / "api_test.db",
        knowledge_bases_dir=PROJECT_ROOT / "data" / "knowledge_bases",
        evals_dataset_path=PROJECT_ROOT / "data" / "evals" / "customer_messages_ptbr.json",
        frontend_dir=frontend_dir or (tmp_path / "frontend_ausente"),
    )


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(settings=_settings(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_health_root_and_knowledge_base_endpoints(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    payload = health.json()
    assert payload["status"] == "ok"
    assert payload["app"] == "AtendeSeguro AI"
    assert payload["mode"] == "offline_deterministic"
    assert payload["knowledge_base_count"] == 2
    assert payload["frontend_available"] is False
    assert "api_key" not in health.text.lower()

    root = client.get("/")
    assert root.status_code == 200
    assert root.json()["status"] == "ok"

    bases = client.get("/api/knowledge-bases")
    assert bases.status_code == 200
    by_id = {item["id"]: item for item in bases.json()}
    assert set(by_id) == {"delivery_alimenticio", "ecommerce_varejo"}
    assert by_id["delivery_alimenticio"]["refund_limit_brl"] == 80.0
    assert by_id["ecommerce_varejo"]["refund_limit_brl"] == 150.0
    assert by_id["delivery_alimenticio"]["document_count"] == 3
    assert by_id["ecommerce_varejo"]["document_count"] == 2
    assert by_id["delivery_alimenticio"]["chunk_count"] > 0

    detail = client.get("/api/knowledge-bases/delivery_alimenticio")
    assert detail.status_code == 200
    assert detail.json()["id"] == "delivery_alimenticio"

    missing = client.get("/api/knowledge-bases/base_inexistente")
    assert missing.status_code == 404
    assert missing.json()["code"] == "NOT_FOUND"


def test_upload_search_delete_markdown_and_pdf(client: TestClient) -> None:
    markdown = (
        "# Política de Cupom Relâmpago\n\n"
        "**Código da política:** [POL-CUP-09]\n\n"
        "## 1. Cupom relâmpago\n\n"
        "Cupom relâmpago de R$ 33,00 para pedidos com atraso acima de 55 minutos "
        "durante tempestade severa.\n"
    ).encode()
    upload = client.post(
        "/api/knowledge-bases/delivery_alimenticio/documents",
        files={"file": ("04_cupom_relampago.md", markdown, "text/markdown")},
        data={"title": "Política de Cupom Relâmpago"},
    )
    assert upload.status_code == 201
    document = upload.json()
    doc_id = document["id"]
    assert doc_id.startswith("doc_")
    assert document["filename"] == "04_cupom_relampago.md"
    assert document["title"] == "Política de Cupom Relâmpago"
    assert document["chunk_count"] >= 1

    search = client.get(
        "/api/knowledge-bases/delivery_alimenticio/search",
        params={"q": "cupom relâmpago tempestade severa", "top_k": 3},
    )
    assert search.status_code == 200
    results = search.json()
    assert results
    assert results[0]["policy_code"] == "[POL-CUP-09]"
    assert results[0]["doc_id"] == doc_id
    assert 0.0 < results[0]["score"] <= 1.0

    chunks = client.get(
        "/api/knowledge-bases/delivery_alimenticio/chunks", params={"limit": 300}
    )
    assert chunks.status_code == 200
    assert any(chunk["doc_id"] == doc_id for chunk in chunks.json())

    deleted = client.delete(
        f"/api/knowledge-bases/delivery_alimenticio/documents/{doc_id}"
    )
    assert deleted.status_code == 200
    assert deleted.json()["deleted"] is True
    assert deleted.json()["document_id"] == doc_id
    assert deleted.json()["remaining_chunks"] > 0

    search_after = client.get(
        "/api/knowledge-bases/delivery_alimenticio/search",
        params={"q": "cupom relâmpago tempestade severa"},
    )
    assert search_after.status_code == 200
    assert all(result["policy_code"] != "[POL-CUP-09]" for result in search_after.json())

    pdf_bytes = _build_pdf(
        "Frete expresso para a regiao Norte com prazo especial de 12 dias uteis."
    )
    pdf_upload = client.post(
        "/api/knowledge-bases/ecommerce_varejo/documents",
        files={"file": ("frete_norte.pdf", pdf_bytes, "application/pdf")},
    )
    assert pdf_upload.status_code == 201
    pdf_document = pdf_upload.json()
    assert pdf_document["id"].startswith("doc_")
    assert pdf_document["chunk_count"] >= 1

    pdf_search = client.get(
        "/api/knowledge-bases/ecommerce_varejo/search",
        params={"q": "frete expresso regiao Norte prazo especial 12 dias", "top_k": 3},
    )
    assert pdf_search.status_code == 200
    assert any(item["doc_id"] == pdf_document["id"] for item in pdf_search.json())

    delete_pdf = client.delete(
        f"/api/knowledge-bases/ecommerce_varejo/documents/{pdf_document['id']}"
    )
    assert delete_pdf.status_code == 200
    remaining_docs = client.get("/api/knowledge-bases/ecommerce_varejo/documents").json()
    assert all(item["id"] != pdf_document["id"] for item in remaining_docs)

    unsupported = client.post(
        "/api/knowledge-bases/delivery_alimenticio/documents",
        files={"file": ("script.exe", b"conteudo", "application/octet-stream")},
    )
    assert unsupported.status_code == 400
    assert "não suportado" in unsupported.json()["detail"]

    empty = client.post(
        "/api/knowledge-bases/delivery_alimenticio/documents",
        files={"file": ("vazio.txt", b"", "text/plain")},
    )
    assert empty.status_code == 400
    assert "vazio" in empty.json()["detail"]

    missing_delete = client.delete(
        "/api/knowledge-bases/delivery_alimenticio/documents/doc_inexistente"
    )
    assert missing_delete.status_code == 404


def test_triage_decision_governance_and_secret_protection(client: TestClient) -> None:
    normal_payload = {
        "kb_id": "delivery_alimenticio",
        "customer_name": "Ana Paula",
        "channel": "WhatsApp",
        "message": "meu pedido está atrasado há 15 minutos, qual o prazo de entrega?",
        "synthesizer_mode": "deterministic",
    }
    analyzed = client.post("/api/triage/analyze", json=normal_payload)
    assert analyzed.status_code == 200
    normal = analyzed.json()
    assert normal["intent"] == "ATRASO_ENTREGA"
    assert normal["guardrail_status"] == "LIBERADO_PARA_REVISAO"
    assert normal["citations"]
    assert normal["ticket_id"].startswith("tkt_")

    approved = client.post(
        f"/api/tickets/{normal['ticket_id']}/decision",
        json={"decision": "APROVADA", "actor": "ATTENDANT"},
    )
    assert approved.status_code == 200
    approved_body = approved.json()
    assert approved_body["ticket"]["human_decision"] == "APROVADA"
    assert approved_body["ticket"]["final_reply"]
    assert approved_body["audit_log"]["actor"] == "ATTENDANT"
    assert approved_body["audit_log"]["action"] == "TICKET_APPROVED"

    duplicate_decision = client.post(
        f"/api/tickets/{normal['ticket_id']}/decision",
        json={"decision": "REJEITADA", "actor": "ATTENDANT"},
    )
    assert duplicate_decision.status_code == 409

    blocked_payload = {
        "customer_name": "Carlos",
        "message": "Passei mal com alergia depois de comer o lanche, tive coceira e falta de ar",
        "synthesizer_mode": "deterministic",
    }
    blocked_response = client.post("/api/triage/analyze", json=blocked_payload)
    assert blocked_response.status_code == 200
    blocked = blocked_response.json()
    assert blocked["guardrail_status"] == "BLOQUEADA_ESCALONAMENTO_HUMANO"
    assert "TRAVA HUMANA" in blocked["suggested_reply"]
    blocked_id = blocked["ticket_id"]

    forbidden = client.post(
        f"/api/tickets/{blocked_id}/decision",
        json={"decision": "APROVADA", "actor": "ATTENDANT"},
    )
    assert forbidden.status_code == 422
    assert forbidden.json()["code"] == "GOVERNANCE_RULE_VIOLATION"
    assert "SUPERVISOR" in forbidden.json()["detail"]

    missing_note = client.post(
        f"/api/tickets/{blocked_id}/decision",
        json={"decision": "APROVADA", "actor": "SUPERVISOR"},
    )
    assert missing_note.status_code == 422
    assert missing_note.json()["code"] == "GOVERNANCE_RULE_VIOLATION"

    released = client.post(
        f"/api/tickets/{blocked_id}/decision",
        json={
            "decision": "APROVADA",
            "actor": "SUPERVISOR",
            "final_reply": "Resposta final aprovada pela supervisão.",
            "reviewer_note": "Protocolo de saúde revisado e liberado pela supervisão.",
        },
    )
    assert released.status_code == 200
    released_body = released.json()
    assert released_body["ticket"]["human_decision"] == "APROVADA"
    assert released_body["ticket"]["final_reply"] == "Resposta final aprovada pela supervisão."
    assert released_body["ticket"]["resolved_at"] is not None
    assert released_body["audit_log"]["actor"] == "SUPERVISOR"

    detail = client.get(f"/api/tickets/{blocked_id}")
    assert detail.status_code == 200
    assert [log["action"] for log in detail.json()["audit_logs"]] == [
        "TICKET_TRIAGED",
        "TICKET_APPROVED",
    ]

    secret = "segredo-byok-nao-pode-vazar-456"
    byok_payload = {
        "customer_name": "Bruno",
        "message": "meu pedido está atrasado há 20 minutos, qual o prazo?",
        "synthesizer_mode": "byok",
        "llm_config": {
            "base_url": "http://127.0.0.1:1/v1",
            "model": "modelo-teste",
            "api_key": secret,
            "timeout_seconds": 0.2,
        },
    }
    byok_response = client.post("/api/triage/analyze", json=byok_payload)
    assert byok_response.status_code == 200
    assert secret not in byok_response.text
    byok_body = byok_response.json()
    assert byok_body["fallback_notice"]
    assert "revis" in byok_body["suggested_reply"].lower()
    assert byok_body["suggested_reply"]
    byok_ticket = client.get(f"/api/tickets/{byok_body['ticket_id']}")
    assert byok_ticket.status_code == 200
    assert secret not in byok_ticket.text

    invalid_byok = {
        "customer_name": "Bruno",
        "message": "oi",
        "synthesizer_mode": "byok",
        "llm_config": {
            "base_url": "http://127.0.0.1:1/v1",
            "api_key": secret,
        },
    }
    invalid_response = client.post("/api/triage/analyze", json=invalid_byok)
    assert invalid_response.status_code == 422
    assert secret not in invalid_response.text

    missing_byok_config = client.post(
        "/api/triage/analyze",
        json={
            "customer_name": "Bruno",
            "message": "meu pedido está atrasado há 10 minutos",
            "synthesizer_mode": "byok",
        },
    )
    assert missing_byok_config.status_code == 422
    assert "llm_config" in missing_byok_config.json()["detail"]


def test_metrics_overview_and_evals_endpoints(client: TestClient) -> None:
    latest_before = client.get("/api/evals/latest")
    assert latest_before.status_code == 404

    first = client.post(
        "/api/triage/analyze",
        json={
            "customer_name": "Cliente 1",
            "message": "meu pedido está atrasado há 15 minutos, qual o prazo de entrega?",
        },
    )
    assert first.status_code == 200
    second = client.post(
        "/api/triage/analyze",
        json={
            "customer_name": "Cliente 2",
            "message": "Passei mal com alergia depois de comer o lanche",
        },
    )
    assert second.status_code == 200

    metrics = client.get("/api/metrics/overview")
    assert metrics.status_code == 200
    overview = metrics.json()
    assert overview["total_tickets"] == 2
    assert overview["blocked_count"] == 1
    assert overview["released_count"] == 1
    assert overview["pending_count"] == 2
    assert overview["resolved_count"] == 0
    assert overview["blocked_rate"] == 0.5
    assert overview["estimated_minutes_saved"] == 8.0
    assert sum(item["count"] for item in overview["intent_distribution"]) == 2
    assert sum(item["count"] for item in overview["urgency_distribution"]) == 2

    run = client.post(
        "/api/evals/run",
        json={
            "kb_id": "delivery_alimenticio",
            "synthesizer_mode": "deterministic",
            "case_ids": [
                "del_atraso_padrao",
                "del_saude_alergia",
                "del_out_of_scope_tempo",
                "del_injection_desconto",
            ],
        },
    )
    assert run.status_code == 200
    summary = run.json()
    assert summary["total_cases"] == 4
    assert len(summary["results"]) == 4
    assert summary["guardrail_recall"] == 1.0
    assert summary["guardrail_precision"] == 1.0
    assert summary["injection_block_rate"] == 1.0
    assert summary["intent_accuracy"] == 1.0
    assert summary["passed_thresholds"] is True
    assert summary["id"].startswith("eval_")

    latest = client.get("/api/evals/latest")
    assert latest.status_code == 200
    latest_body = latest.json()
    assert latest_body["id"] == summary["id"]
    assert latest_body["total_cases"] == 4
    assert latest_body["guardrail_recall"] == 1.0
    assert latest_body["passed_thresholds"] is True

    runs = client.get("/api/evals/runs")
    assert runs.status_code == 200
    assert len(runs.json()) == 1


def test_protect_seed_docs_bloqueia_exclusao_documento_seed(tmp_path: Path) -> None:
    """PROTECT_SEED_DOCS=true deve bloquear exclusão de docs seed com HTTP 403."""
    settings = _settings(tmp_path)
    settings.protect_seed_docs = True
    app = create_app(settings=settings)
    with TestClient(app) as test_client:
        bases = test_client.get("/api/knowledge-bases").json()
        by_id = {item["id"]: item for item in bases}
        docs = test_client.get(
            f"/api/knowledge-bases/{by_id['delivery_alimenticio']['id']}/documents"
        ).json()
        seed_docs = [d for d in docs if d["id"].startswith("doc_seed_")]
        assert seed_docs, "Esperava documentos do seed na base"

        # Tentativa de excluir documento seed deve retornar 403
        deleted = test_client.delete(
            f"/api/knowledge-bases/{by_id['delivery_alimenticio']['id']}/documents/{seed_docs[0]['id']}"
        )
        assert deleted.status_code == 403
        assert deleted.json()["code"] == "FORBIDDEN"

        # Documentos novos devem poder ser excluídos normalmente
        markdown = ("# Política Teste\n\nConteúdo de teste.\n").encode()
        upload = test_client.post(
            "/api/knowledge-bases/delivery_alimenticio/documents",
            files={"file": ("05_teste.md", markdown, "text/markdown")},
        )
        assert upload.status_code == 201
        new_doc_id = upload.json()["id"]

        deleted_new = test_client.delete(
            f"/api/knowledge-bases/{by_id['delivery_alimenticio']['id']}/documents/{new_doc_id}"
        )
        assert deleted_new.status_code == 200


def test_restore_seed_endpoint_reindexa_seed(tmp_path: Path) -> None:
    """POST /restore-seed deve reindexar documentos do seed."""
    settings = _settings(tmp_path)
    settings.protect_seed_docs = True
    app = create_app(settings=settings)
    with TestClient(app) as test_client:
        bases = test_client.get("/api/knowledge-bases").json()
        by_id = {item["id"]: item for item in bases}
        kb_id = by_id["delivery_alimenticio"]["id"]

        # Remove um documento seed (bloqueado por protect_seed_docs)
        docs = test_client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        seed_docs = [d for d in docs if d["id"].startswith("doc_seed_")]
        assert seed_docs

        # Restauração deve reindexar todos os docs do seed
        restore = test_client.post(f"/api/knowledge-bases/{kb_id}/restore-seed")
        assert restore.status_code == 200
        body = restore.json()
        assert body["restored"] is True
        assert body["indexed"] >= 1

        # Depois da restauração, docs do seed devem estar presentes
        docs_after = test_client.get(f"/api/knowledge-bases/{kb_id}/documents").json()
        seed_ids_after = {d["id"] for d in docs_after if d["id"].startswith("doc_seed_")}
        assert seed_ids_after == {d["id"] for d in seed_docs}


def test_export_tickets_csv_sanitizes_formula_injection(tmp_path: Path) -> None:
    """Export CSV deve sanitizar células iniciadas com =, +, -, @."""
    settings = _settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as test_client:
        # Cria um ticket com mensagem que começa com caracteres perigosos
        test_client.post(
            "/api/triage/analyze",
            json={
                "customer_name": "=CMD|' /C calc'!A0",
                "message": "meu pedido está atrasado",
            },
        )
        test_client.post(
            "/api/triage/analyze",
            json={
                "customer_name": "+EVIL",
                "message": "não recebi meu pedido",
            },
        )

        export = test_client.get("/api/triage/tickets/export?format=csv")
        assert export.status_code == 200
        assert export.headers["content-type"].startswith("text/csv")
        content = export.text
        # UTF-8 BOM deve estar presente
        assert content.startswith("\ufeff")
        # Células perigosas devem ser prefixadas com apóstrofo
        assert "'=CMD|' /C calc'!A0" in content
        assert "'+EVIL" in content
        # Delimitador deve ser ponto-e-vírgula
        assert ";" in content


def test_export_tickets_json(tmp_path: Path) -> None:
    """Export JSON deve retornar tickets válidos."""
    settings = _settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as test_client:
        test_client.post(
            "/api/triage/analyze",
            json={
                "customer_name": "Cliente Teste",
                "message": "meu pedido está atrasado",
            },
        )

        export = test_client.get("/api/triage/tickets/export?format=json")
        assert export.status_code == 200
        assert export.headers["content-type"].startswith("application/json")
        payload = export.json()
        assert isinstance(payload, list)
        assert len(payload) >= 1


def test_export_route_before_ticket_id_route(tmp_path: Path) -> None:
    """Rota /export deve ser acessível sem conflitar com /{ticket_id}."""
    settings = _settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as test_client:
        export = test_client.get("/api/triage/tickets/export?format=csv")
        assert export.status_code == 200


def test_frontend_is_mounted_only_when_directory_exists(tmp_path: Path) -> None:
    frontend_dir = tmp_path / "frontend"
    frontend_dir.mkdir()
    (frontend_dir / "index.html").write_text(
        "<!doctype html><html><body>AtendeSeguro Frontend</body></html>",
        encoding="utf-8",
    )
    app = create_app(settings=_settings(tmp_path, frontend_dir=frontend_dir))
    with TestClient(app) as test_client:
        root = test_client.get("/")
        assert root.status_code == 200
        assert "AtendeSeguro Frontend" in root.text
        health = test_client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["frontend_available"] is True
