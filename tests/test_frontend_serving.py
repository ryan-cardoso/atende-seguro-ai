"""Testes de entrega do frontend estático offline e integração com a API."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import PROJECT_ROOT, Settings
from app.main import create_app

FRONTEND_DIR = PROJECT_ROOT / "frontend"


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        database_path=tmp_path / "frontend_test.db",
        knowledge_bases_dir=PROJECT_ROOT / "data" / "knowledge_bases",
        evals_dataset_path=PROJECT_ROOT / "data" / "evals" / "customer_messages_ptbr.json",
        frontend_dir=FRONTEND_DIR,
    )


@pytest.fixture()
def client(tmp_path: Path) -> Iterator[TestClient]:
    app = create_app(settings=_settings(tmp_path))
    with TestClient(app) as test_client:
        yield test_client


def test_frontend_pages_and_assets_are_served_with_expected_content(
    client: TestClient,
) -> None:
    root = client.get("/")
    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    html = root.text
    assert "AtendeSeguro AI" in html
    assert "Copiloto de Triagem, RAG e Trava Humana" in html
    assert "Mesa do Atendente" in html
    assert "Base de Conhecimento" in html
    assert "Fila &amp; Auditoria" in html
    assert "Qualidade, Métricas &amp; Evals" in html
    assert 'href="/css/styles.css"' in html
    assert 'src="/js/app.js"' in html
    assert "Dados locais • Nenhuma chave gravada" in html

    styles = client.get("/css/styles.css")
    assert styles.status_code == 200
    assert "text/css" in styles.headers["content-type"]
    assert "--brand" in styles.text
    assert ".desk-grid" in styles.text
    assert "@media" in styles.text

    api_js = client.get("/js/api.js")
    assert api_js.status_code == 200
    assert "javascript" in api_js.headers["content-type"]
    assert "/api/triage/analyze" in api_js.text
    assert "X-LLM-API-Key" in api_js.text

    state_js = client.get("/js/state.js")
    assert state_js.status_code == 200
    assert "javascript" in state_js.headers["content-type"]
    assert "delivery_alimenticio" in state_js.text
    assert "ecommerce_varejo" in state_js.text

    app_js = client.get("/js/app.js")
    assert app_js.status_code == 200
    assert "javascript" in app_js.headers["content-type"]
    assert "loadKnowledgeBases" in app_js.text
    assert "renderTriageResult" in app_js.text
    assert "handleRunEvals" in app_js.text

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["frontend_available"] is True
    assert health.json()["knowledge_base_count"] == 2

    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "swagger" in docs.text.lower()


def test_frontend_assets_are_offline_and_avoid_unsafe_dom_apis() -> None:
    html = (FRONTEND_DIR / "index.html").read_text(encoding="utf-8")
    css = (FRONTEND_DIR / "css" / "styles.css").read_text(encoding="utf-8")
    js_files = [
        FRONTEND_DIR / "js" / "api.js",
        FRONTEND_DIR / "js" / "state.js",
        FRONTEND_DIR / "js" / "app.js",
    ]

    lowered_html = html.lower()
    for marker in ("https://cdn", "http://cdn", "unpkg.com", "jsdelivr.net", "cdnjs."):
        assert marker not in lowered_html
        assert marker not in css.lower()
    assert '<script src="http' not in lowered_html
    assert 'href="http' not in lowered_html

    for path in js_files:
        content = path.read_text(encoding="utf-8")
        assert path.stat().st_size > 100
        for unsafe in (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "document.write",
            "localStorage",
            "sessionStorage",
            "eval(",
        ):
            assert unsafe not in content, f"{unsafe} encontrado em {path.name}"
        assert "https://cdn" not in content.lower()

    app_js = (FRONTEND_DIR / "js" / "app.js").read_text(encoding="utf-8")
    assert "textContent" in app_js
    assert "createElement" in app_js
    assert "X-LLM-API-Key" in (FRONTEND_DIR / "js" / "api.js").read_text(
        encoding="utf-8"
    )
    assert "localStorage" not in (FRONTEND_DIR / "js" / "api.js").read_text(
        encoding="utf-8"
    )


def test_byok_header_key_is_accepted_without_body_secret_or_leak(
    client: TestClient,
) -> None:
    secret = "chave-byok-header-somente-memoria-123"
    response = client.post(
        "/api/triage/analyze",
        headers={"X-LLM-API-Key": secret},
        json={
            "kb_id": "delivery_alimenticio",
            "customer_name": "Cliente Header",
            "channel": "WhatsApp",
            "message": "meu pedido está atrasado há 20 minutos, qual o prazo?",
            "synthesizer_mode": "byok",
            "llm_config": {
                "base_url": "http://127.0.0.1:1/v1",
                "model": "modelo-teste",
                "timeout_seconds": 0.2,
            },
        },
    )
    assert response.status_code == 200
    assert secret not in response.text
    body = response.json()
    assert body["fallback_notice"]

    ticket = client.get(f"/api/tickets/{body['ticket_id']}")
    assert ticket.status_code == 200
    assert secret not in ticket.text
