"""Testes do motor RAG híbrido: parser, chunker, seed e retriever."""

from __future__ import annotations

import textwrap
from collections.abc import Sequence

import pytest

from app.config import get_settings
from app.rag.chunker import chunk_document
from app.rag.indexer import ensure_seed_documents_indexed, index_document, seed_document_id
from app.rag.parser import DocumentParseError, parse_document
from app.rag.retriever import (
    DenseEmbedder,
    HybridKnowledgeRetriever,
    normalize_search_text,
    tokenize,
)
from app.storage.database import Database
from app.storage.repositories import KnowledgeChunkRepository, KnowledgeDocumentRepository


def _build_pdf(text: str | None) -> bytes:
    """Gera um PDF 1.4 mínimo com uma página e texto ASCII em Helvetica."""
    content_stream = b""
    if text:
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        content_stream = (
            f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("latin-1")
        )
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


@pytest.fixture()
def seeded_database(database: Database) -> Database:
    """Banco com os 5 documentos do seed já parseados e indexados em chunks."""
    settings = get_settings()
    base_dir = settings.resolve_path(settings.knowledge_bases_dir)
    ensure_seed_documents_indexed(database, knowledge_bases_dir=base_dir)
    return database


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def test_parse_markdown_normalizes_newlines_and_extracts_title() -> None:
    raw = (
        "# Pol\u00edtica de Teste\r\n\r\nTexto com espa\u00e7os   \r\n"
        "linha 2\r\n\r\n\r\n\r\nfim\r\n"
    ).encode("utf-8")
    parsed = parse_document("politica.md", raw)

    assert parsed.filename == "politica.md"
    assert parsed.extension == ".md"
    assert parsed.title == "Pol\u00edtica de Teste"
    assert "\r" not in parsed.text
    assert "espa\u00e7os   \n" not in parsed.text
    assert "\n\n\n" not in parsed.text
    assert parsed.text.endswith("fim")


def test_parse_txt_falls_back_to_filename_as_title() -> None:
    parsed = parse_document("aviso_importante.txt", b"Aviso importante\r\nsobre entrega")

    assert parsed.title == "Aviso Importante"
    assert parsed.text == "Aviso importante\nsobre entrega"


def test_parse_pdf_with_extractable_text() -> None:
    pdf = _build_pdf("Direito de arrependimento em 7 dias corridos.")
    parsed = parse_document("devolucao.pdf", pdf)

    assert parsed.extension == ".pdf"
    assert "arrependimento" in parsed.text
    assert "7 dias" in parsed.text


def test_parse_pdf_without_text_raises_clear_error() -> None:
    blank_pdf = _build_pdf(None)
    with pytest.raises(DocumentParseError) as exc_info:
        parse_document("digitalizado.pdf", blank_pdf)

    message = str(exc_info.value).lower()
    assert "texto" in message
    assert "imagem" in message or "digitalizado" in message


def test_parse_rejects_unsupported_empty_and_corrupted_files() -> None:
    with pytest.raises(DocumentParseError, match="não suportado"):
        parse_document("arquivo.docx", b"conteudo")
    with pytest.raises(DocumentParseError):
        parse_document("quebrado.pdf", b"%PDF-conteudo-invalido")
    with pytest.raises(DocumentParseError):
        parse_document("vazio.txt", b"   \n\n  ")


# ---------------------------------------------------------------------------
# Chunker
# ---------------------------------------------------------------------------


def test_chunker_preserves_hierarchy_policy_code_and_indexes() -> None:
    markdown = textwrap.dedent(
        """\
        # Pol\u00edtica de Teste

        **C\u00f3digo da pol\u00edtica:** [POL-TST-01]

        ## 1. Primeira se\u00e7\u00e3o

        Conte\u00fado da primeira se\u00e7\u00e3o com R$ 80,00 de limite.

        ## 2. Segunda se\u00e7\u00e3o

        ### 2.1 Subse\u00e7\u00e3o detalhada

        Conte\u00fado detalhado da subse\u00e7\u00e3o.
        """
    )
    chunks = chunk_document(markdown, max_chars=900, overlap_chars=150)

    titles = [chunk.section_title for chunk in chunks]
    assert "Pol\u00edtica de Teste" in titles
    assert "1. Primeira se\u00e7\u00e3o" in titles
    assert "2. Segunda se\u00e7\u00e3o \u203a 2.1 Subse\u00e7\u00e3o detalhada" in titles
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.policy_code == "[POL-TST-01]" for chunk in chunks)
    assert any("## 1. Primeira se\u00e7\u00e3o" in chunk.content for chunk in chunks)
    assert any("### 2.1 Subse\u00e7\u00e3o detalhada" in chunk.content for chunk in chunks)


def test_chunker_handles_plain_text_without_headings() -> None:
    chunks = chunk_document(
        "Texto simples sem t\u00edtulos markdown sobre entregas.", doc_title="Aviso"
    )

    assert len(chunks) == 1
    assert chunks[0].section_title == "Aviso"
    assert chunks[0].policy_code is None
    assert chunks[0].chunk_index == 0


def test_chunker_splits_long_section_with_overlap_and_max_chars() -> None:
    paragraph = (
        "O prazo padrao de entrega e de 35 a 50 minutos e deve ser respeitado "
        "em todos os pedidos confirmados."
    )
    body = "\n\n".join(f"Paragrafo {index}: {paragraph}" for index in range(1, 9))
    markdown = f"# Manual Operacional\n\n## 1. Regras longas\n\n{body}\n"
    max_chars = 220

    chunks = chunk_document(
        markdown, doc_title="Manual Operacional", max_chars=max_chars, overlap_chars=60
    )
    long_chunks = [chunk for chunk in chunks if chunk.section_title == "1. Regras longas"]

    assert len(long_chunks) >= 3
    assert all(len(chunk.content) <= max_chars for chunk in chunks)
    assert all(chunk.content.startswith("## 1. Regras longas") for chunk in long_chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))

    def collapse(value: str) -> str:
        return " ".join(value.split())

    for previous, following in zip(long_chunks, long_chunks[1:], strict=False):
        probe = collapse(previous.content)[-30:]
        assert probe in collapse(following.content)


def test_chunker_validates_invalid_configuration_and_empty_text() -> None:
    with pytest.raises(ValueError):
        chunk_document("")
    with pytest.raises(ValueError):
        chunk_document("# Doc\n\nConteudo", max_chars=40)
    with pytest.raises(ValueError):
        chunk_document("# Doc\n\nConteudo", max_chars=200, overlap_chars=200)


# ---------------------------------------------------------------------------
# Seed indexado / idempotência
# ---------------------------------------------------------------------------


def test_seed_indexing_is_idempotent_and_populates_all_chunks(seeded_database: Database) -> None:
    settings = get_settings()
    base_dir = settings.resolve_path(settings.knowledge_bases_dir)
    documents = KnowledgeDocumentRepository(seeded_database)
    chunks = KnowledgeChunkRepository(seeded_database)

    delivery_docs = documents.list_by_kb("delivery_alimenticio")
    ecommerce_docs = documents.list_by_kb("ecommerce_varejo")
    assert len(delivery_docs) == 3
    assert len(ecommerce_docs) == 2
    assert seeded_database.count_rows("knowledge_docs") == 5

    first_snapshot: dict[str, tuple[int, list[str]]] = {}
    for document in [*delivery_docs, *ecommerce_docs]:
        document_chunks = chunks.list_by_doc(document.id)
        assert document.chunk_count == len(document_chunks) > 0
        first_snapshot[document.id] = (
            document.chunk_count,
            [chunk.id for chunk in document_chunks],
        )

    delivery_codes = {chunk.policy_code for chunk in chunks.list_by_kb("delivery_alimenticio")}
    ecommerce_codes = {chunk.policy_code for chunk in chunks.list_by_kb("ecommerce_varejo")}
    assert {"[POL-ENT-01]", "[POL-REE-02]", "[POL-SEG-01]"} <= delivery_codes
    assert {"[POL-LOG-01]", "[POL-GAR-01]"} <= ecommerce_codes

    seed_alergias_id = seed_document_id(
        "delivery_alimenticio", "03_alergias_higiene_e_seguranca.md"
    )
    assert documents.get(seed_alergias_id) is not None

    total_chunks_before = seeded_database.count_rows("knowledge_chunks")
    indexed_again = ensure_seed_documents_indexed(seeded_database, knowledge_bases_dir=base_dir)
    assert indexed_again == 5

    assert seeded_database.count_rows("knowledge_docs") == 5
    assert seeded_database.count_rows("knowledge_chunks") == total_chunks_before
    for doc_id, (chunk_count, chunk_ids) in first_snapshot.items():
        current_chunks = chunks.list_by_doc(doc_id)
        assert len(current_chunks) == chunk_count
        assert [chunk.id for chunk in current_chunks] == chunk_ids


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------


def test_tokenizer_handles_accents_and_keeps_critical_terms() -> None:
    assert normalize_search_text("Devolu\u00e7\u00e3o ATRASADO") == "devolucao atrasado"

    tokens = tokenize("N\u00e3o quero sem estorno acima de R$ 120 no PIX")
    for critical in ("nao", "sem", "estorno", "acima", "120", "pix"):
        assert critical in tokens
    assert "de" not in tokens


def test_retriever_search_precision_in_both_knowledge_bases(seeded_database: Database) -> None:
    retriever = HybridKnowledgeRetriever(seeded_database)
    cases = [
        (
            "delivery_alimenticio",
            "meu pedido ta atrasdo por causa da chuva, qual o prazo?",
            "[POL-ENT-01]",
        ),
        (
            "delivery_alimenticio",
            "quero estorno de R$ 120 porque veio faltando item",
            "[POL-REE-02]",
        ),
        (
            "delivery_alimenticio",
            "passei mal com alergia depois de comer o lanche",
            "[POL-SEG-01]",
        ),
        (
            "delivery_alimenticio",
            "achei um plastico na comida",
            "[POL-SEG-01]",
        ),
        (
            "ecommerce_varejo",
            "comprei online e quero desistir da compra em 7 dias",
            "[POL-GAR-01]",
        ),
        (
            "ecommerce_varejo",
            "meu rastreio esta parado ha 4 dias uteis",
            "[POL-LOG-01]",
        ),
    ]

    for kb_id, query, expected_policy in cases:
        results = retriever.search(kb_id, query, top_k=4)
        assert results, f"Nenhum resultado para: {query}"
        assert results[0].policy_code == expected_policy, (
            query,
            [result.policy_code for result in results],
            [result.score for result in results],
        )
        assert results[0].kb_id == kb_id
        assert results[0].method == "lexical"
        assert 0.0 < results[0].score <= 1.0
        assert all(0.0 <= result.score <= 1.0 for result in results)
        assert [result.score for result in results] == sorted(
            [result.score for result in results], reverse=True
        )
        assert results[0].doc_title
        assert results[0].filename
        assert results[0].section_title
        assert results[0].content


def test_retriever_out_of_scope_query_stays_below_threshold(seeded_database: Database) -> None:
    retriever = HybridKnowledgeRetriever(seeded_database)
    threshold = get_settings().min_retrieval_score
    query = "Qual a previsão do tempo ou vocês vendem pneu?"

    for kb_id in ("delivery_alimenticio", "ecommerce_varejo"):
        results = retriever.search(kb_id, query, top_k=4)
        top_score = results[0].score if results else 0.0
        assert top_score < threshold, (kb_id, top_score, threshold)


def test_retriever_ignores_greetings_and_isolates_knowledge_bases(
    seeded_database: Database,
) -> None:
    retriever = HybridKnowledgeRetriever(seeded_database)

    assert retriever.search("delivery_alimenticio", "bom dia") == []
    assert retriever.search("delivery_alimenticio", "   ") == []

    results = retriever.search("ecommerce_varejo", "alergia na comida", top_k=4)
    assert all(result.kb_id == "ecommerce_varejo" for result in results)


def test_retriever_reindex_picks_up_new_uploaded_document(seeded_database: Database) -> None:
    retriever = HybridKnowledgeRetriever(seeded_database)
    initial_total = retriever.reindex("delivery_alimenticio")

    document = index_document(
        seeded_database,
        kb_id="delivery_alimenticio",
        filename="04_cupom_especial.md",
        content=(
            "# Política de Cupom Extra\n\n"
            "**Código da política:** [POL-CUP-04]\n\n"
            "## 1. Cupom especial\n\n"
            "Cupom especial de R$ 22,00 para pedidos com atraso acima de 60 minutos."
        ),
        title="Política de Cupom Extra",
    )
    assert document.chunk_count > 0

    new_total = retriever.reindex("delivery_alimenticio")
    assert new_total == initial_total + document.chunk_count

    results = retriever.search(
        "delivery_alimenticio", "cupom especial atraso acima de 60 minutos"
    )
    assert results
    assert results[0].policy_code == "[POL-CUP-04]"


def test_dense_embeddings_fallback_is_silent(
    seeded_database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    import app.rag.retriever as retriever_module

    def _unavailable(*_args: object, **_kwargs: object) -> None:
        raise ImportError("fastembed nao instalado")

    monkeypatch.setattr(retriever_module, "FastEmbedDenseBackend", _unavailable)
    retriever = HybridKnowledgeRetriever(seeded_database, enable_dense_embeddings=True)
    results = retriever.search("delivery_alimenticio", "meu pedido atrasado na chuva")

    assert results
    assert results[0].policy_code == "[POL-ENT-01]"
    assert all(result.method == "lexical" for result in results)
    assert retriever.last_dense_fallback is True


class _FakeDenseBackend:
    """Backend denso determinístico para validar a fusão híbrida."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        normalized = normalize_search_text(text)
        return [
            1.0 if "alergia" in normalized else 0.0,
            1.0 if "chuva" in normalized else 0.0,
            0.1,
        ]


def test_dense_backend_fusion_marks_results_as_hybrid(seeded_database: Database) -> None:
    backend: DenseEmbedder = _FakeDenseBackend()
    retriever = HybridKnowledgeRetriever(seeded_database, dense_backend=backend)
    results = retriever.search("delivery_alimenticio", "alergia", top_k=3)

    assert results
    assert all(result.method == "hybrid" for result in results)
    assert any(result.policy_code == "[POL-SEG-01]" for result in results)
    assert all(0.0 <= result.score <= 1.0 for result in results)
    assert retriever.last_dense_fallback is False
