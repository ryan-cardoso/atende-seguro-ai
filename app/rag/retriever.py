"""Recuperação híbrida: BM25 + TF-IDF de palavras e n-gramas + embeddings opcionais."""

from __future__ import annotations

import logging
import math
import re
import unicodedata
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol

from rank_bm25 import BM25Okapi

from app.schemas.knowledge import RetrievedChunk
from app.storage.database import Database

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]+")
_CHAR_NGRAM_SIZE = 3
_BM25_SATURATION_K = 6.0
_BM25_WEIGHT = 0.10
_WORD_COSINE_WEIGHT = 0.55
_CHAR_COSINE_WEIGHT = 0.35
_DENSE_WEIGHT = 0.20
_MIN_SCORE = 0.01

# Apenas palavras funcionais e saudações são descartadas no matching.
# Termos críticos para o negócio (ex.: "nao", "sem", "acima", "pix", "nunca")
# são proibidos nesta lista para nunca serem removidos.
CRITICAL_TERMS: frozenset[str] = frozenset(
    {"nao", "sem", "acima", "abaixo", "pix", "nunca", "jamais", "apenas", "somente"}
)
STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "o", "as", "os", "um", "uma", "uns", "umas",
        "de", "do", "da", "dos", "das", "em", "no", "na", "nos", "nas", "ao", "aos",
        "por", "pelo", "pela", "pelos", "pelas", "para", "pra", "pro", "pros", "pras",
        "com", "e", "ou", "que", "se", "mas", "como", "quando", "onde", "porque", "pq",
        "qual", "quais", "quem", "cujo", "cuja",
        "eu", "voce", "voces", "vc", "vcs", "meu", "minha", "meus", "minhas",
        "seu", "sua", "seus", "suas", "ele", "ela", "eles", "elas",
        "ta", "to", "tava", "estou", "esta", "este", "estao", "sao", "ser", "foi",
        "era", "sou", "tem", "tenho", "ha", "ja", "la", "aqui", "entao", "tambem",
        "muito", "mt", "mais", "so",
        "oi", "ola", "bom", "boa", "dia", "tarde", "noite", "obrigado", "obrigada",
    }
)
assert not (CRITICAL_TERMS & STOPWORDS), "Termos críticos não podem ser stopwords."


def normalize_search_text(text: str) -> str:
    """Normaliza caixa e acentos apenas para matching, preservando o conteúdo original."""
    decomposed = unicodedata.normalize("NFKD", text)
    without_accents = "".join(char for char in decomposed if not unicodedata.combining(char))
    return without_accents.lower()


def tokenize(text: str) -> list[str]:
    """Tokeniza texto PT-BR sem remover palavras críticas como 'não', 'sem', 'pix'."""
    normalized = normalize_search_text(text)
    return [
        token
        for token in _WORD_RE.findall(normalized)
        if (len(token) >= 2 or token.isdigit())
        and token not in STOPWORDS
    ]


def _char_ngrams(tokens: Sequence[str], size: int = _CHAR_NGRAM_SIZE) -> Counter[str]:
    grams: Counter[str] = Counter()
    for token in tokens:
        padded = f"^{token}$"
        if len(padded) < size:
            grams[padded] += 1
            continue
        for index in range(len(padded) - size + 1):
            grams[padded[index : index + size]] += 1
    return grams


def _tfidf_vectors(
    counters: Sequence[Counter[str]],
) -> tuple[list[dict[str, float]], dict[str, float]]:
    total_docs = len(counters)
    if total_docs == 0:
        return [], {}
    document_frequency: Counter[str] = Counter()
    for counter in counters:
        document_frequency.update(counter.keys())
    idf = {
        term: math.log((1 + total_docs) / (1 + frequency)) + 1.0
        for term, frequency in document_frequency.items()
    }
    vectors: list[dict[str, float]] = []
    for counter in counters:
        weights = {
            term: (1.0 + math.log(frequency)) * idf[term]
            for term, frequency in counter.items()
            if term in idf
        }
        norm = math.sqrt(sum(value * value for value in weights.values()))
        if norm > 0:
            weights = {term: value / norm for term, value in weights.items()}
        vectors.append(weights)
    return vectors, idf


def _query_vector(counter: Counter[str], idf: dict[str, float]) -> dict[str, float]:
    weights = {
        term: (1.0 + math.log(frequency)) * idf[term]
        for term, frequency in counter.items()
        if term in idf
    }
    norm = math.sqrt(sum(value * value for value in weights.values()))
    if norm > 0:
        weights = {term: value / norm for term, value in weights.items()}
    return weights


def _dot(left: dict[str, float], right: dict[str, float]) -> float:
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(term, 0.0) for term, value in left.items())


class DenseEmbedder(Protocol):
    """Contrato mínimo de um backend de embeddings densos plugável."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedDenseBackend:
    """Backend opcional baseado em fastembed (ONNX). Requer instalação e modelo locais."""

    def __init__(self, model_name: str) -> None:
        from fastembed import TextEmbedding  # import tardio: dependência opcional

        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        vectors = self._model.embed(list(texts))
        return [
            vector.tolist() if hasattr(vector, "tolist") else [float(x) for x in vector]
            for vector in vectors
        ]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


@dataclass(slots=True)
class _KbIndex:
    chunks: list[RetrievedChunk]
    tokens: list[list[str]]
    bm25: BM25Okapi | None
    word_vectors: list[dict[str, float]]
    word_idf: dict[str, float]
    char_vectors: list[dict[str, float]]
    char_idf: dict[str, float]
    dense_vectors: list[list[float]] | None = None
    dense_norms: list[float] = field(default_factory=list)


class KnowledgeRetriever(ABC):
    """Interface de um motor de recuperação de trechos da base de conhecimento."""

    @abstractmethod
    def search(self, kb_id: str, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Retorna os melhores trechos para a consulta, com score normalizado."""

    @abstractmethod
    def reindex(self, kb_id: str | None = None) -> int:
        """Reconstrói o índice em memória a partir do SQLite e retorna nº de chunks."""


class HybridKnowledgeRetriever(KnowledgeRetriever):
    """Motor híbrido determinístico com fallback lexical automático.

    A base lexical combina BM25, TF-IDF de palavras e TF-IDF de n-gramas de
    caracteres (tolerante a pequenos erros de digitação e acentos). Quando
    habilitado e disponível, um backend de embeddings densos é fundido ao score
    final; qualquer indisponibilidade faz fallback silencioso para o lexical.
    """

    def __init__(
        self,
        database: Database,
        *,
        enable_dense_embeddings: bool = False,
        dense_model_name: str = "BAAI/bge-small-en-v1.5",
        dense_backend: DenseEmbedder | None = None,
    ) -> None:
        self.database = database
        self.enable_dense_embeddings = enable_dense_embeddings or dense_backend is not None
        self.dense_model_name = dense_model_name
        self._dense_backend = dense_backend
        self._dense_checked = dense_backend is not None
        self._dense_failed = False
        self.last_dense_fallback = False
        self._indexes: dict[str, _KbIndex] = {}

    def _resolve_dense_backend(self) -> DenseEmbedder | None:
        if not self.enable_dense_embeddings or self._dense_failed:
            return None
        if self._dense_backend is not None:
            return self._dense_backend
        if not self._dense_checked:
            self._dense_checked = True
            try:
                self._dense_backend = FastEmbedDenseBackend(self.dense_model_name)
            except Exception as error:  # noqa: BLE001 - fallback para qualquer falha opcional
                logger.info("Embeddings densos indisponíveis; usando modo lexical: %s", error)
                self._dense_failed = True
                self.last_dense_fallback = True
                return None
        return self._dense_backend

    def _fetch_chunks(self, kb_id: str) -> list[RetrievedChunk]:
        with self.database.connect() as connection:
            rows = connection.execute(
                """
                SELECT c.id AS chunk_id, c.kb_id, c.doc_id, d.title AS doc_title,
                       d.filename, c.section_title, c.policy_code, c.chunk_index,
                       c.content
                FROM knowledge_chunks c
                JOIN knowledge_docs d ON d.id = c.doc_id
                WHERE c.kb_id = ?
                ORDER BY c.doc_id, c.chunk_index
                """,
                (kb_id,),
            ).fetchall()
        return [
            RetrievedChunk(
                chunk_id=row["chunk_id"],
                kb_id=row["kb_id"],
                doc_id=row["doc_id"],
                doc_title=row["doc_title"],
                filename=row["filename"],
                section_title=row["section_title"],
                policy_code=row["policy_code"],
                chunk_index=row["chunk_index"],
                content=row["content"],
                score=0.0,
                method="lexical",
            )
            for row in rows
        ]

    def _build_index(self, kb_id: str) -> _KbIndex:
        chunks = self._fetch_chunks(kb_id)
        if not chunks:
            return _KbIndex(
                chunks=[],
                tokens=[],
                bm25=None,
                word_vectors=[],
                word_idf={},
                char_vectors=[],
                char_idf={},
            )

        tokens: list[list[str]] = []
        word_counters: list[Counter[str]] = []
        char_counters: list[Counter[str]] = []
        for chunk in chunks:
            searchable = f"{chunk.section_title} {chunk.policy_code or ''} {chunk.content}"
            chunk_tokens = tokenize(searchable)
            tokens.append(chunk_tokens)
            word_counters.append(Counter(chunk_tokens))
            char_counters.append(_char_ngrams(chunk_tokens))

        word_vectors, word_idf = _tfidf_vectors(word_counters)
        char_vectors, char_idf = _tfidf_vectors(char_counters)
        bm25 = BM25Okapi(tokens) if any(tokens) else None

        dense_vectors: list[list[float]] | None = None
        dense_norms: list[float] = []
        if self.enable_dense_embeddings:
            backend = self._resolve_dense_backend()
            if backend is not None:
                try:
                    raw_vectors = [
                        [float(value) for value in vector]
                        for vector in backend.embed_documents([chunk.content for chunk in chunks])
                    ]
                    if len(raw_vectors) != len(chunks):
                        raise ValueError("Quantidade de embeddings incompatível com os chunks.")
                    dense_vectors = raw_vectors
                    dense_norms = [
                        math.sqrt(sum(value * value for value in vector)) or 1.0
                        for vector in raw_vectors
                    ]
                except Exception as error:  # noqa: BLE001 - fallback silencioso
                    logger.info("Falha ao gerar embeddings densos; usando modo lexical: %s", error)
                    self._dense_failed = True
                    self.last_dense_fallback = True
                    dense_vectors = None
                    dense_norms = []

        return _KbIndex(
            chunks=chunks,
            tokens=tokens,
            bm25=bm25,
            word_vectors=word_vectors,
            word_idf=word_idf,
            char_vectors=char_vectors,
            char_idf=char_idf,
            dense_vectors=dense_vectors,
            dense_norms=dense_norms,
        )

    def _get_index(self, kb_id: str) -> _KbIndex:
        index = self._indexes.get(kb_id)
        if index is None:
            index = self._build_index(kb_id)
            self._indexes[kb_id] = index
        return index

    def reindex(self, kb_id: str | None = None) -> int:
        if kb_id is not None:
            self._indexes.pop(kb_id, None)
            index = self._build_index(kb_id)
            self._indexes[kb_id] = index
            return len(index.chunks)

        self._indexes.clear()
        with self.database.connect() as connection:
            rows = connection.execute(
                "SELECT DISTINCT kb_id FROM knowledge_chunks ORDER BY kb_id"
            ).fetchall()
        total = 0
        for row in rows:
            current_kb = str(row["kb_id"])
            index = self._build_index(current_kb)
            self._indexes[current_kb] = index
            total += len(index.chunks)
        return total

    def _score_dense(
        self, index: _KbIndex, query: str
    ) -> tuple[list[float] | None, bool]:
        """Retorna similaridades densas normalizadas ou (None, False) em fallback."""
        if index.dense_vectors is None or not self.enable_dense_embeddings:
            return None, False
        if self._dense_failed:
            return None, False
        backend = self._resolve_dense_backend()
        if backend is None:
            return None, False
        try:
            raw_query = backend.embed_query(query)
            query_vector = [float(value) for value in raw_query]
            if len(query_vector) != len(index.dense_vectors[0]):
                raise ValueError("Dimensão do embedding da consulta incompatível.")
            query_norm = math.sqrt(sum(value * value for value in query_vector)) or 1.0
            similarities: list[float] = []
            for vector, vector_norm in zip(index.dense_vectors, index.dense_norms, strict=False):
                cosine = (
                    sum(a * b for a, b in zip(query_vector, vector, strict=False))
                    / (query_norm * vector_norm)
                )
                similarities.append(min(1.0, max(0.0, cosine)))
            return similarities, True
        except Exception as error:  # noqa: BLE001 - fallback silencioso
            logger.info("Falha ao consultar embeddings densos; usando modo lexical: %s", error)
            self._dense_failed = True
            self.last_dense_fallback = True
            return None, False

    def search(self, kb_id: str, query: str, top_k: int = 4) -> list[RetrievedChunk]:
        if not query or not query.strip() or top_k <= 0:
            return []
        index = self._get_index(kb_id)
        if not index.chunks:
            return []

        query_tokens = tokenize(query)
        if not query_tokens:
            return []

        query_word_vector = _query_vector(Counter(query_tokens), index.word_idf)
        query_char_vector = _query_vector(_char_ngrams(query_tokens), index.char_idf)
        bm25_scores: list[float] = []
        if index.bm25 is not None:
            raw_scores = index.bm25.get_scores(query_tokens)
            bm25_scores = [max(0.0, float(score)) for score in raw_scores]
        if len(bm25_scores) != len(index.chunks):
            bm25_scores = [0.0] * len(index.chunks)

        dense_similarities, dense_used = self._score_dense(index, query)

        scored: list[RetrievedChunk] = []
        for position, chunk in enumerate(index.chunks):
            word_cosine = _dot(query_word_vector, index.word_vectors[position])
            char_cosine = _dot(query_char_vector, index.char_vectors[position])
            bm25 = bm25_scores[position]
            bm25_saturated = bm25 / (bm25 + _BM25_SATURATION_K) if bm25 > 0 else 0.0
            lexical = (
                _WORD_COSINE_WEIGHT * word_cosine
                + _CHAR_COSINE_WEIGHT * char_cosine
                + _BM25_WEIGHT * bm25_saturated
            )
            lexical = min(1.0, max(0.0, lexical))

            if dense_used and dense_similarities is not None:
                dense_score = dense_similarities[position]
                score = (1.0 - _DENSE_WEIGHT) * lexical + _DENSE_WEIGHT * dense_score
                method = "hybrid"
            else:
                score = lexical
                method = "lexical"
            score = min(1.0, max(0.0, score))
            if score < _MIN_SCORE:
                continue
            scored.append(
                chunk.model_copy(update={"score": round(score, 6), "method": method})
            )

        scored.sort(key=lambda item: (-item.score, item.chunk_id))
        return scored[:top_k]

    def search_diverse(
        self, kb_id: str, query: str, top_k: int = 4
    ) -> list[RetrievedChunk]:
        """Busca com garantia de diversidade de códigos de política.

        Quando a consulta abrange múltiplos assuntos (ex.: atraso + item
        faltando), assegura que pelo menos um trecho de cada código de política
        representado nos resultados apareça, evitando que o sintetizador cubra
        apenas uma política. Útil para mensagens de dupla intenção.
        """
        initial = self.search(kb_id, query, top_k=max(top_k * 2, 8))
        if not initial:
            return []

        diverse: list[RetrievedChunk] = []
        seen_codes: set[str] = set()
        remaining: list[RetrievedChunk] = []

        # Primeira passagem: um melhor chunk por código de política, por score.
        for chunk in initial:
            code = chunk.policy_code
            if code not in seen_codes:
                diverse.append(chunk)
                seen_codes.add(code)
            else:
                remaining.append(chunk)

        # Preenche o restante com os próximos melhores, independentemente do código.
        for chunk in remaining:
            if len(diverse) >= top_k:
                break
            diverse.append(chunk)

        return diverse[:top_k]
