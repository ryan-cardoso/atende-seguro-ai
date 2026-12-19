"""Configuração central da aplicação, carregada de variáveis de ambiente.

Nenhum segredo é persistido: chaves BYOK são recebidas apenas em memória por
requisição. Este módulo expõe somente parâmetros operacionais não sensíveis.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Configuração da aplicação com valores padrão seguros para modo offline."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "AtendeSeguro AI"
    app_version: str = "0.1.0"

    database_path: Path = Path("data/atendeseguro.db")
    knowledge_bases_dir: Path = Path("data/knowledge_bases")
    evals_dataset_path: Path = Path("data/evals/customer_messages_ptbr.json")
    frontend_dir: Path = Path("frontend")

    default_kb_id: str = "delivery_alimenticio"
    default_synthesizer_mode: str = "deterministic"

    min_retrieval_score: float = Field(default=0.18, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=20)
    chunk_max_chars: int = Field(default=900, ge=200)
    chunk_overlap_chars: int = Field(default=150, ge=0)
    enable_dense_embeddings: bool = False
    dense_embedding_model: str = "BAAI/bge-small-en-v1.5"

    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3.1"
    ollama_timeout_seconds: float = Field(default=20.0, gt=0.0)

    byok_base_url: str | None = None
    byok_model: str | None = None
    byok_api_key: str | None = None
    byok_timeout_seconds: float = Field(default=15.0, gt=0.0)

    cors_origins: str = "*"

    # Proteção da base oficial (seed) para deploy público. Quando true, a
    # exclusão de documentos originais do seed (IDs doc_seed_*) é bloqueada,
    # permitindo apenas upload/remoção de documentos novos.
    protect_seed_docs: bool = False

    @property
    def cors_origins_list(self) -> list[str]:
        """Converte a lista de origens separada por vírgulas em uma lista limpa."""
        origins = [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]
        return origins or ["*"]

    def resolve_path(self, path: Path) -> Path:
        """Resolve caminhos relativos a partir da raiz do projeto."""
        return path if path.is_absolute() else PROJECT_ROOT / path


@lru_cache
def get_settings() -> Settings:
    """Retorna uma instância cacheada da configuração."""
    return Settings()
