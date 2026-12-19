"""Leitura de documentos (.md, .txt e .pdf) com normalização e erros claros."""

from __future__ import annotations

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".pdf"})

_H1_RE = re.compile(r"^#\s+(.+?)\s*#*\s*$")


class DocumentParseError(ValueError):
    """Erro amigável de leitura/extração de documento enviado pelo usuário."""


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Documento textual normalizado e pronto para chunking."""

    filename: str
    title: str
    text: str
    extension: str


def normalize_newlines(text: str) -> str:
    """Normaliza quebras de linha (CRLF/CR), espaços finais e linhas em branco."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    collapsed: list[str] = []
    blank_run = 0
    for line in lines:
        if line == "":
            blank_run += 1
            if blank_run <= 1:
                collapsed.append("")
        else:
            blank_run = 0
            collapsed.append(line)
    return "\n".join(collapsed).strip()


def derive_title(text: str, filename: str) -> str:
    """Extrai o primeiro título H1 do texto ou deriva um título legível do nome."""
    for line in text.splitlines():
        match = _H1_RE.match(line.strip())
        if match:
            title = match.group(1).strip()
            if title:
                return title
    fallback = Path(filename).stem.replace("_", " ").replace("-", " ").strip()
    return fallback.title() if fallback else "Documento sem título"


def _decode_text(content: bytes | str, filename: str) -> str:
    if isinstance(content, str):
        return content
    for encoding in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise DocumentParseError(
        f"Não foi possível decodificar o texto de '{filename}'. "
        "Salve o arquivo em UTF-8 e envie novamente."
    )


def _extract_pdf_text(content: bytes | str, filename: str) -> str:
    if not isinstance(content, bytes):
        raise DocumentParseError("O conteúdo de um PDF deve ser enviado em formato binário.")
    if not content:
        raise DocumentParseError(f"O arquivo PDF '{filename}' está vazio.")
    try:
        reader = PdfReader(BytesIO(content))
        if getattr(reader, "is_encrypted", False):
            try:
                reader.decrypt("")
            except Exception as error:  # noqa: BLE001 - biblioteca externa
                raise DocumentParseError(
                    f"O PDF '{filename}' está protegido por senha e não pode ser lido."
                ) from error
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
    except DocumentParseError:
        raise
    except Exception as error:  # noqa: BLE001 - qualquer falha do pypdf vira erro amigável
        raise DocumentParseError(
            f"Não foi possível ler o PDF '{filename}'. Verifique se o arquivo está "
            "corrompido ou tente enviá-lo novamente."
        ) from error

    text = "\n\n".join(page for page in pages if page)
    if not text.strip():
        raise DocumentParseError(
            f"O PDF '{filename}' não possui texto extraível (pode ser um documento "
            "digitalizado como imagem). Envie um PDF com texto ou um arquivo .md/.txt."
        )
    return text


def parse_document(filename: str, content: bytes | str) -> ParsedDocument:
    """Lê e normaliza um documento suportado, levantando erro claro em falhas."""
    if not filename or not filename.strip():
        raise DocumentParseError("O nome do arquivo é obrigatório.")
    extension = Path(filename).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentParseError(
            f"Formato '{extension or 'sem extensão'}' não suportado em '{filename}'. "
            f"Formatos aceitos: {supported}."
        )

    if extension == ".pdf":
        raw_text = _extract_pdf_text(content, filename)
    else:
        raw_text = _decode_text(content, filename)

    text = normalize_newlines(raw_text)
    if not text.strip():
        raise DocumentParseError(
            f"O arquivo '{filename}' está vazio ou não contém texto utilizável."
        )
    return ParsedDocument(
        filename=Path(filename).name,
        title=derive_title(text, filename),
        text=text,
        extension=extension,
    )
