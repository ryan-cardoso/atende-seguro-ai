"""Chunker estruturado: preserva seções Markdown, código de política e overlap."""

from __future__ import annotations

import re
from dataclasses import dataclass

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
POLICY_CODE_RE = re.compile(r"\[POL-[A-Z0-9]+-\d{2,}\]")

_HEADING_SEPARATOR = " › "


@dataclass(frozen=True, slots=True)
class Chunk:
    """Trecho pronto para indexação, com metadados de rastreabilidade."""

    section_title: str
    policy_code: str | None
    chunk_index: int
    content: str


@dataclass(slots=True)
class _Section:
    title: str
    content: str


def _clean_heading(raw: str) -> str:
    return raw.strip().rstrip("#").strip()


def _find_boundary(body: str, start: int, end: int) -> int:
    """Encontra o melhor ponto de corte natural dentro da janela [start, end]."""
    window_start = start + max(1, (end - start) // 2)
    segment = body[window_start:end]
    for separator, keep_separator in (("\n\n", False), ("\n", False), (". ", True), (" ", False)):
        index = segment.rfind(separator)
        if index != -1:
            boundary = window_start + index + (len(separator) if keep_separator else 0)
            if boundary > start:
                return boundary
    return end


def _split_body(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    """Divide um corpo longo com overlap de caracteres, preferindo fronteiras naturais."""
    if len(body) <= max_chars:
        stripped = body.strip()
        return [stripped] if stripped else []

    pieces: list[str] = []
    start = 0
    length = len(body)
    while start < length:
        end = min(length, start + max_chars)
        if end < length:
            end = _find_boundary(body, start, end)
        piece = body[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        next_start = end - overlap_chars
        if next_start <= start:
            next_start = start + 1
        start = next_start
    return pieces


def _split_section(section: _Section, max_chars: int, overlap_chars: int) -> list[str]:
    content = section.content.strip()
    if len(content) <= max_chars:
        return [content] if content else []

    lines = content.splitlines()
    first_line = lines[0].strip() if lines else ""
    if first_line.startswith("#"):
        heading = lines[0].rstrip()
        body = "\n".join(lines[1:]).strip()
        available = max_chars - len(heading) - 1
        if body and available >= 80:
            effective_overlap = min(overlap_chars, available // 3)
            pieces = _split_body(body, available, effective_overlap)
            return [f"{heading}\n{piece}" for piece in pieces]

    effective_overlap = min(overlap_chars, max(0, max_chars // 3))
    return _split_body(content, max_chars, effective_overlap)


def _collect_sections(text: str, doc_title: str | None) -> tuple[list[_Section], str]:
    """Quebra o documento em seções hierárquicas com base nos títulos Markdown."""
    sections: list[_Section] = []
    headings: dict[int, str] = {}
    current_title = doc_title or "Documento"
    current_lines: list[str] = []
    inferred_title = doc_title or ""
    seen_h1 = False

    def flush() -> None:
        nonlocal current_lines
        body = "\n".join(current_lines).strip()
        if body:
            sections.append(_Section(title=current_title, content=body))
        current_lines = []

    for raw_line in text.splitlines():
        line = raw_line.rstrip()
        match = HEADING_RE.match(line)
        if match:
            level = len(match.group(1))
            heading_title = _clean_heading(match.group(2))
            if level == 1:
                flush()
                headings = {1: heading_title}
                if not seen_h1:
                    seen_h1 = True
                    if not inferred_title:
                        inferred_title = heading_title
                current_title = inferred_title or heading_title
                current_lines = [line]
            else:
                flush()
                headings[level] = heading_title
                for deeper in [lvl for lvl in headings if lvl > level]:
                    headings.pop(deeper, None)
                path = [headings[lvl] for lvl in sorted(headings) if lvl >= 2]
                current_title = _HEADING_SEPARATOR.join(path) or heading_title
                current_lines = [line]
        else:
            current_lines.append(line)
    flush()

    if not sections and text.strip():
        sections.append(_Section(title=inferred_title or "Documento", content=text.strip()))
    return sections, inferred_title


def chunk_document(
    text: str,
    *,
    doc_title: str | None = None,
    max_chars: int = 900,
    overlap_chars: int = 150,
) -> list[Chunk]:
    """Divide um documento em chunks estruturados e rastreáveis."""
    if max_chars < 50:
        raise ValueError("max_chars deve ser no mínimo 50 caracteres.")
    if overlap_chars < 0 or overlap_chars >= max_chars:
        raise ValueError("overlap_chars deve ser maior ou igual a zero e menor que max_chars.")

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        raise ValueError("Não é possível dividir um documento vazio em chunks.")

    sections, _ = _collect_sections(cleaned, doc_title)
    if not sections:
        raise ValueError("Nenhum conteúdo utilizável encontrado para chunking.")

    document_code_match = POLICY_CODE_RE.search(cleaned)
    document_policy_code = document_code_match.group(0) if document_code_match else None

    chunks: list[Chunk] = []
    for section in sections:
        section_code_match = POLICY_CODE_RE.search(section.content)
        # O código declarado no documento prevalece: citações a outras políticas
        # dentro de uma seção (ex.: "[POL-SEG-01]") não renomeiam o chunk.
        policy_code = document_policy_code or (
            section_code_match.group(0) if section_code_match else None
        )
        for piece in _split_section(section, max_chars, overlap_chars):
            chunks.append(
                Chunk(
                    section_title=section.title,
                    policy_code=policy_code,
                    chunk_index=len(chunks),
                    content=piece,
                )
            )
    return chunks
