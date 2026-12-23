"""Offline source ingestion for text, Markdown, JSON chunk lists, and text PDFs."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PdfReadError

from veridiff.schemas import SourceChunk

SourceItem = Path | str | SourceChunk | Mapping[str, object]
SourceInput = SourceItem | Sequence[SourceItem]

_PARAGRAPH_BREAK_RE = re.compile(r"\n[ \t]*\n+")
_SENTENCE_BOUNDARY_RE = re.compile(r"[.!?]+(?=[ \t\n]+)")
_ATX_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
_FENCE_RE = re.compile(r"^[ \t]*(`{3,}|~{3,})(.*)$")

DEFAULT_MAX_FILE_BYTES = 25 * 1024 * 1024


def _validate_readable_file(path: Path, max_file_bytes: int) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Source file not found: '{path}'.")
    if not path.is_file():
        raise ValueError(f"Expected a regular file path, got '{path}'.")
    size = path.stat().st_size
    if size > max_file_bytes:
        raise ValueError(
            f"File '{path}' ({size} bytes) exceeds max_file_bytes limit ({max_file_bytes} bytes)."
        )


def _read_utf8_text(path: Path, max_file_bytes: int) -> str:
    _validate_readable_file(path, max_file_bytes)
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"File '{path}' is not valid UTF-8 text. Convert it to UTF-8 before ingestion."
        ) from exc


def _validate_chunk_params(source_id: str, chunk_size: int, chunk_overlap: int) -> None:
    if not source_id or not source_id.strip():
        raise ValueError("source_id must be a non-empty string.")
    if chunk_size < 50:
        raise ValueError(f"chunk_size must be at least 50, got {chunk_size}.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            f"chunk_overlap ({chunk_overlap}) must be >= 0 and strictly less than "
            f"chunk_size ({chunk_size})."
        )


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _split_long_span(
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = start

    while cursor < end:
        while cursor < end and text[cursor].isspace():
            cursor += 1
        if cursor >= end:
            break

        if end - cursor <= chunk_size:
            trimmed = _trim_span(text, cursor, end)
            if trimmed is not None:
                spans.append(trimmed)
            break

        target = cursor + chunk_size
        min_split = cursor + max(1, chunk_size // 2)

        split_end: int | None = None
        for match in _SENTENCE_BOUNDARY_RE.finditer(text, min_split, target):
            split_end = match.end()

        if split_end is None:
            for idx in range(target, min_split - 1, -1):
                if text[idx - 1].isspace():
                    split_end = idx
                    break

        if split_end is None:
            for idx in range(min_split, cursor, -1):
                if text[idx - 1].isspace():
                    split_end = idx
                    break

        if split_end is None or split_end <= cursor:
            split_end = target

        trimmed = _trim_span(text, cursor, split_end)
        if trimmed is not None:
            spans.append(trimmed)

        if chunk_overlap == 0:
            next_cursor = split_end
        else:
            overlap_start = max(cursor + 1, split_end - chunk_overlap)
            # Snap forward to a word boundary so chunks do not start mid-word.
            if overlap_start < split_end and not text[overlap_start - 1].isspace():
                pos = overlap_start
                while pos < split_end and not text[pos].isspace():
                    pos += 1
                while pos < split_end and text[pos].isspace():
                    pos += 1
                next_cursor = pos if pos < split_end else split_end
            else:
                next_cursor = overlap_start

        if next_cursor <= cursor:
            next_cursor = split_end
        cursor = next_cursor

    return spans


def _paragraph_spans(text: str, region_start: int, region_end: int) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    cursor = region_start
    for match in _PARAGRAPH_BREAK_RE.finditer(text, region_start, region_end):
        trimmed = _trim_span(text, cursor, match.start())
        if trimmed is not None:
            spans.append(trimmed)
        cursor = match.end()
    trimmed = _trim_span(text, cursor, region_end)
    if trimmed is not None:
        spans.append(trimmed)
    return spans


def _chunk_region(
    text: str,
    region_start: int,
    region_end: int,
    *,
    source_id: str,
    chunk_size: int,
    chunk_overlap: int,
    page_num: int | None,
    section: str | None,
    id_prefix: str,
    start_index: int,
) -> tuple[list[SourceChunk], int]:
    paragraphs = _paragraph_spans(text, region_start, region_end)
    if not paragraphs:
        return [], start_index

    raw_spans: list[tuple[int, int]] = []
    window_start: int | None = None
    window_end: int | None = None

    for p_start, p_end in paragraphs:
        if window_start is None or window_end is None:
            if p_end - p_start > chunk_size:
                raw_spans.extend(_split_long_span(text, p_start, p_end, chunk_size, chunk_overlap))
            else:
                window_start, window_end = p_start, p_end
            continue

        if p_end - window_start <= chunk_size:
            window_end = p_end
            continue

        trimmed = _trim_span(text, window_start, window_end)
        if trimmed is not None:
            raw_spans.append(trimmed)

        if p_end - p_start > chunk_size:
            raw_spans.extend(_split_long_span(text, p_start, p_end, chunk_size, chunk_overlap))
            window_start, window_end = None, None
        else:
            window_start, window_end = p_start, p_end

    if window_start is not None and window_end is not None:
        trimmed = _trim_span(text, window_start, window_end)
        if trimmed is not None:
            raw_spans.append(trimmed)

    chunks: list[SourceChunk] = []
    next_idx = start_index
    for span_start, span_end in raw_spans:
        chunks.append(
            SourceChunk(
                source_id=source_id,
                chunk_id=f"{id_prefix}#c{next_idx}",
                text=text[span_start:span_end],
                start_char=span_start,
                end_char=span_end,
                page_num=page_num,
                section=section,
            )
        )
        next_idx += 1

    return chunks, next_idx


def ingest_text(
    text: str,
    *,
    source_id: str = "source",
    chunk_size: int = 600,
    chunk_overlap: int = 80,
    page_num: int | None = None,
    section: str | None = None,
    chunk_id_prefix: str | None = None,
) -> tuple[SourceChunk, ...]:
    """Chunk plain text while preserving exact character offsets into ``text``."""
    _validate_chunk_params(source_id, chunk_size, chunk_overlap)
    if not text.strip():
        return ()

    prefix = chunk_id_prefix if chunk_id_prefix is not None else source_id
    chunks, _ = _chunk_region(
        text,
        0,
        len(text),
        source_id=source_id,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        page_num=page_num,
        section=section,
        id_prefix=prefix,
        start_index=0,
    )
    return tuple(chunks)


def ingest_markdown(
    text: str,
    *,
    source_id: str = "document.md",
    chunk_size: int = 600,
    chunk_overlap: int = 80,
) -> tuple[SourceChunk, ...]:
    """Chunk Markdown by ATX heading sections with breadcrumb section labels and exact offsets."""
    _validate_chunk_params(source_id, chunk_size, chunk_overlap)
    if not text.strip():
        return ()

    heading_stack: list[tuple[int, str]] = []
    sections: list[tuple[int, int, str | None, int | None]] = []

    section_start = 0
    current_level: int | None = None
    pos = 0
    in_fence = False
    fence_char = ""
    fence_len = 0

    for line in text.splitlines(keepends=True):
        stripped_line = line.rstrip("\r\n")
        fence_match = _FENCE_RE.match(stripped_line)
        if fence_match is not None:
            marker = fence_match.group(1)
            trailing = fence_match.group(2)
            if not in_fence:
                in_fence = True
                fence_char = marker[0]
                fence_len = len(marker)
            elif marker[0] == fence_char and len(marker) >= fence_len and not trailing.strip():
                in_fence = False
                fence_char = ""
                fence_len = 0
            pos += len(line)
            continue

        if not in_fence:
            heading_match = _ATX_HEADING_RE.match(stripped_line)
            if heading_match is not None:
                if pos > section_start:
                    current_section = " > ".join(title for _, title in heading_stack) or None
                    sections.append((section_start, pos, current_section, current_level))

                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                section_start = pos
                current_level = level

        pos += len(line)

    if len(text) > section_start:
        current_section = " > ".join(title for _, title in heading_stack) or None
        sections.append((section_start, len(text), current_section, current_level))

    chunks: list[SourceChunk] = []
    next_idx = 0
    for idx, (sec_start, sec_end, sec_label, sec_level) in enumerate(sections):
        if sec_level is not None and idx < len(sections) - 1:
            next_level = sections[idx + 1][3]
            if next_level is not None and next_level > sec_level:
                non_empty_lines = [
                    raw.rstrip("\r\n")
                    for raw in text[sec_start:sec_end].splitlines()
                    if raw.strip()
                ]
                if (
                    len(non_empty_lines) == 1
                    and _ATX_HEADING_RE.match(non_empty_lines[0]) is not None
                ):
                    # Skip parent heading-only wrappers when deeper child sections follow.
                    continue

        sec_chunks, next_idx = _chunk_region(
            text,
            sec_start,
            sec_end,
            source_id=source_id,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_num=None,
            section=sec_label,
            id_prefix=source_id,
            start_index=next_idx,
        )
        chunks.extend(sec_chunks)

    return tuple(chunks)


def ingest_pdf(
    path: str | Path,
    *,
    source_id: str | None = None,
    chunk_size: int = 600,
    chunk_overlap: int = 80,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> tuple[SourceChunk, ...]:
    """Extract and chunk text from a text-based PDF using ``pypdf``.

    Note: ``start_char`` and ``end_char`` on returned PDF chunks are page-local offsets
    paired with 1-indexed ``page_num``.
    """
    pdf_path = Path(path)
    sid = source_id if source_id is not None else pdf_path.name
    _validate_chunk_params(sid, chunk_size, chunk_overlap)
    _validate_readable_file(pdf_path, max_file_bytes)

    try:
        reader = PdfReader(str(pdf_path))
    except PdfReadError as exc:
        raise ValueError(f"Failed to read PDF '{pdf_path}': {exc}") from exc

    chunks: list[SourceChunk] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
        except PdfReadError as exc:
            raise ValueError(
                f"Failed to extract text from page {page_idx} of '{pdf_path}': {exc}"
            ) from exc

        if not page_text.strip():
            continue

        page_chunks = ingest_text(
            page_text,
            source_id=sid,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            page_num=page_idx,
            chunk_id_prefix=f"{sid}#p{page_idx}",
        )
        chunks.extend(page_chunks)

    if not chunks:
        raise ValueError(
            f"No extractable text found in PDF '{pdf_path}'. "
            "OCR for scanned image-only PDFs is not supported in v1."
        )

    return tuple(chunks)


def _first_str(mapping: Mapping[str, object], keys: tuple[str, ...]) -> str | None:
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if isinstance(value, str) and value.strip():
                return value
    return None


def _first_int(mapping: Mapping[str, object], keys: tuple[str, ...]) -> int | None:
    for key in keys:
        if key in mapping:
            value = mapping[key]
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"Field '{key}' must be an integer, got {type(value).__name__}.")
            return value
    return None


def _parse_json_item(
    item: object,
    *,
    index: int,
    default_source_id: str,
) -> SourceChunk:
    if isinstance(item, str):
        if not item.strip():
            raise ValueError(f"JSON chunk at index {index} must contain non-empty text.")
        return SourceChunk(
            source_id=default_source_id,
            chunk_id=f"{default_source_id}#c{index}",
            text=item,
            start_char=0,
            end_char=len(item),
        )

    if not isinstance(item, Mapping):
        raise ValueError(
            f"JSON chunk at index {index} must be a string or object, got {type(item).__name__}."
        )

    text_val = _first_str(item, ("text", "content"))
    if text_val is None:
        raise ValueError(
            f"JSON chunk at index {index} is missing a non-empty 'text' or 'content' field."
        )

    src_id = _first_str(item, ("source_id", "source", "doc_id")) or default_source_id
    chunk_id = _first_str(item, ("chunk_id", "id")) or f"{src_id}#c{index}"
    start_char = _first_int(item, ("start_char",))
    if start_char is None:
        start_char = 0
    end_char = _first_int(item, ("end_char",))
    if end_char is None:
        end_char = start_char + len(text_val)
    page_num = _first_int(item, ("page_num", "page"))
    section = _first_str(item, ("section", "heading"))

    return SourceChunk(
        source_id=src_id,
        chunk_id=chunk_id,
        text=text_val,
        start_char=start_char,
        end_char=end_char,
        page_num=page_num,
        section=section,
    )


def ingest_json(
    data: str | Path | Mapping[str, object] | Sequence[object],
    *,
    default_source_id: str = "chunks.json",
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> tuple[SourceChunk, ...]:
    """Ingest chunks from a JSON file path, JSON string, mapping, or sequence."""
    payload: object
    source_id = default_source_id

    if isinstance(data, Path):
        source_id = data.name
        try:
            payload = json.loads(_read_utf8_text(data, max_file_bytes))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in '{data}': {exc}") from exc
    elif isinstance(data, str):
        try:
            payload = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON string: {exc}") from exc
    else:
        payload = data

    items: Sequence[object]
    if isinstance(payload, Mapping):
        if "chunks" in payload:
            raw_chunks = payload["chunks"]
            if not isinstance(raw_chunks, Sequence) or isinstance(raw_chunks, (str, bytes)):
                raise ValueError("JSON field 'chunks' must be a list.")
            items = raw_chunks
        elif "documents" in payload:
            raw_docs = payload["documents"]
            if not isinstance(raw_docs, Sequence) or isinstance(raw_docs, (str, bytes)):
                raise ValueError("JSON field 'documents' must be a list.")
            items = raw_docs
        else:
            items = [payload]
    elif isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        items = payload
    else:
        raise ValueError(
            f"JSON payload must be an object or list of chunks, got {type(payload).__name__}."
        )

    chunks = [
        _parse_json_item(item, index=idx, default_source_id=source_id)
        for idx, item in enumerate(items)
    ]
    return tuple(chunks)


def ingest_file(
    path: str | Path,
    *,
    chunk_size: int = 600,
    chunk_overlap: int = 80,
    max_file_bytes: int = DEFAULT_MAX_FILE_BYTES,
) -> tuple[SourceChunk, ...]:
    """Ingest a file by dispatching on its lowercase extension."""
    file_path = Path(path)
    _validate_readable_file(file_path, max_file_bytes)

    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return ingest_pdf(
            file_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            max_file_bytes=max_file_bytes,
        )
    if suffix in {".md", ".markdown"}:
        return ingest_markdown(
            _read_utf8_text(file_path, max_file_bytes),
            source_id=file_path.name,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if suffix == ".json":
        return ingest_json(
            file_path,
            default_source_id=file_path.name,
            max_file_bytes=max_file_bytes,
        )

    return ingest_text(
        _read_utf8_text(file_path, max_file_bytes),
        source_id=file_path.name,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )


def ingest_sources(
    sources: SourceInput,
    *,
    chunk_size: int = 600,
    chunk_overlap: int = 80,
) -> tuple[SourceChunk, ...]:
    """Unified entrypoint accepting paths, raw strings, chunks, JSON mappings, or sequences."""
    if isinstance(sources, Path):
        return ingest_file(sources, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if isinstance(sources, str):
        return ingest_text(
            sources,
            source_id="source-1",
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if isinstance(sources, SourceChunk):
        return (sources,)
    if isinstance(sources, Mapping):
        return ingest_json(sources)
    if isinstance(sources, Sequence) and not isinstance(sources, bytes):
        collected: list[SourceChunk] = []
        raw_text_idx = 0
        for item in sources:
            if isinstance(item, Path):
                collected.extend(
                    ingest_file(item, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
                )
            elif isinstance(item, str):
                raw_text_idx += 1
                collected.extend(
                    ingest_text(
                        item,
                        source_id=f"source-{raw_text_idx}",
                        chunk_size=chunk_size,
                        chunk_overlap=chunk_overlap,
                    )
                )
            elif isinstance(item, SourceChunk):
                collected.append(item)
            elif isinstance(item, Mapping):
                raw_text_idx += 1
                collected.extend(ingest_json(item, default_source_id=f"source-{raw_text_idx}"))
            else:
                raise TypeError(f"Unsupported source item type: {type(item).__name__}.")
        return tuple(collected)

    raise TypeError(f"Unsupported sources type: {type(sources).__name__}.")
