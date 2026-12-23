"""Offline tests for VeriDiff source ingestion (text, Markdown, JSON, PDF)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from veridiff import (
    SourceChunk,
    ingest_file,
    ingest_json,
    ingest_markdown,
    ingest_pdf,
    ingest_sources,
    ingest_text,
)


def _escape_pdf_text(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Build a valid multi-page text-based PDF in pure Python with exact xref offsets."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    catalog_num = add_obj(b"")  # placeholder
    pages_num = add_obj(b"")  # placeholder
    font_num = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_nums: list[int] = []
    for text in pages:
        if text:
            escaped = _escape_pdf_text(text).encode("latin-1")
            stream = b"BT /F1 12 Tf 72 720 Td (" + escaped + b") Tj ET"
        else:
            stream = b""
        content_num = add_obj(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )
        page_num = add_obj(
            (
                f"<< /Type /Page /Parent {pages_num} 0 R "
                f"/MediaBox [0 0 612 792] "
                f"/Resources << /Font << /F1 {font_num} 0 R >> >> "
                f"/Contents {content_num} 0 R >>"
            ).encode("ascii")
        )
        page_nums.append(page_num)

    kids = " ".join(f"{num} 0 R" for num in page_nums)
    objects[pages_num - 1] = f"<< /Type /Pages /Kids [{kids}] /Count {len(page_nums)} >>".encode(
        "ascii"
    )
    objects[catalog_num - 1] = f"<< /Type /Catalog /Pages {pages_num} 0 R >>".encode("ascii")

    buf = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: list[int] = [0]
    for obj_idx, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_idx} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_offset = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        buf.extend(f"{off:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_num} 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


def test_ingest_text_preserves_exact_offsets_and_chunk_ids() -> None:
    raw = (
        "  First paragraph discusses refund windows of 14 days.\r\n\r\n"
        "Second paragraph covers free domestic shipping for orders over 500 TL.  "
    )
    chunks = ingest_text(raw, source_id="policy.txt", chunk_size=70, chunk_overlap=15)
    assert len(chunks) == 2
    assert chunks[0].chunk_id == "policy.txt#c0"
    assert chunks[1].chunk_id == "policy.txt#c1"
    for chunk in chunks:
        assert raw[chunk.start_char : chunk.end_char] == chunk.text
        assert chunk.text == chunk.text.strip()


def test_ingest_text_splits_long_paragraph_with_overlap() -> None:
    sentences = " ".join(
        f"Sentence {idx} states that policy section {idx} applies accurately."
        for idx in range(1, 10)
    )
    chunks = ingest_text(sentences, source_id="long.txt", chunk_size=180, chunk_overlap=40)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert sentences[chunk.start_char : chunk.end_char] == chunk.text
        assert len(chunk.text) <= 180
    # Consecutive chunks should overlap in character ranges.
    assert chunks[1].start_char < chunks[0].end_char


def test_ingest_text_empty_and_invalid_params() -> None:
    assert ingest_text("   \n\t  ") == ()
    with pytest.raises(ValueError, match="chunk_size"):
        ingest_text("Hello world", chunk_size=20)
    with pytest.raises(ValueError, match="chunk_overlap"):
        ingest_text("Hello world", chunk_size=100, chunk_overlap=100)
    with pytest.raises(ValueError, match="source_id"):
        ingest_text("Hello world", source_id="   ")


def test_ingest_markdown_tracks_breadcrumbs_and_offsets() -> None:
    md = (
        "# Pricing\n\n"
        "Standard tier costs $20 per month.\n\n"
        "## Refunds\n\n"
        "Returns are accepted within 14 days.\n\n"
        "```bash\n"
        "# Not a heading inside fence\n"
        "echo hello\n"
        "```\n\n"
        "### International\n\n"
        "Customs fees are non-refundable.\n"
    )
    chunks = ingest_markdown(md, source_id="guide.md", chunk_size=400, chunk_overlap=40)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert md[chunk.start_char : chunk.end_char] == chunk.text

    sections = [chunk.section for chunk in chunks]
    assert "Pricing" in sections
    assert "Pricing > Refunds" in sections
    assert "Pricing > Refunds > International" in sections


def test_ingest_json_variants_and_errors(tmp_path: Path) -> None:
    # Mapping with "chunks" envelope and field aliases
    chunks_from_dict = ingest_json(
        {
            "chunks": [
                {
                    "content": "Warranty lasts 24 months.",
                    "source": "warranty",
                    "id": "w-1",
                    "page": 3,
                    "heading": "Coverage",
                },
                "Plain string chunk.",
            ]
        },
        default_source_id="default.json",
    )
    assert len(chunks_from_dict) == 2
    assert chunks_from_dict[0].source_id == "warranty"
    assert chunks_from_dict[0].chunk_id == "w-1"
    assert chunks_from_dict[0].page_num == 3
    assert chunks_from_dict[0].section == "Coverage"
    assert chunks_from_dict[1].chunk_id == "default.json#c1"

    # Mapping with "documents" envelope from JSON file
    json_file = tmp_path / "docs.json"
    json_file.write_text(
        json.dumps({"documents": [{"text": "Single document chunk.", "doc_id": "d1"}]}),
        encoding="utf-8",
    )
    file_chunks = ingest_json(json_file)
    assert len(file_chunks) == 1
    assert file_chunks[0].source_id == "d1"

    # Single object JSON string
    single = ingest_json('{"text": "Only one object."}')
    assert len(single) == 1
    assert single[0].text == "Only one object."

    with pytest.raises(ValueError, match="Malformed JSON"):
        ingest_json("{bad json")
    with pytest.raises(ValueError, match="missing a non-empty"):
        ingest_json([{"page": 1}])
    with pytest.raises(ValueError, match="must be an integer"):
        ingest_json([{"text": "Bad page", "page": True}])


def test_ingest_pdf_multipage_and_error_cases(tmp_path: Path) -> None:
    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(
        _build_minimal_pdf(
            [
                "Page one states returns are valid for 14 days.",
                "Page two states shipping costs 5 USD (standard).",
            ]
        )
    )
    chunks = ingest_pdf(pdf_path)
    assert len(chunks) == 2
    assert chunks[0].page_num == 1
    assert chunks[1].page_num == 2
    assert chunks[0].chunk_id == "sample.pdf#p1#c0"
    assert chunks[1].chunk_id == "sample.pdf#p2#c0"
    assert "14 days" in chunks[0].text
    assert "5 USD" in chunks[1].text

    blank_pdf = tmp_path / "blank.pdf"
    blank_pdf.write_bytes(_build_minimal_pdf(["", ""]))
    with pytest.raises(ValueError, match="OCR"):
        ingest_pdf(blank_pdf)

    corrupt_pdf = tmp_path / "corrupt.pdf"
    corrupt_pdf.write_bytes(b"not a valid pdf file at all")
    with pytest.raises(ValueError, match="Failed to read PDF"):
        ingest_pdf(corrupt_pdf)

    with pytest.raises(FileNotFoundError):
        ingest_pdf(tmp_path / "missing.pdf")


def test_ingest_file_and_ingest_sources_routing(tmp_path: Path) -> None:
    md_path = tmp_path / "notes.md"
    md_path.write_text("# Overview\n\nVeriDiff runs locally.", encoding="utf-8")

    txt_path = tmp_path / "extra.txt"
    txt_path.write_text("Extra plain text line.", encoding="utf-8")

    existing = SourceChunk(
        source_id="manual",
        chunk_id="manual#c0",
        text="Manual chunk.",
        start_char=0,
        end_char=13,
    )

    assert ingest_file(md_path)[0].section == "Overview"
    assert ingest_file(txt_path)[0].source_id == "extra.txt"

    # A raw string matching a real path must still be treated as raw text, never read as a file.
    raw_as_str = ingest_sources(str(txt_path))
    assert raw_as_str[0].text == str(txt_path)

    mixed = ingest_sources(
        [
            "First inline source.",
            md_path,
            existing,
            {"text": "Inline JSON object."},
        ]
    )
    assert len(mixed) == 4
    assert mixed[0].source_id == "source-1"
    assert mixed[1].source_id == "notes.md"
    assert mixed[2] == existing
    assert mixed[3].source_id == "source-2"


def test_ingest_hardening_guards_and_nested_fence(tmp_path: Path) -> None:
    # Directory path rejected cleanly.
    with pytest.raises(ValueError, match="regular file"):
        ingest_file(tmp_path)

    # Oversized file rejected cleanly.
    big_txt = tmp_path / "big.txt"
    big_txt.write_text("x" * 200, encoding="utf-8")
    with pytest.raises(ValueError, match="max_file_bytes"):
        ingest_file(big_txt, max_file_bytes=50)

    # Non-UTF-8 file raises clear ValueError.
    latin1_txt = tmp_path / "cp1254.txt"
    latin1_txt.write_bytes("İstanbul".encode("cp1254"))
    with pytest.raises(ValueError, match="UTF-8"):
        ingest_file(latin1_txt)

    # Nested fence with info string must NOT close an outer 4-backtick block.
    nested_md = (
        "# Outer\n\n"
        "````markdown\n"
        "```python\n"
        "# Not a heading comment\n"
        "print(1)\n"
        "```\n"
        "````\n\n"
        "## After\n\n"
        "Real section body.\n"
    )
    chunks = ingest_markdown(nested_md, source_id="nested.md")
    sections = [c.section for c in chunks]
    assert "Not a heading comment" not in " ".join(s or "" for s in sections)
    assert "Outer > After" in sections


def test_ingest_markdown_skips_heading_only_wrapper_stubs() -> None:
    md = "# Doc\n\n## Child\nBody text describing returns within 14 days.\n"
    chunks = ingest_markdown(md, source_id="doc.md")
    assert len(chunks) == 1
    assert chunks[0].section == "Doc > Child"
    assert "Body text" in chunks[0].text

    # Indented preamble line starting with '#' must NOT be dropped as a heading wrapper.
    preamble_md = "    # indented comment\n\n## Next\nReal section body.\n"
    preamble_chunks = ingest_markdown(preamble_md, source_id="pre.md")
    assert len(preamble_chunks) == 2
    assert "# indented comment" in preamble_chunks[0].text

    # Sibling empty heading (## A followed by ## B, not deeper) is kept rather than skipped.
    sibling_md = "## A\n\n## B\nBody B.\n"
    sibling_chunks = ingest_markdown(sibling_md, source_id="sib.md")
    assert len(sibling_chunks) == 2
