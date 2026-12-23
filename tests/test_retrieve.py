"""Offline tests for BM25 evidence retrieval with numeric and entity boosts."""

from __future__ import annotations

import pytest

from veridiff import (
    BM25Retriever,
    SourceChunk,
    decompose_claims,
    ingest_text,
    retrieve_evidence,
)


def _chunk(
    chunk_id: str, text: str, *, source_id: str = "doc", page_num: int | None = None
) -> SourceChunk:
    return SourceChunk(
        source_id=source_id,
        chunk_id=chunk_id,
        text=text,
        start_char=0,
        end_char=len(text),
        page_num=page_num,
    )


def test_bm25_single_chunk_corpus_scores_positively() -> None:
    chunks = (_chunk("c0", "Returns are accepted within 14 days of purchase."),)
    retriever = BM25Retriever(chunks)
    spans = retriever.retrieve("returns accepted 14 days", top_k=3)
    assert len(spans) == 1
    assert spans[0].retrieval_score > 0.0
    assert spans[0].text == chunks[0].text


def test_bm25_turkish_dotted_i_normalization() -> None:
    chunks = (
        _chunk("c0", "İstanbul şubesi hafta içi 09:00 ile 18:00 arasında açıktır."),
        _chunk("c1", "Ankara deposu yalnızca toptan sevkiyat yapar."),
    )
    retriever = BM25Retriever(chunks)
    spans = retriever.retrieve("istanbul şubesi çalışma saatleri", top_k=1)
    assert len(spans) == 1
    assert "İstanbul" in spans[0].text


def test_numeric_boost_and_competing_number_contradiction_retrieval() -> None:
    chunks = (
        _chunk("c0", "Customer refunds are valid within 14 days of delivery."),
        _chunk("c1", "Standard warranty applies to all electronics sold."),
        _chunk("c2", "Holiday shipping takes up to 7 business days."),
    )
    retriever = BM25Retriever(chunks)

    # Exact numeric match ranks c0 first.
    exact = retriever.retrieve("refunds valid within 14 days", top_k=2)
    assert exact[0].text == chunks[0].text

    # Contradicted claim asserting 30 days still retrieves the 14-day refund source first.
    contradicted = retriever.retrieve("refunds valid within 30 days", top_k=2)
    assert contradicted[0].text == chunks[0].text
    assert contradicted[0].retrieval_score > contradicted[1].retrieval_score


def test_entity_boost_prefers_matching_proper_noun() -> None:
    chunks = (
        _chunk("c0", "The enterprise plan includes priority support and SLA."),
        _chunk("c1", "The enterprise plan for VeridiffPro includes priority support and SLA."),
    )
    retriever = BM25Retriever(chunks)
    spans = retriever.retrieve("VeridiffPro enterprise plan", top_k=2)
    assert spans[0].text == chunks[1].text
    assert spans[0].retrieval_score > spans[1].retrieval_score


def test_context_prefix_enables_pronoun_retrieval() -> None:
    chunks = (
        _chunk("c0", "AlphaWidget offers a 5-year battery warranty for industrial users."),
        _chunk("c1", "BetaSensor offers standard 1-year support for home setups."),
    )
    retriever = BM25Retriever(chunks)
    spans = retriever.retrieve(
        "It offers a warranty for users.",
        context_prefix="AlphaWidget is designed for factories.",
        top_k=1,
    )
    assert len(spans) == 1
    assert spans[0].text == chunks[0].text


def test_empty_corpus_zero_overlap_and_validation() -> None:
    assert BM25Retriever([]).retrieve("any query") == ()

    chunks = (_chunk("c0", "Completely unrelated botanical taxonomy notes."),)
    retriever = BM25Retriever(chunks)
    assert retriever.retrieve("quantum computing revenue") == ()
    assert retriever.retrieve("   ") == ()

    with pytest.raises(ValueError, match="top_k"):
        retriever.retrieve("taxonomy", top_k=0)
    with pytest.raises(ValueError, match="k1"):
        BM25Retriever(chunks, k1=-1.0)
    with pytest.raises(ValueError, match="b must be"):
        BM25Retriever(chunks, b=1.5)


def test_end_to_end_phase_1_pipeline() -> None:
    source_doc = (
        "Pfandora return policy allows refunds within 14 days for unopened items.\n\n"
        "Express shipping costs 99 TL nationwide. Free shipping applies above 1.500 TL."
    )
    ai_output = (
        "Pfandora allows refunds within 30 days. "
        "It also provides free shipping on orders above 1.500 TL."
    )
    chunks = ingest_text(source_doc, source_id="pfandora.txt", chunk_size=120, chunk_overlap=20)
    claims = decompose_claims(ai_output)
    evidence_map = retrieve_evidence(claims, chunks, top_k=2)

    assert set(evidence_map.keys()) == {"c1", "c2"}
    assert "14 days" in evidence_map["c1"][0].text
    assert "1.500 TL" in evidence_map["c2"][0].text
    assert evidence_map["c1"][0].chunk_id == chunks[0].chunk_id


def test_retrieve_nfd_camelcase_magnitudes_and_provenance() -> None:
    chunks = (
        SourceChunk(
            source_id="guide.md",
            chunk_id="guide.md#c0",
            text="I\u0307stanbul s\u0327ubesi OpenAI ve VeridiffPro ile 1,500,000 işlem yapar.",
            start_char=0,
            end_char=68,
            section="Regional > Turkey",
        ),
        SourceChunk(
            source_id="guide.md",
            chunk_id="guide.md#c1",
            text="Ankara ofisi standart aylık raporlama sunar.",
            start_char=69,
            end_char=113,
            section="Regional > Ankara",
        ),
    )
    retriever = BM25Retriever(chunks)
    spans = retriever.retrieve("İstanbul şubesi VeridiffPro 1.5M işlem", top_k=2)
    assert len(spans) == 1
    assert spans[0].chunk_id == "guide.md#c0"
    assert spans[0].section == "Regional > Turkey"
    # Verify CamelCase entity boost specifically adds score above plain lexical overlap.
    no_entity_boost = BM25Retriever(chunks, entity_boost=0.0).retrieve(
        "İstanbul şubesi VeridiffPro 1.5M işlem", top_k=1
    )
    assert spans[0].retrieval_score > no_entity_boost[0].retrieval_score
