"""Offline tests for deterministic claim decomposition and context windows."""

from __future__ import annotations

import pytest

from veridiff import decompose_claims


def test_decompose_en_multi_sentence_offsets_and_context() -> None:
    text = (
        "Acme Corp launched Product X in 2025. "
        "It reduces latency by 40%. "
        "Enterprise support runs 24/7."
    )
    claims = decompose_claims(text)
    assert len(claims) == 3
    assert [c.claim_id for c in claims] == ["c1", "c2", "c3"]
    assert [c.sentence_index for c in claims] == [0, 1, 2]
    assert claims[0].context_prefix is None
    assert claims[1].context_prefix == claims[0].text
    assert claims[2].context_prefix == claims[1].text
    for claim in claims:
        assert text[claim.start_char : claim.end_char] == claim.text


def test_decompose_turkish_sentences_and_abbreviations() -> None:
    text = (
        "Doç. Dr. Kaya 14.03.2026 tarihinde İstanbul ofisini açtı. "
        "Şirket 1.250.000 TL yatırım aldı vb. süreçler tamamlandı. "
        "Bu yatırım 3. çeyrekte büyüme sağladı. Çıktı oranı 1.5 kat arttı."
    )
    claims = decompose_claims(text)
    assert len(claims) == 4
    assert claims[0].text.startswith("Doç. Dr. Kaya 14.03.2026")
    assert "1.250.000 TL" in claims[1].text
    assert "vb. süreçler" in claims[1].text
    assert "3. çeyrekte" in claims[2].text
    assert "1.5 kat" in claims[3].text
    for claim in claims:
        assert text[claim.start_char : claim.end_char] == claim.text


def test_decompose_protects_en_abbreviations_urls_and_emails() -> None:
    text = (
        "Dr. Smith works at Acme Inc. and reads e.g. Nature reports. "
        "Docs are at https://example.com/v1.2.0 or via info@acme.com. "
        "Version 2.0 ships next quarter."
    )
    claims = decompose_claims(text)
    assert len(claims) == 3
    assert "Dr. Smith" in claims[0].text
    assert "e.g. Nature reports." in claims[0].text
    assert "https://example.com/v1.2.0" in claims[1].text
    assert "info@acme.com." in claims[1].text
    assert claims[2].text == "Version 2.0 ships next quarter."
    for claim in claims:
        assert text[claim.start_char : claim.end_char] == claim.text


def test_decompose_bullets_and_numbered_lists() -> None:
    text = (
        "Key highlights:\n"
        "- Returns are valid for 14 days.\n"
        "* Shipping is free above 500 TL.\n"
        "1. Warranty covers hardware defects.\n"
        "2) Support responds within 24 hours."
    )
    claims = decompose_claims(text)
    assert len(claims) == 5
    assert claims[0].text == "Key highlights:"
    assert claims[1].text == "Returns are valid for 14 days."
    assert claims[2].text == "Shipping is free above 500 TL."
    assert claims[3].text == "Warranty covers hardware defects."
    assert claims[4].text == "Support responds within 24 hours."
    for claim in claims:
        assert text[claim.start_char : claim.end_char] == claim.text


def test_decompose_conservative_clause_splitting() -> None:
    text = (
        "Revenue grew by 20% last year, whereas operating costs fell by 5%; "
        "margins reached a record high. "
        "Colors available are red, blue, and green. "
        'The memo said "Wait, but check logs later" before launch.'
    )
    claims = decompose_claims(text, split_clauses=True)
    # First sentence splits into 3 clauses; short color list and quoted phrase stay intact.
    assert len(claims) == 5
    assert claims[0].context_prefix is None
    assert claims[1].context_prefix == claims[0].text
    assert claims[2].context_prefix == claims[0].text
    assert claims[0].sentence_index == claims[1].sentence_index == claims[2].sentence_index == 0
    assert claims[3].text == "Colors available are red, blue, and green."
    assert claims[3].context_prefix == (
        "Revenue grew by 20% last year, whereas operating costs fell by 5%; "
        "margins reached a record high."
    )
    assert claims[4].text == 'The memo said "Wait, but check logs later" before launch.'
    for claim in claims:
        assert text[claim.start_char : claim.end_char] == claim.text

    unsplit = decompose_claims(text, split_clauses=False, include_context=False)
    assert len(unsplit) == 3
    assert all(c.context_prefix is None for c in unsplit)


def test_decompose_empty_and_min_chars() -> None:
    assert decompose_claims("") == ()
    assert decompose_claims("   \n  ") == ()
    kept = decompose_claims("OK. That works properly.", min_claim_chars=5)
    assert len(kept) == 1
    assert kept[0].text == "That works properly."

    with pytest.raises(ValueError, match="min_claim_chars"):
        decompose_claims("Hello world.", min_claim_chars=0)


def test_decompose_block_scoped_context_and_nfd_uppercase_turkish() -> None:
    text = (
        "First paragraph claim one.\n\n"
        "Second paragraph starts fresh.\n"
        "- Bullet one is standalone.\n"
        "- Bullet two does not inherit bullet one."
    )
    claims = decompose_claims(text)
    assert [c.context_prefix for c in claims] == [None, None, None, None]

    # Multi-clause second sentence: clause 0 gets prev sentence, clause 1 gets clause 0.
    two_sent = (
        "Acme launched CloudSync in 2026. "
        "Revenue grew by 20% last year, whereas operating costs fell by 5%."
    )
    two_claims = decompose_claims(two_sent)
    assert len(two_claims) == 3
    assert two_claims[0].context_prefix is None
    assert two_claims[1].context_prefix == "Acme launched CloudSync in 2026."
    assert two_claims[2].context_prefix == "Revenue grew by 20% last year"

    # NFD Turkish abbreviation and uppercase "BUNA KARŞIN" contrastive clause.
    tr_nfd = (
        "Doc\u0327. Dr. Kaya yeni ofisi ac\u0327tı ve satıs\u0327lar arttı, "
        "BUNA KARS\u0327IN maliyetler sabit kaldı."
    )
    tr_claims = decompose_claims(tr_nfd)
    assert len(tr_claims) == 2
    assert tr_claims[0].text.startswith("Doc\u0327. Dr. Kaya")
    for claim in tr_claims:
        assert tr_nfd[claim.start_char : claim.end_char] == claim.text


@pytest.mark.parametrize("short_answer", ["1987", "HDFC", "yes", "19"])
def test_decompose_preserves_ultra_short_qa_answers(short_answer: str) -> None:
    claims = decompose_claims(f"  {short_answer}  ")
    assert len(claims) == 1
    assert claims[0].text == short_answer
    assert claims[0].start_char == 2
    assert claims[0].end_char == 2 + len(short_answer)


def test_decompose_punctuation_only_still_empty() -> None:
    assert decompose_claims("...") == ()
