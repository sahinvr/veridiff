"""Offline tests for Layer 1 EN/TR numeric, date, percentage, currency, and unit normalizer."""

from __future__ import annotations

import pytest

from veridiff import (
    EvidenceSpan,
    QuantityKind,
    check_numeric_consistency,
    extract_quantities,
)


def test_non_numeric_claim_returns_clean_signal() -> None:
    signal = check_numeric_consistency(
        "The service provides reliable local verification.",
        "The service runs offline on CPU.",
    )
    assert signal.has_numeric_claim is False
    assert signal.mismatch_detected is False
    assert signal.missing_values == ()
    assert signal.conflicting_pairs == ()


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Revenue reached 1.5M.", "Annual revenue was 1,500,000."),
        ("Gelir 1,5 milyon oldu.", "Yıllık gelir 1.500.000 olarak kaydedildi."),
        ("Over 15k users signed up.", "Toplam 15 bin kullanıcı kayıt oldu."),
        ("Total value was 1.250,50.", "Total value was 1,250.50."),
        ("Valuation hit $2.4B.", "The company was valued at 2,400,000,000 USD."),
        ("Kargo ücreti ₺1.500 oldu.", "Siparişlerde alt sınır 1500 TL olarak belirlendi."),
    ],
)
def test_magnitude_and_en_tr_format_equivalences(claim: str, evidence: str) -> None:
    signal = check_numeric_consistency(claim, evidence)
    assert signal.has_numeric_claim is True
    assert signal.mismatch_detected is False, signal.note


def test_single_dot_three_digits_en_vs_tr_context() -> None:
    en_qty = extract_quantities("Pi approximation is 3.142.")
    assert len(en_qty) == 1
    assert en_qty[0].value == pytest.approx(3.142)

    zero_qty = extract_quantities("Tolerance threshold is 0.125.")
    assert len(zero_qty) == 1
    assert zero_qty[0].value == pytest.approx(0.125)

    tr_qty = extract_quantities("Türkçe raporda 1.500 kişi katıldı.")
    assert len(tr_qty) == 1
    assert tr_qty[0].value == pytest.approx(1500.0)


def test_percentages_and_basis_points() -> None:
    assert not check_numeric_consistency(
        "Discount is 15%.", "İndirim oranı %15 olarak uygulanır."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Oran yüzde 15 oldu.", "Rate reached 15 percent."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Yield moved 50 bps.", "Yield changed by 0.5%."
    ).mismatch_detected

    conflict = check_numeric_consistency("Discount is 25%.", "Standard discount is 15%.")
    assert conflict.mismatch_detected is True
    assert conflict.conflicting_pairs == (("25%", "15%"),)


def test_currencies_match_and_conflict_on_code_or_value() -> None:
    assert not check_numeric_consistency(
        "Plan costs $1.5m.", "Plan costs 1,500,000 USD."
    ).mismatch_detected

    wrong_val = check_numeric_consistency("Fee is $200.", "Fee is $100.")
    assert wrong_val.mismatch_detected is True
    assert wrong_val.conflicting_pairs == (("$200", "$100"),)

    wrong_code = check_numeric_consistency("Price is $100.", "Price is €100.")
    assert wrong_code.mismatch_detected is True
    assert wrong_code.conflicting_pairs == (("$100", "€100"),)

    wrong_tr = check_numeric_consistency("Ücret 100 USD.", "Ücret 100 TL.")
    assert wrong_tr.mismatch_detected is True
    assert wrong_tr.conflicting_pairs == (("100 USD", "100 TL"),)


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Returns take 14 days.", "Returns are valid for 2 weeks."),
        ("İade süresi 14 gün.", "Ürünler 2 hafta içinde iade edilebilir."),
        ("Trial lasts 30 days.", "Deneme süresi 1 ay olarak tanımlanır."),
        ("Contract runs 12 months.", "The agreement is valid for 1 year."),
        ("SLA window is 24 hours.", "Support resolves tickets within 1 day."),
    ],
)
def test_duration_equivalences(claim: str, evidence: str) -> None:
    signal = check_numeric_consistency(claim, evidence)
    assert signal.mismatch_detected is False, signal.note


@pytest.mark.parametrize(
    ("claim", "evidence"),
    [
        ("Returns take 30 days.", "Returns are valid for 14 days."),
        ("Trial lasts 31 days.", "Trial lasts 30 days."),
        ("Warranty is 11 months.", "Warranty is 12 months."),
        ("Contract runs 11 months.", "Contract runs 1 year."),
    ],
)
def test_duration_conflicts(claim: str, evidence: str) -> None:
    signal = check_numeric_consistency(claim, evidence)
    assert signal.mismatch_detected is True
    assert len(signal.conflicting_pairs) == 1


def test_length_mass_and_data_units() -> None:
    assert not check_numeric_consistency(
        "Distance is 1.5 km.", "Distance is 1500 m."
    ).mismatch_detected
    assert not check_numeric_consistency("Weight is 2 kg.", "Weight is 2000 g.").mismatch_detected
    assert not check_numeric_consistency(
        "Storage is 1 GB.", "Storage is 1024 MB."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Storage is 1 GB.", "Storage is 1000 MB."
    ).mismatch_detected

    conflict = check_numeric_consistency("File size is 500 MB.", "File size is 256 MB.")
    assert conflict.mismatch_detected is True
    assert conflict.conflicting_pairs == (("500 MB", "256 MB"),)


def test_dates_en_tr_iso_partial_and_ambiguous() -> None:
    assert not check_numeric_consistency(
        "Launched 2026-03-14.", "Açılış tarihi 14.03.2026."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Launched March 14, 2026.", "Açılış 14 Mart 2026."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Launched in 2026.", "Launch date: 2026-03-14."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Launched March 2026.", "Launch date: 2026-03-14."
    ).mismatch_detected

    # Ambiguous slash date 03/04/2026 matches both DMY (3 April) and MDY (March 4).
    assert not check_numeric_consistency(
        "Due 03/04/2026.", "Son tarih 3 Nisan 2026."
    ).mismatch_detected
    assert not check_numeric_consistency("Due 03/04/2026.", "Due March 4, 2026.").mismatch_detected

    # More specific claim than evidence -> missing_values, not conflict.
    more_specific = check_numeric_consistency("Launched 14 Mart 2026.", "Launched in 2026.")
    assert more_specific.mismatch_detected is True
    assert more_specific.missing_values == ("14 Mart 2026",)
    assert more_specific.conflicting_pairs == ()

    # Conflicting day / year -> conflicting_pairs.
    wrong_day = check_numeric_consistency("Launched 15 Mart 2026.", "Launched 14 Mart 2026.")
    assert wrong_day.mismatch_detected is True
    assert wrong_day.conflicting_pairs == (("15 Mart 2026", "14 Mart 2026"),)

    wrong_year = check_numeric_consistency("Launched in 2025.", "Launch date: 2026-03-14.")
    assert wrong_year.mismatch_detected is True
    assert wrong_year.conflicting_pairs == (("2025", "2026-03-14"),)


def test_missing_values_and_non_quantity_protection() -> None:
    missing = check_numeric_consistency(
        "Revenue hit $500k in 2026.",
        "The company focused on customer satisfaction.",
    )
    assert missing.mismatch_detected is True
    assert missing.missing_values == ("$500k", "2026")
    assert missing.conflicting_pairs == ()

    ignored = extract_quantities(
        "See https://example.com/2026/v2.1 for v1.2.0 UTF-8 ISO-9001 support running 24/7."
    )
    assert ignored == ()

    mixed = extract_quantities("Length is 1.5m while sales hit 1.5M.")
    assert len(mixed) == 2
    assert mixed[0].kind is QuantityKind.LENGTH
    assert mixed[0].value == pytest.approx(1.5)
    assert mixed[1].kind is QuantityKind.NUMBER
    assert mixed[1].value == pytest.approx(1_500_000.0)


def test_check_numeric_consistency_accepts_evidence_spans() -> None:
    spans = (
        EvidenceSpan(
            source_id="policy.md",
            text="Returns are valid within 14 days.",
            start_char=0,
            end_char=33,
            page_num=1,
            retrieval_score=2.1,
        ),
        EvidenceSpan(
            source_id="pricing.md",
            text="Express shipping costs 99 TL.",
            start_char=0,
            end_char=29,
            page_num=1,
            retrieval_score=1.5,
        ),
    )
    ok = check_numeric_consistency("Returns take 2 weeks and shipping is 99 TL.", spans)
    assert ok.has_numeric_claim is True
    assert ok.mismatch_detected is False
    assert ok.note is not None


def test_prefix_symbols_never_hijack_subsequent_numbers() -> None:
    pct_pair = extract_quantities("Rates were 15% 20%.")
    assert [(q.kind, q.value) for q in pct_pair] == [
        (QuantityKind.PERCENT, 15.0),
        (QuantityKind.PERCENT, 20.0),
    ]

    pct_dur = extract_quantities("Growth was 10% 3 years ago.")
    assert [(q.kind, q.raw) for q in pct_dur] == [
        (QuantityKind.PERCENT, "10%"),
        (QuantityKind.DURATION, "3 years"),
    ]

    tl_dur = extract_quantities("Ücret 100₺ 2 gün içinde ödenir.")
    assert [(q.kind, q.raw) for q in tl_dur] == [
        (QuantityKind.CURRENCY, "100₺"),
        (QuantityKind.DURATION, "2 gün"),
    ]

    # Must not match across newlines.
    multiline = extract_quantities("Margin: 15%\n1,000 units.")
    assert [(q.kind, q.value) for q in multiline] == [
        (QuantityKind.PERCENT, 15.0),
        (QuantityKind.NUMBER, 1000.0),
    ]


def test_case_insensitive_currencies_and_magnitudes() -> None:
    assert not check_numeric_consistency(
        "Revenue hit $1.5 Million.",
        "Annual revenue was 1,500,000 USD.",
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Tutar 1.5 Milyon TL oldu.",
        "Toplam tutar 1.500.000 TRY.",
    ).mismatch_detected

    cross_curr = check_numeric_consistency("Price is 100 Türk Lirası.", "Price is 100 USD.")
    assert cross_curr.mismatch_detected is True
    assert cross_curr.conflicting_pairs == (("100 Türk Lirası", "100 USD"),)

    dollars_vs_eur = check_numeric_consistency("Fee is 100 Dollars.", "Fee is 100 EUR.")
    assert dollars_vs_eur.mismatch_detected is True
    assert dollars_vs_eur.conflicting_pairs == (("100 Dollars", "100 EUR"),)


def test_negative_numbers_and_sign_flips() -> None:
    assert not check_numeric_consistency(
        "Margin changed -15%.", "Margin fell by -15%."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Net impact was -$100.", "Net impact was $-100."
    ).mismatch_detected

    pct_flip = check_numeric_consistency("Growth was -15%.", "Growth was 15%.")
    assert pct_flip.mismatch_detected is True
    assert pct_flip.conflicting_pairs == (("-15%", "15%"),)

    curr_flip = check_numeric_consistency("Balance is -$100.", "Balance is $100.")
    assert curr_flip.mismatch_detected is True
    assert curr_flip.conflicting_pairs == (("-$100", "$100"),)

    num_flip = check_numeric_consistency("Delta is -2.5.", "Delta is 2.5.")
    assert num_flip.mismatch_detected is True
    assert num_flip.conflicting_pairs == (("-2.5", "2.5"),)

    # Zero equivalence including negative zero.
    assert not check_numeric_consistency("Change is 0%.", "Change is 0.0%.").mismatch_detected
    assert not check_numeric_consistency("Offset is -0.", "Offset is 0.").mismatch_detected


def test_uppercase_tr_yil_and_nfd_normalization() -> None:
    yil_qty = extract_quantities("GARANTİ SÜRESİ 2 YIL.")
    assert len(yil_qty) == 1
    assert yil_qty[0].kind is QuantityKind.DURATION
    assert yil_qty[0].value == pytest.approx(2 * 31_536_000.0)

    # NFD macOS "I\u0307" combined with Turkish month/currency.
    nfd_claim = "Tarih 14 Mart 2026 ve tutar 100 TL."
    nfd_evidence = "I\u0307nceleme 2026-03-14 tarihinde 100 TRY olarak onaylandı."
    assert not check_numeric_consistency(nfd_claim, nfd_evidence).mismatch_detected


def test_decades_count_nouns_invalid_dates_and_tr_context() -> None:
    assert extract_quantities("Popular during the 1990s and 2020s.") == ()

    # Bare 4-digit count before noun is NUMBER, not DATE.
    assert not check_numeric_consistency(
        "The app serves 2000 users.",
        "The app serves 2,000 users.",
    ).mismatch_detected

    # Invalid calendar dates must not leak into NUMBER/YEAR.
    assert extract_quantities("Invalid date 29.02.2026 and 2026-02-29.") == ()
    # Valid leap year date works.
    leap = extract_quantities("Leap day was 2024-02-29.")
    assert len(leap) == 1
    assert leap[0].date_parts == (2024, 2, 29)

    # Single Turkish proper name or English "bin" must not flip EN decimal parsing.
    en_name = extract_quantities("Ömer measured 1.250 in the bin.")
    assert len(en_name) == 1
    assert en_name[0].value == pytest.approx(1.25)

    # Currency conflict prefers same currency code over closer cross-currency value.
    curr_rank = check_numeric_consistency("Cost is $200.", "Other item €199 and base cost $50.")
    assert curr_rank.conflicting_pairs == (("$200", "$50"),)

    # Empty text & empty evidence handling.
    assert check_numeric_consistency("", "").has_numeric_claim is False
    empty_ev = check_numeric_consistency("Limit is 10.", "")
    assert empty_ev.mismatch_detected is True
    assert empty_ev.missing_values == ("10",)


def test_hyphenated_durations_and_units() -> None:
    conflict = check_numeric_consistency(
        "It allows refunds within 30 days.",
        "Standard plans include a 14-day refund window.",
    )
    assert conflict.mismatch_detected is True
    assert conflict.conflicting_pairs == (("30 days", "14-day"),)
    assert conflict.missing_values == ()

    assert not check_numeric_consistency(
        "Warranty is 5 years.", "Offers a 5-year warranty."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Trial is 14 days.", "Starts with a 2-week trial."
    ).mismatch_detected


def test_context_scoped_conflict_matching_reduces_unrelated_entity_fps() -> None:
    # Unrelated number in a separate sentence must NOT become a hard conflict pair.
    unrelated = check_numeric_consistency(
        "Anne Frank died at age 15.",
        "In 1944, 200 people worked at the factory. Anne Frank lived in Amsterdam.",
    )
    assert unrelated.mismatch_detected is True
    assert unrelated.conflicting_pairs == ()
    assert "15" in unrelated.missing_values

    # Multi-entity same-kind currency conflict picks the matching entity ("Team tier $49").
    multi_entity = check_numeric_consistency(
        "The Team tier costs $29 per month.",
        "Enterprise plans cost $99 per month. The Team tier costs $49 per month.",
    )
    assert multi_entity.conflicting_pairs == (("$29", "$49"),)
    assert not check_numeric_consistency(
        "Limit is 10 km.", "Covers a 10-km radius."
    ).mismatch_detected
    assert not check_numeric_consistency(
        "Upload is 512 MB.", "Supports 512-MB files."
    ).mismatch_detected


def test_check_numeric_consistency_accepts_source_chunk() -> None:
    from veridiff.schemas import SourceChunk

    chunk = SourceChunk(
        source_id="policy.md",
        chunk_id="policy.md#c0",
        text="Standard customers may request a refund within 14 days.",
        start_char=0,
        end_char=55,
    )
    ok = check_numeric_consistency("Refunds take 14 days.", (chunk,))
    assert ok.has_numeric_claim is True
    assert ok.mismatch_detected is False

    conflict = check_numeric_consistency("Refunds take 30 days.", (chunk,))
    assert conflict.mismatch_detected is True
    assert conflict.conflicting_pairs == (("30 days", "14 days"),)
