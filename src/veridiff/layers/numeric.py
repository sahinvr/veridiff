"""Layer 1: deterministic EN/TR numeric, date, percentage, currency, and unit normalizer."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum

from veridiff.schemas import EvidenceSpan, NumericSignal, SourceChunk

DateTuple = tuple[int | None, int | None, int | None]

_TR_LOWER_MAP = str.maketrans("ÇĞİÖŞÜ", "çğıöşü")
_TR_HINT_CHARS = frozenset("çğıöşüÇĞİÖŞÜ")
_TR_HINT_WORDS = frozenset(
    {
        "tl",
        "lira",
        "lirası",
        "lirasi",
        "türk",
        "milyon",
        "milyar",
        "trilyon",
        "yüzde",
        "gün",
        "hafta",
        "ay",
        "yıl",
        "yil",
        "sene",
        "saat",
        "dakika",
        "saniye",
        "milisaniye",
        "metre",
        "kilometre",
    }
)
_COUNT_NOUNS_AFTER_YEAR = frozenset(
    {
        "user",
        "users",
        "customer",
        "customers",
        "client",
        "clients",
        "people",
        "person",
        "item",
        "items",
        "unit",
        "units",
        "order",
        "orders",
        "request",
        "requests",
        "token",
        "tokens",
        "claim",
        "claims",
        "employee",
        "employees",
        "member",
        "members",
        "record",
        "records",
        "file",
        "files",
        "kişi",
        "kisi",
        "adet",
        "kullanıcı",
        "kullanici",
        "müşteri",
        "musteri",
        "ürün",
        "urun",
        "çalışan",
        "calisan",
        "üye",
        "uye",
        "sipariş",
        "siparis",
        "istek",
    }
)

_NUM_CORE = r"(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?)"
_RELATIVE_TOL_STRICT = 1e-3
_RELATIVE_TOL_DURATION_CROSS_UNIT = 0.015
_RELATIVE_TOL_DATA_CROSS_UNIT = 0.025


class QuantityKind(StrEnum):
    """Canonical semantic category of an extracted quantitative mention."""

    DATE = "DATE"
    CURRENCY = "CURRENCY"
    PERCENT = "PERCENT"
    DURATION = "DURATION"
    LENGTH = "LENGTH"
    MASS = "MASS"
    DATA = "DATA"
    NUMBER = "NUMBER"


@dataclass(frozen=True, slots=True)
class NormalizedQuantity:
    """Immutable normalized representation of a numeric or temporal mention."""

    raw: str
    kind: QuantityKind
    value: float | None
    unit: str | None
    date_parts: DateTuple | None = None
    alt_date_parts: DateTuple | None = None
    start_char: int = 0
    end_char: int = 0
    source_unit: str | None = None


_MAGNITUDE_MAP: dict[str, float] = {
    "k": 1e3,
    "thousand": 1e3,
    "bin": 1e3,
    "m": 1e6,
    "mn": 1e6,
    "million": 1e6,
    "milyon": 1e6,
    "b": 1e9,
    "bn": 1e9,
    "billion": 1e9,
    "milyar": 1e9,
    "t": 1e12,
    "trillion": 1e12,
    "trilyon": 1e12,
}

_CURRENCY_MAP: dict[str, str] = {
    "$": "USD",
    "usd": "USD",
    "dollar": "USD",
    "dollars": "USD",
    "dolar": "USD",
    "doları": "USD",
    "dolari": "USD",
    "€": "EUR",
    "eur": "EUR",
    "euro": "EUR",
    "euros": "EUR",
    "avro": "EUR",
    "avros": "EUR",
    "£": "GBP",
    "gbp": "GBP",
    "pound": "GBP",
    "pounds": "GBP",
    "₺": "TRY",
    "try": "TRY",
    "tl": "TRY",
    "lira": "TRY",
    "lirası": "TRY",
    "lirasi": "TRY",
}

_MONTH_MAP: dict[str, int] = {
    # English full & abbreviated
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
    # Turkish full & common abbreviations
    "ocak": 1,
    "oca": 1,
    "şubat": 2,
    "şub": 2,
    "subat": 2,
    "mart": 3,
    "nisan": 4,
    "nis": 4,
    "mayıs": 5,
    "mayis": 5,
    "haziran": 6,
    "haz": 6,
    "temmuz": 7,
    "tem": 7,
    "ağustos": 8,
    "ağu": 8,
    "agustos": 8,
    "eylül": 9,
    "eyl": 9,
    "eylul": 9,
    "ekim": 10,
    "eki": 10,
    "kasım": 11,
    "kas": 11,
    "kasim": 11,
    "aralık": 12,
    "ara": 12,
    "aralik": 12,
}

_DURATION_UNITS: dict[str, tuple[float, str]] = {
    "ms": (0.001, "ms"),
    "millisecond": (0.001, "ms"),
    "milliseconds": (0.001, "ms"),
    "milisaniye": (0.001, "ms"),
    "s": (1.0, "s"),
    "sec": (1.0, "s"),
    "secs": (1.0, "s"),
    "second": (1.0, "s"),
    "seconds": (1.0, "s"),
    "sn": (1.0, "s"),
    "saniye": (1.0, "s"),
    "min": (60.0, "min"),
    "mins": (60.0, "min"),
    "minute": (60.0, "min"),
    "minutes": (60.0, "min"),
    "dk": (60.0, "min"),
    "dakika": (60.0, "min"),
    "h": (3600.0, "h"),
    "hr": (3600.0, "h"),
    "hrs": (3600.0, "h"),
    "hour": (3600.0, "h"),
    "hours": (3600.0, "h"),
    "saat": (3600.0, "h"),
    "day": (86400.0, "day"),
    "days": (86400.0, "day"),
    "gün": (86400.0, "day"),
    "gun": (86400.0, "day"),
    "week": (604800.0, "week"),
    "weeks": (604800.0, "week"),
    "hafta": (604800.0, "week"),
    "month": (2592000.0, "month"),
    "months": (2592000.0, "month"),
    "ay": (2592000.0, "month"),
    "year": (31536000.0, "year"),
    "years": (31536000.0, "year"),
    "yr": (31536000.0, "year"),
    "yrs": (31536000.0, "year"),
    "yıl": (31536000.0, "year"),
    "yil": (31536000.0, "year"),
    "sene": (31536000.0, "year"),
}

_LENGTH_UNITS: dict[str, tuple[float, str]] = {
    "mm": (0.001, "mm"),
    "millimeter": (0.001, "mm"),
    "millimeters": (0.001, "mm"),
    "milimetre": (0.001, "mm"),
    "cm": (0.01, "cm"),
    "centimeter": (0.01, "cm"),
    "centimeters": (0.01, "cm"),
    "santimetre": (0.01, "cm"),
    "m": (1.0, "m"),
    "meter": (1.0, "m"),
    "meters": (1.0, "m"),
    "metre": (1.0, "m"),
    "km": (1000.0, "km"),
    "kilometer": (1000.0, "km"),
    "kilometers": (1000.0, "km"),
    "kilometre": (1000.0, "km"),
}

_MASS_UNITS: dict[str, tuple[float, str]] = {
    "mg": (0.001, "mg"),
    "milligram": (0.001, "mg"),
    "milligrams": (0.001, "mg"),
    "miligram": (0.001, "mg"),
    "g": (1.0, "g"),
    "gr": (1.0, "g"),
    "gram": (1.0, "g"),
    "grams": (1.0, "g"),
    "kg": (1000.0, "kg"),
    "kilogram": (1000.0, "kg"),
    "kilograms": (1000.0, "kg"),
    "ton": (1_000_000.0, "ton"),
    "tons": (1_000_000.0, "ton"),
    "tonne": (1_000_000.0, "ton"),
    "tonnes": (1_000_000.0, "ton"),
}

_DATA_UNITS: dict[str, tuple[float, str]] = {
    "kb": (1e3, "KB"),
    "mb": (1e6, "MB"),
    "gb": (1e9, "GB"),
    "tb": (1e12, "TB"),
}

# Pre-masking patterns for non-quantity technical tokens and decades.
_IGNORE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE),
    re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    re.compile(r"(?<![A-Za-z0-9])v\d+\.\d+(?:\.\d+)*\b", re.IGNORECASE),
    re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{2,}-\d+(?:-\d+)*\b"),
    re.compile(r"(?<!\d)24/7(?!\d)"),
    re.compile(r"(?<!\d)(?:19|20)\d0s(?![A-Za-zÇĞİÖŞÜçğıöşü])"),
)

_MONTH_ALT = "|".join(sorted(_MONTH_MAP.keys(), key=len, reverse=True))
_ISO_DATE_RE = re.compile(r"(?<!\d)(\d{4})[-/](\d{1,2})[-/](\d{1,2})(?!\d)")
_DOT_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})\.(\d{1,2})\.(\d{4})(?!\d)")
_SLASH_DATE_RE = re.compile(r"(?<!\d)(\d{1,2})/(\d{1,2})/(\d{4})(?!\d)")
_DMY_NAMED_RE = re.compile(
    rf"(?<!\d)(\d{{1,2}})(?:st|nd|rd|th)?[ \t]+({_MONTH_ALT})\.?[ \t]+(\d{{4}})(?!\d)",
)
_MDY_NAMED_RE = re.compile(
    rf"(?<![a-zçğıöşü])({_MONTH_ALT})\.?[ \t]+(\d{{1,2}})(?:st|nd|rd|th)?,?[ \t]+(\d{{4}})(?!\d)",
)
_MY_NAMED_RE = re.compile(
    rf"(?<![a-zçğıöşü])({_MONTH_ALT})\.?[ \t]+(\d{{4}})(?!\d)",
)

_MAG_ALT_LOWER = r"trilyon|trillion|milyar|billion|milyon|million|thousand|bin|mn|bn|[kmbt]"
_CURR_SUFFIX_LOWER = (
    r"usd|eur|gbp|try|tl|₺|"
    r"dollars?|dolar(?:ı|i)?|euros?|avros?|pounds?|türk[ \t]+lirası|türk[ \t]+lirasi|lira(?:sı|si)?"
)
_SIGN_OPT = r"([-\u2212]?)"

# All currency and plain-number regexes run against Turkish-lowercased text (1:1 length).
_CURRENCY_PREFIX_RE = re.compile(
    rf"(?<![\da-zçğıöşü]){_SIGN_OPT}([$€£₺])[ \t]*{_SIGN_OPT}({_NUM_CORE})"
    rf"(?:[ \t]*({_MAG_ALT_LOWER}))?(?![a-zçğıöşü])",
)
_CURRENCY_SUFFIX_RE = re.compile(
    rf"(?<![a-zçğıöşü\d]){_SIGN_OPT}({_NUM_CORE})(?:[ \t]*({_MAG_ALT_LOWER}))?[ \t]*"
    rf"({_CURR_SUFFIX_LOWER})(?![a-zçğıöşü])",
)

_PERCENT_PREFIX_SYM_RE = re.compile(
    rf"(?<![\da-zçğıöşü]){_SIGN_OPT}%[ \t]*{_SIGN_OPT}({_NUM_CORE})(?![\da-zçğıöşü])"
)
_PERCENT_PREFIX_WORD_RE = re.compile(
    rf"(?<![a-zçğıöşü])yüzde[ \t]+{_SIGN_OPT}({_NUM_CORE})(?![\da-zçğıöşü])"
)
_PERCENT_SUFFIX_RE = re.compile(
    rf"(?<![a-zçğıöşü\d]){_SIGN_OPT}({_NUM_CORE})[ \t]*(%|percent|per[ \t]+cent|pct)(?![a-zçğıöşü])"
)
_BPS_RE = re.compile(
    rf"(?<![a-zçğıöşü\d]){_SIGN_OPT}({_NUM_CORE})[ \t]*"
    rf"(bps|basis[ \t]+points?|baz[ \t]+puan(?:ı|i)?)(?![a-zçğıöşü])"
)

_UNIT_SEP = r"(?:[ \t]*|-)"
_DURATION_ALT = "|".join(sorted(_DURATION_UNITS.keys(), key=len, reverse=True))
_DURATION_RE = re.compile(
    rf"(?<![a-zçğıöşü\d]){_SIGN_OPT}({_NUM_CORE}){_UNIT_SEP}({_DURATION_ALT})(?![a-zçğıöşü])"
)

_LENGTH_ALT = "|".join(sorted(_LENGTH_UNITS.keys(), key=len, reverse=True))
_LENGTH_RE = re.compile(
    rf"(?<![A-Za-zÇĞİÖŞÜçğıöşü\d]){_SIGN_OPT}({_NUM_CORE}){_UNIT_SEP}({_LENGTH_ALT})"
    rf"(?![A-Za-zÇĞİÖŞÜçğıöşü])"
)

_MASS_ALT = "|".join(sorted(_MASS_UNITS.keys(), key=len, reverse=True))
_MASS_RE = re.compile(
    rf"(?<![A-Za-zÇĞİÖŞÜçğıöşü\d]){_SIGN_OPT}({_NUM_CORE}){_UNIT_SEP}({_MASS_ALT})"
    rf"(?![A-Za-zÇĞİÖŞÜçğıöşü])"
)

_DATA_RE = re.compile(
    rf"(?<![A-Za-zÇĞİÖŞÜçğıöşü\d]){_SIGN_OPT}({_NUM_CORE}){_UNIT_SEP}"
    rf"(KB|MB|GB|TB|kb|mb|gb|tb)(?![A-Za-zÇĞİÖŞÜçğıöşü])"
)

_YEAR_RE = re.compile(r"(?<!\d)(19\d{2}|20\d{2})(?![\da-zçğıöşü]|\.\d|,\d)")
_PLAIN_NUM_RE = re.compile(
    rf"(?<![a-zçğıöşü\d]){_SIGN_OPT}({_NUM_CORE})(?:[ \t]*({_MAG_ALT_LOWER}))?(?![a-zçğıöşü])"
)
_NEXT_WORD_RE = re.compile(r"[ \t]+([a-zçğıöşü]+)")

_THOUSANDS_COMMA_RE = re.compile(r"^\d{1,3}(?:,\d{3})+$")
_MULTI_DOT_THOUSANDS_RE = re.compile(r"^\d{1,3}(?:\.\d{3}){2,}$")
_SINGLE_DOT_THREE_RE = re.compile(r"^[1-9]\d{0,2}\.\d{3}$")


def _lower_tr_keep_len(text: str) -> str:
    """Lowercase NFC text with Turkish ``İ -> i`` while keeping character length 1:1."""
    return text.translate(_TR_LOWER_MAP).lower()


def _detect_tr_context(lower_text: str, original_text: str) -> bool:
    tokens = re.findall(r"[a-zçğıöşü]+", lower_text)
    if any(tok in _TR_HINT_WORDS for tok in tokens):
        return True
    # Require >= 2 distinct tokens containing Turkish diacritics so a single proper name
    # in English prose (e.g. "Ömer reported 1.250") does not switch global number parsing.
    tr_diacritic_tokens = [
        tok
        for tok in re.findall(r"[A-Za-zÇĞİÖŞÜçğıöşü]+", original_text)
        if any(ch in _TR_HINT_CHARS for ch in tok)
    ]
    return len(tr_diacritic_tokens) >= 2


def _parse_number(raw: str, *, negative: bool = False, prefer_tr: bool = False) -> float:
    token = raw.strip()
    if "," in token and "." in token:
        if token.rfind(",") > token.rfind("."):
            normalized = token.replace(".", "").replace(",", ".")
        else:
            normalized = token.replace(",", "")
    elif "," in token:
        if _THOUSANDS_COMMA_RE.fullmatch(token):
            normalized = token.replace(",", "")
        else:
            normalized = token.replace(",", ".")
    elif "." in token:
        if _MULTI_DOT_THOUSANDS_RE.fullmatch(token) or (
            prefer_tr and _SINGLE_DOT_THREE_RE.fullmatch(token)
        ):
            normalized = token.replace(".", "")
        else:
            normalized = token
    else:
        normalized = token

    value = float(normalized)
    if negative and value != 0.0:
        return -value
    return value


def _is_negative_sign(sign_a: str, sign_b: str = "") -> bool:
    # Two minus signs cancel out; ignore unlikely double signs cleanly via parity.
    count = int(bool(sign_a)) + int(bool(sign_b))
    return (count % 2) == 1


def _magnitude_factor(suffix: str | None) -> float:
    if not suffix:
        return 1.0
    return _MAGNITUDE_MAP.get(suffix, 1.0)


def _is_valid_date(year: int, month: int, day: int) -> bool:
    try:
        date(year, month, day)
    except ValueError:
        return False
    return True


def _span_free(mask: list[bool], start: int, end: int) -> bool:
    return not any(mask[start:end])


def _mark_span(mask: list[bool], start: int, end: int) -> None:
    for idx in range(start, end):
        mask[idx] = True


def _normalize_currency_code(raw_curr: str) -> str:
    norm = _lower_tr_keep_len(raw_curr).strip()
    if norm.startswith("türk"):
        return "TRY"
    return _CURRENCY_MAP.get(norm, norm.upper())


def _extract_dates(
    text: str,
    lower_text: str,
    mask: list[bool],
    out: list[NormalizedQuantity],
) -> None:
    for match in _ISO_DATE_RE.finditer(text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        y, m, d = int(match.group(1)), int(match.group(2)), int(match.group(3))
        # Always mask date-shaped tokens so invalid dates (e.g. 2026-02-29) do not leak.
        _mark_span(mask, s, e)
        if _is_valid_date(y, m, d):
            out.append(
                NormalizedQuantity(
                    raw=text[s:e],
                    kind=QuantityKind.DATE,
                    value=None,
                    unit=None,
                    date_parts=(y, m, d),
                    start_char=s,
                    end_char=e,
                )
            )

    for match in _DOT_DATE_RE.finditer(text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        d, m, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        _mark_span(mask, s, e)
        if _is_valid_date(y, m, d):
            out.append(
                NormalizedQuantity(
                    raw=text[s:e],
                    kind=QuantityKind.DATE,
                    value=None,
                    unit=None,
                    date_parts=(y, m, d),
                    start_char=s,
                    end_char=e,
                )
            )

    for match in _SLASH_DATE_RE.finditer(text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        a, b, y = int(match.group(1)), int(match.group(2)), int(match.group(3))
        primary: DateTuple | None = None
        alt: DateTuple | None = None
        if a > 12 and _is_valid_date(y, b, a):
            primary = (y, b, a)
        elif b > 12 and _is_valid_date(y, a, b):
            primary = (y, a, b)
        elif a <= 12 and b <= 12:
            if _is_valid_date(y, b, a):
                primary = (y, b, a)
            if a != b and _is_valid_date(y, a, b):
                alt = (y, a, b)
        _mark_span(mask, s, e)
        if primary is not None:
            out.append(
                NormalizedQuantity(
                    raw=text[s:e],
                    kind=QuantityKind.DATE,
                    value=None,
                    unit=None,
                    date_parts=primary,
                    alt_date_parts=alt,
                    start_char=s,
                    end_char=e,
                )
            )

    for match in _DMY_NAMED_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        d = int(match.group(1))
        m = _MONTH_MAP[match.group(2)]
        y = int(match.group(3))
        if _is_valid_date(y, m, d):
            _mark_span(mask, s, e)
            out.append(
                NormalizedQuantity(
                    raw=text[s:e],
                    kind=QuantityKind.DATE,
                    value=None,
                    unit=None,
                    date_parts=(y, m, d),
                    start_char=s,
                    end_char=e,
                )
            )

    for match in _MDY_NAMED_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        m = _MONTH_MAP[match.group(1)]
        d = int(match.group(2))
        y = int(match.group(3))
        if _is_valid_date(y, m, d):
            _mark_span(mask, s, e)
            out.append(
                NormalizedQuantity(
                    raw=text[s:e],
                    kind=QuantityKind.DATE,
                    value=None,
                    unit=None,
                    date_parts=(y, m, d),
                    start_char=s,
                    end_char=e,
                )
            )

    for match in _MY_NAMED_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        m = _MONTH_MAP[match.group(1)]
        y = int(match.group(2))
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=QuantityKind.DATE,
                value=None,
                unit=None,
                date_parts=(y, m, None),
                start_char=s,
                end_char=e,
            )
        )


def _extract_currencies(
    text: str,
    lower_text: str,
    mask: list[bool],
    prefer_tr_global: bool,
    out: list[NormalizedQuantity],
) -> None:
    for match in _CURRENCY_PREFIX_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        code = _normalize_currency_code(match.group(2))
        negative = _is_negative_sign(match.group(1), match.group(3))
        val = _parse_number(
            match.group(4),
            negative=negative,
            prefer_tr=(code == "TRY" or prefer_tr_global),
        ) * _magnitude_factor(match.group(5))
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=QuantityKind.CURRENCY,
                value=val,
                unit=code,
                start_char=s,
                end_char=e,
                source_unit=code,
            )
        )

    for match in _CURRENCY_SUFFIX_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        code = _normalize_currency_code(match.group(4))
        negative = _is_negative_sign(match.group(1))
        val = _parse_number(
            match.group(2),
            negative=negative,
            prefer_tr=(code == "TRY" or prefer_tr_global),
        ) * _magnitude_factor(match.group(3))
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=QuantityKind.CURRENCY,
                value=val,
                unit=code,
                start_char=s,
                end_char=e,
                source_unit=code,
            )
        )


def _extract_percentages(
    text: str,
    lower_text: str,
    mask: list[bool],
    prefer_tr_global: bool,
    out: list[NormalizedQuantity],
) -> None:
    for match in _PERCENT_PREFIX_SYM_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        negative = _is_negative_sign(match.group(1), match.group(2))
        val = _parse_number(match.group(3), negative=negative, prefer_tr=True)
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=QuantityKind.PERCENT,
                value=val,
                unit="%",
                start_char=s,
                end_char=e,
                source_unit="%",
            )
        )

    for match in _PERCENT_PREFIX_WORD_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        negative = _is_negative_sign(match.group(1))
        val = _parse_number(match.group(2), negative=negative, prefer_tr=True)
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=QuantityKind.PERCENT,
                value=val,
                unit="%",
                start_char=s,
                end_char=e,
                source_unit="%",
            )
        )

    for match in _PERCENT_SUFFIX_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        negative = _is_negative_sign(match.group(1))
        val = _parse_number(match.group(2), negative=negative, prefer_tr=prefer_tr_global)
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=QuantityKind.PERCENT,
                value=val,
                unit="%",
                start_char=s,
                end_char=e,
                source_unit="%",
            )
        )

    for match in _BPS_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        negative = _is_negative_sign(match.group(1))
        val = _parse_number(match.group(2), negative=negative, prefer_tr=prefer_tr_global) / 100.0
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=QuantityKind.PERCENT,
                value=val,
                unit="%",
                start_char=s,
                end_char=e,
                source_unit="bps",
            )
        )


def _extract_scaled_units(
    text: str,
    search_text: str,
    pattern: re.Pattern[str],
    unit_map: dict[str, tuple[float, str]],
    *,
    kind: QuantityKind,
    base_unit: str,
    mask: list[bool],
    prefer_tr_global: bool,
    out: list[NormalizedQuantity],
) -> None:
    for match in pattern.finditer(search_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        negative = _is_negative_sign(match.group(1))
        unit_key = _lower_tr_keep_len(match.group(3))
        factor, canon_source = unit_map[unit_key]
        val = _parse_number(match.group(2), negative=negative, prefer_tr=prefer_tr_global) * factor
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=text[s:e],
                kind=kind,
                value=val,
                unit=base_unit,
                start_char=s,
                end_char=e,
                source_unit=canon_source,
            )
        )


def extract_quantities(text: str) -> tuple[NormalizedQuantity, ...]:
    """Extract and normalize EN/TR dates, currencies, percentages, units, and numbers."""
    if not text:
        return ()

    # Normalize to NFC so macOS NFD Turkish characters (e.g. "I\u0307") match 1:1.
    norm_text = unicodedata.normalize("NFC", text)
    mask = [False] * len(norm_text)
    for pattern in _IGNORE_PATTERNS:
        for match in pattern.finditer(norm_text):
            _mark_span(mask, match.start(), match.end())

    lower_text = _lower_tr_keep_len(norm_text)
    prefer_tr = _detect_tr_context(lower_text, norm_text)
    out: list[NormalizedQuantity] = []

    _extract_dates(norm_text, lower_text, mask, out)
    _extract_currencies(norm_text, lower_text, mask, prefer_tr, out)
    _extract_percentages(norm_text, lower_text, mask, prefer_tr, out)

    _extract_scaled_units(
        norm_text,
        lower_text,
        _DURATION_RE,
        _DURATION_UNITS,
        kind=QuantityKind.DURATION,
        base_unit="s",
        mask=mask,
        prefer_tr_global=prefer_tr,
        out=out,
    )
    _extract_scaled_units(
        norm_text,
        norm_text,
        _LENGTH_RE,
        _LENGTH_UNITS,
        kind=QuantityKind.LENGTH,
        base_unit="m",
        mask=mask,
        prefer_tr_global=prefer_tr,
        out=out,
    )
    _extract_scaled_units(
        norm_text,
        norm_text,
        _MASS_RE,
        _MASS_UNITS,
        kind=QuantityKind.MASS,
        base_unit="g",
        mask=mask,
        prefer_tr_global=prefer_tr,
        out=out,
    )
    _extract_scaled_units(
        norm_text,
        norm_text,
        _DATA_RE,
        _DATA_UNITS,
        kind=QuantityKind.DATA,
        base_unit="B",
        mask=mask,
        prefer_tr_global=prefer_tr,
        out=out,
    )

    for match in _YEAR_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        next_word_match = _NEXT_WORD_RE.match(lower_text, e)
        if next_word_match is not None and next_word_match.group(1) in _COUNT_NOUNS_AFTER_YEAR:
            continue
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=norm_text[s:e],
                kind=QuantityKind.DATE,
                value=None,
                unit=None,
                date_parts=(int(match.group(1)), None, None),
                start_char=s,
                end_char=e,
            )
        )

    for match in _PLAIN_NUM_RE.finditer(lower_text):
        s, e = match.span()
        if not _span_free(mask, s, e):
            continue
        negative = _is_negative_sign(match.group(1))
        mag_suffix = match.group(3)
        # In plain numbers, lowercase single-letter 'm' is never million (only uppercase 'M').
        if mag_suffix == "m" and norm_text[match.start(3)] == "m":
            mag_suffix = None
            e = match.end(2)
        val = _parse_number(match.group(2), negative=negative, prefer_tr=prefer_tr) * (
            _magnitude_factor(mag_suffix)
        )
        _mark_span(mask, s, e)
        out.append(
            NormalizedQuantity(
                raw=norm_text[s:e],
                kind=QuantityKind.NUMBER,
                value=val,
                unit=None,
                start_char=s,
                end_char=e,
            )
        )

    out.sort(key=lambda q: (q.start_char, q.end_char))
    return tuple(out)


def _date_candidates(quantity: NormalizedQuantity) -> tuple[DateTuple, ...]:
    cands: list[DateTuple] = []
    if quantity.date_parts is not None:
        cands.append(quantity.date_parts)
    if quantity.alt_date_parts is not None:
        cands.append(quantity.alt_date_parts)
    return tuple(cands)


def _dates_match(claim_q: NormalizedQuantity, evidence_q: NormalizedQuantity) -> bool:
    for c_parts in _date_candidates(claim_q):
        for e_parts in _date_candidates(evidence_q):
            if all(
                c_val is None or e_val == c_val
                for c_val, e_val in zip(c_parts, e_parts, strict=True)
            ):
                return True
    return False


def _dates_conflict(claim_q: NormalizedQuantity, evidence_q: NormalizedQuantity) -> bool:
    """Return True if every candidate pairing disagrees on at least one shared component."""
    claim_cands = _date_candidates(claim_q)
    ev_cands = _date_candidates(evidence_q)
    if not claim_cands or not ev_cands:
        return False
    for c_parts in claim_cands:
        for e_parts in ev_cands:
            has_shared_mismatch = any(
                c_val is not None and e_val is not None and c_val != e_val
                for c_val, e_val in zip(c_parts, e_parts, strict=True)
            )
            if not has_shared_mismatch:
                return False
    return True


def _relative_tolerance(claim_q: NormalizedQuantity, evidence_q: NormalizedQuantity) -> float:
    same_source_unit = (
        claim_q.source_unit is not None and claim_q.source_unit == evidence_q.source_unit
    )
    if claim_q.kind is QuantityKind.DURATION and not same_source_unit:
        approx_calendar_units = {"month", "year"}
        if (
            claim_q.source_unit in approx_calendar_units
            or evidence_q.source_unit in approx_calendar_units
        ):
            return _RELATIVE_TOL_DURATION_CROSS_UNIT
    if claim_q.kind is QuantityKind.DATA and not same_source_unit:
        return _RELATIVE_TOL_DATA_CROSS_UNIT
    return _RELATIVE_TOL_STRICT


def _values_close(a: float, b: float, rel_tol: float) -> bool:
    if a == 0.0 and b == 0.0:
        return True
    return math.isclose(a, b, rel_tol=rel_tol, abs_tol=1e-9)


def _quantities_match(claim_q: NormalizedQuantity, evidence_q: NormalizedQuantity) -> bool:
    if claim_q.kind is QuantityKind.DATE:
        return evidence_q.kind is QuantityKind.DATE and _dates_match(claim_q, evidence_q)

    if claim_q.value is None or evidence_q.value is None:
        return False

    if claim_q.kind is QuantityKind.NUMBER:
        if evidence_q.kind not in {QuantityKind.NUMBER, QuantityKind.CURRENCY}:
            return False
        return _values_close(claim_q.value, evidence_q.value, _RELATIVE_TOL_STRICT)

    if claim_q.kind is QuantityKind.CURRENCY:
        if evidence_q.kind is not QuantityKind.CURRENCY or claim_q.unit != evidence_q.unit:
            return False
        return _values_close(claim_q.value, evidence_q.value, _RELATIVE_TOL_STRICT)

    if claim_q.kind is not evidence_q.kind:
        return False
    tol = _relative_tolerance(claim_q, evidence_q)
    return _values_close(claim_q.value, evidence_q.value, tol)


_NUMERIC_STOPWORDS: frozenset[str] = frozenset(
    {
        # English
        "at",
        "in",
        "on",
        "of",
        "to",
        "by",
        "as",
        "or",
        "an",
        "if",
        "it",
        "he",
        "we",
        "us",
        "no",
        "so",
        "up",
        "do",
        "go",
        "my",
        "the",
        "and",
        "for",
        "with",
        "from",
        "into",
        "over",
        "under",
        "that",
        "this",
        "these",
        "those",
        "was",
        "were",
        "are",
        "is",
        "be",
        "been",
        "being",
        "has",
        "have",
        "had",
        "will",
        "would",
        "can",
        "could",
        "may",
        "might",
        "should",
        "not",
        "but",
        "per",
        "about",
        "around",
        "also",
        "than",
        "then",
        "when",
        "where",
        "which",
        "while",
        "after",
        "before",
        "during",
        "within",
        "more",
        "less",
        "most",
        "such",
        "their",
        "there",
        "its",
        "his",
        "her",
        "they",
        "them",
        "she",
        "our",
        "your",
        "you",
        # Turkish
        "de",
        "da",
        "ki",
        "mi",
        "mı",
        "mu",
        "mü",
        "ne",
        "en",
        "az",
        "ve",
        "ile",
        "bir",
        "bu",
        "şu",
        "için",
        "olan",
        "olarak",
        "göre",
        "kadar",
        "daha",
        "çok",
        "tüm",
        "ise",
        "veya",
        "ama",
        "ancak",
        "fakat",
        "sonra",
        "önce",
        "üzeri",
        "üzerinde",
        "altında",
        "içinde",
        "olup",
        "bulunan",
    }
)
_CTX_TOKEN_RE = re.compile(r"[a-zçğıöşü]{2,}", re.UNICODE)
_EV_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_LOCAL_WINDOW_CHARS = 60


def _context_tokens(text: str) -> frozenset[str]:
    norm = _lower_tr_keep_len(unicodedata.normalize("NFC", text))
    return frozenset(tok for tok in _CTX_TOKEN_RE.findall(norm) if tok not in _NUMERIC_STOPWORDS)


def _sentence_bounds(text: str) -> list[tuple[int, int]]:
    bounds: list[tuple[int, int]] = []
    cursor = 0
    for match in _EV_SENT_SPLIT_RE.finditer(text):
        if match.start() > cursor:
            bounds.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(text):
        bounds.append((cursor, len(text)))
    return bounds if bounds else [(0, len(text))]


@dataclass(frozen=True, slots=True)
class _ContextualEvidenceQty:
    qty: NormalizedQuantity
    sent_tokens: frozenset[str]
    local_tokens: frozenset[str]


def _closest_conflict_evidence(
    claim_q: NormalizedQuantity,
    evidence_entries: Sequence[_ContextualEvidenceQty],
    *,
    claim_tokens: frozenset[str],
    claim_local_tokens: frozenset[str],
    multi_sentence_evidence: bool,
) -> NormalizedQuantity | None:
    if claim_q.kind is QuantityKind.DATE:
        candidates = [
            entry
            for entry in evidence_entries
            if entry.qty.kind is QuantityKind.DATE and _dates_conflict(claim_q, entry.qty)
        ]
    else:
        candidates = [entry for entry in evidence_entries if entry.qty.kind is claim_q.kind]

    if not candidates:
        return None

    # Scope conflicts lexically to avoid cross-entity false positives on unrelated numbers/dates.
    if claim_q.kind is QuantityKind.NUMBER:
        scoped: list[_ContextualEvidenceQty] = []
        for entry in candidates:
            local_ov = len(claim_local_tokens & entry.local_tokens)
            sent_ov = len(claim_tokens & entry.sent_tokens)
            if local_ov >= 1 or sent_ov >= 2 or (not multi_sentence_evidence and sent_ov >= 1):
                scoped.append(entry)
        candidates = scoped
        if not candidates:
            return None
    elif multi_sentence_evidence and claim_tokens:
        with_overlap = [
            entry
            for entry in candidates
            if (claim_local_tokens & entry.local_tokens) or (claim_tokens & entry.sent_tokens)
        ]
        if not with_overlap:
            return None
        candidates = with_overlap

    if claim_q.kind is QuantityKind.DATE:
        claim_cands = _date_candidates(claim_q)

        def _date_rank(entry: _ContextualEvidenceQty) -> tuple[int, int, int, int]:
            local_ov = len(claim_local_tokens & entry.local_tokens)
            sent_ov = len(claim_tokens & entry.sent_tokens)
            best_matches = max(
                sum(
                    1
                    for cv, ev_v in zip(c_parts, e_parts, strict=True)
                    if cv is not None and ev_v is not None and cv == ev_v
                )
                for c_parts in claim_cands
                for e_parts in _date_candidates(entry.qty)
            )
            return (-local_ov, -sent_ov, -best_matches, entry.qty.start_char)

        return min(candidates, key=_date_rank).qty

    if claim_q.value is None:
        return candidates[0].qty
    target_val = claim_q.value

    if claim_q.kind is QuantityKind.CURRENCY:

        def _curr_rank(entry: _ContextualEvidenceQty) -> tuple[int, int, int, float, int]:
            local_ov = len(claim_local_tokens & entry.local_tokens)
            sent_ov = len(claim_tokens & entry.sent_tokens)
            same_code = 0 if entry.qty.unit == claim_q.unit else 1
            dist = math.inf if entry.qty.value is None else abs(entry.qty.value - target_val)
            return (same_code, -local_ov, -sent_ov, dist, entry.qty.start_char)

        return min(candidates, key=_curr_rank).qty

    def _num_rank(entry: _ContextualEvidenceQty) -> tuple[int, int, float, int]:
        local_ov = len(claim_local_tokens & entry.local_tokens)
        sent_ov = len(claim_tokens & entry.sent_tokens)
        dist = math.inf if entry.qty.value is None else abs(entry.qty.value - target_val)
        return (-local_ov, -sent_ov, dist, entry.qty.start_char)

    return min(candidates, key=_num_rank).qty


def check_numeric_consistency(
    claim_text: str,
    evidence_texts: Sequence[str] | Sequence[EvidenceSpan] | Sequence[SourceChunk] | str,
) -> NumericSignal:
    """Compare quantitative mentions in ``claim_text`` against retrieved evidence spans."""
    claim_quantities = extract_quantities(claim_text)
    if not claim_quantities:
        return NumericSignal(has_numeric_claim=False, mismatch_detected=False)

    if isinstance(evidence_texts, str):
        raw_ev_texts: list[str] = [evidence_texts]
    else:
        raw_ev_texts = [
            item.text if isinstance(item, (EvidenceSpan, SourceChunk)) else item
            for item in evidence_texts
        ]

    evidence_entries: list[_ContextualEvidenceQty] = []
    total_ev_sentences = 0
    for ev_text in raw_ev_texts:
        ev_norm = unicodedata.normalize("NFC", ev_text)
        s_bounds = _sentence_bounds(ev_norm)
        total_ev_sentences += len(s_bounds)
        s_tokens = [(s, e, _context_tokens(ev_norm[s:e])) for s, e in s_bounds]
        for ev_q in extract_quantities(ev_norm):
            sent_start, sent_end = 0, len(ev_norm)
            sent_tok: frozenset[str] = frozenset()
            for s, e, toks in s_tokens:
                if s <= ev_q.start_char < e:
                    sent_start, sent_end = s, e
                    sent_tok = toks
                    break
            # Clamp the local window to the owning sentence so neighboring entities never bleed.
            loc_start = max(sent_start, ev_q.start_char - _LOCAL_WINDOW_CHARS)
            loc_end = min(sent_end, ev_q.end_char + _LOCAL_WINDOW_CHARS)
            evidence_entries.append(
                _ContextualEvidenceQty(
                    qty=ev_q,
                    sent_tokens=sent_tok,
                    local_tokens=_context_tokens(ev_norm[loc_start:loc_end]),
                )
            )

    claim_norm = unicodedata.normalize("NFC", claim_text)
    claim_tokens = _context_tokens(claim_norm)
    multi_sentence_evidence = total_ev_sentences > 1
    all_ev_quantities = [entry.qty for entry in evidence_entries]

    missing_values: list[str] = []
    conflicting_pairs: list[tuple[str, str]] = []

    for claim_q in claim_quantities:
        if any(_quantities_match(claim_q, ev_q) for ev_q in all_ev_quantities):
            continue

        c_loc_start = max(0, claim_q.start_char - _LOCAL_WINDOW_CHARS)
        c_loc_end = min(len(claim_norm), claim_q.end_char + _LOCAL_WINDOW_CHARS)
        c_local_tokens = _context_tokens(claim_norm[c_loc_start:c_loc_end])

        conflict_ev = _closest_conflict_evidence(
            claim_q,
            evidence_entries,
            claim_tokens=claim_tokens,
            claim_local_tokens=c_local_tokens,
            multi_sentence_evidence=multi_sentence_evidence,
        )
        if conflict_ev is not None:
            conflicting_pairs.append((claim_q.raw, conflict_ev.raw))
        else:
            missing_values.append(claim_q.raw)

    mismatch = bool(conflicting_pairs or missing_values)
    note_parts: list[str] = []
    if conflicting_pairs:
        pairs_str = ", ".join(f"{c} vs {e}" for c, e in conflicting_pairs)
        note_parts.append(f"Conflicting values: {pairs_str}")
    if missing_values:
        miss_str = ", ".join(missing_values)
        note_parts.append(f"Missing in evidence: {miss_str}")
    note = "; ".join(note_parts) if note_parts else "All quantitative claims matched evidence."

    return NumericSignal(
        has_numeric_claim=True,
        mismatch_detected=mismatch,
        missing_values=tuple(missing_values),
        conflicting_pairs=tuple(conflicting_pairs),
        note=note,
    )
