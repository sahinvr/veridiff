"""Deterministic, zero-latency claim decomposition with block-scoped context windows."""

from __future__ import annotations

import re
import unicodedata

from veridiff.schemas import ExtractedClaim

_LIST_MARKER_RE = re.compile(r"^[ \t]*(?:[-*•]|\d+[.)])[ \t]+")
_PUNCT_RUN_RE = re.compile(r"[.!?]+")
_WORD_RE = re.compile(r"[0-9A-Za-zÇĞİÖŞÜçğıöşü]+", re.UNICODE)
_OPENING_QUOTES = frozenset({'"', "'", "\u201c", "\u2018", "("})
_TR_LOWER_MAP = str.maketrans("ÇĞİÖŞÜ", "çğıöşü")

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        # English
        "dr",
        "mr",
        "mrs",
        "ms",
        "prof",
        "sr",
        "jr",
        "inc",
        "ltd",
        "corp",
        "co",
        "vs",
        "etc",
        "fig",
        "no",
        "vol",
        "st",
        "jan",
        "feb",
        "mar",
        "apr",
        "jun",
        "jul",
        "aug",
        "sep",
        "sept",
        "oct",
        "nov",
        "dec",
        "e.g",
        "i.e",
        "a.m",
        "p.m",
        "u.s",
        "u.k",
        # Turkish
        "doç",
        "yrd",
        "av",
        "vb",
        "ör",
        "bkz",
        "yy",
        "sf",
        "md",
        "aş",
        "a.ş",
        "t.c",
        "sn",
        "sy",
        "tel",
        "cad",
        "sok",
        "mah",
        "apt",
    }
)

_CONTRASTIVE_CLAUSE_RE = re.compile(
    r";|,\s+(?:whereas|while|however,|although|but|ancak|fakat|oysa|buna karş[ıi]n|buna rağmen)\s+",
)


def _lower_tr(text: str) -> str:
    """Lowercase text with NFC + Turkish ``İ -> i`` handling."""
    nfc = unicodedata.normalize("NFC", text)
    return nfc.translate(_TR_LOWER_MAP).lower().replace("\u0307", "")


def _nfc_lower_with_orig_map(snippet: str) -> tuple[str, list[int]]:
    """Return Turkish-lowercased NFC text plus a map from NFC char index -> original index.

    Handles macOS NFD combining sequences (e.g. ``s\\u0327`` -> ``ş``, ``I\\u0307`` -> ``i``)
    so regex offsets on the normalized string map back exactly to the original string.
    """
    nfc_chars: list[str] = []
    orig_indices: list[int] = []
    idx = 0
    length = len(snippet)

    while idx < length:
        end = idx + 1
        while end < length and unicodedata.combining(snippet[end]):
            end += 1
        cluster = unicodedata.normalize("NFC", snippet[idx:end])
        lowered = cluster.translate(_TR_LOWER_MAP).lower().replace("\u0307", "")
        for ch in lowered:
            nfc_chars.append(ch)
            orig_indices.append(idx)
        idx = end

    orig_indices.append(length)
    return "".join(nfc_chars), orig_indices


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    if start >= end:
        return None
    return start, end


def _split_blocks(text: str) -> list[tuple[int, int]]:
    """Split text into paragraph and bullet/numbered list blocks with exact offsets."""
    blocks: list[tuple[int, int]] = []
    block_start: int | None = None
    block_end: int | None = None
    pos = 0

    for line in text.splitlines(keepends=True):
        line_len = len(line)
        line_end_no_nl = pos + len(line.rstrip("\r\n"))

        if not text[pos:line_end_no_nl].strip():
            if block_start is not None and block_end is not None:
                trimmed = _trim_span(text, block_start, block_end)
                if trimmed is not None:
                    blocks.append(trimmed)
                block_start, block_end = None, None
            pos += line_len
            continue

        marker_match = _LIST_MARKER_RE.match(text[pos:line_end_no_nl])
        if marker_match is not None:
            if block_start is not None and block_end is not None:
                trimmed = _trim_span(text, block_start, block_end)
                if trimmed is not None:
                    blocks.append(trimmed)
            block_start = pos + marker_match.end()
            block_end = line_end_no_nl
        else:
            if block_start is None:
                block_start = pos
            block_end = line_end_no_nl

        pos += line_len

    if block_start is not None and block_end is not None:
        trimmed = _trim_span(text, block_start, block_end)
        if trimmed is not None:
            blocks.append(trimmed)

    return blocks


def _token_bounds_around(
    text: str, block_start: int, block_end: int, index: int
) -> tuple[int, int]:
    left = index
    while left > block_start and not text[left - 1].isspace():
        left -= 1
    right = index
    while right < block_end and not text[right].isspace():
        right += 1
    return left, right


def _is_protected_period(text: str, block_start: int, block_end: int, dot_start: int) -> bool:
    tok_start, tok_end = _token_bounds_around(text, block_start, block_end, dot_start)
    surrounding_token = text[tok_start:tok_end]

    is_url_or_email = (
        "://" in surrounding_token
        or surrounding_token.lower().startswith("www.")
        or "@" in surrounding_token
    )
    if is_url_or_email:
        # Protect only internal periods; allow a trailing period to end the sentence.
        core_end = tok_end
        while core_end > tok_start and text[core_end - 1] in "\"'\u201d\u2019)]":
            core_end -= 1
        if dot_start < core_end - 1:
            return True

    before_raw = text[tok_start:dot_start].lstrip("\"'\u201c\u2018([")
    before_norm = _lower_tr(before_raw)
    if not before_norm:
        return True

    if before_norm in _ABBREVIATIONS:
        return True

    # Protect single-letter initials such as "J. Smith".
    if len(before_norm) == 1 and before_norm.isalpha():
        return True

    # Protect dotted suffixes such as "(e.g." or "U.S." inside a token.
    dotted_suffixes = ("e.g", "i.e", "a.m", "p.m", "u.s", "u.k", "a.ş", "t.c")
    return any(before_norm.endswith(f".{abbr}") for abbr in dotted_suffixes)


def _split_sentences(text: str, block_start: int, block_end: int) -> list[tuple[int, int]]:
    sentences: list[tuple[int, int]] = []
    sent_start = block_start

    for match in _PUNCT_RUN_RE.finditer(text, block_start, block_end):
        punct = match.group(0)
        punct_start = match.start()
        punct_end = match.end()

        if punct_end >= block_end:
            continue
        if not text[punct_end].isspace():
            continue

        ws_end = punct_end
        while ws_end < block_end and text[ws_end].isspace():
            ws_end += 1
        if ws_end >= block_end:
            continue

        next_char = text[ws_end]
        is_sentence_starter = (
            next_char.isupper() or next_char.isdigit() or next_char in _OPENING_QUOTES
        )
        if not is_sentence_starter:
            continue

        if punct == "." and _is_protected_period(text, block_start, block_end, punct_start):
            continue

        trimmed = _trim_span(text, sent_start, punct_end)
        if trimmed is not None:
            sentences.append(trimmed)
        sent_start = ws_end

    trimmed = _trim_span(text, sent_start, block_end)
    if trimmed is not None:
        sentences.append(trimmed)

    return sentences


def _is_inside_quotes_or_parens(text: str, start: int, target: int) -> bool:
    paren_depth = 0
    in_double_quote = False
    in_curly_quote = False

    for ch in text[start:target]:
        if ch == "(":
            paren_depth += 1
        elif ch == ")" and paren_depth > 0:
            paren_depth -= 1
        elif ch == '"':
            in_double_quote = not in_double_quote
        elif ch == "\u201c":
            in_curly_quote = True
        elif ch == "\u201d":
            in_curly_quote = False

    return paren_depth > 0 or in_double_quote or in_curly_quote


def _has_enough_content(text: str, start: int, end: int, min_claim_chars: int) -> bool:
    snippet = unicodedata.normalize("NFC", text[start:end])
    return len(text[start:end]) >= min_claim_chars and len(_WORD_RE.findall(snippet)) >= 3


def _split_clauses(
    text: str,
    sent_start: int,
    sent_end: int,
    *,
    min_claim_chars: int,
) -> list[tuple[int, int]]:
    sentence_slice = text[sent_start:sent_end]
    norm_slice, orig_map = _nfc_lower_with_orig_map(sentence_slice)
    clauses: list[tuple[int, int]] = []
    cursor = sent_start

    for match in _CONTRASTIVE_CLAUSE_RE.finditer(norm_slice):
        match_start = sent_start + orig_map[match.start()]
        match_end = sent_start + orig_map[match.end()]
        if _is_inside_quotes_or_parens(text, sent_start, match_start):
            continue

        left_trimmed = _trim_span(text, cursor, match_start)
        right_trimmed = _trim_span(text, match_end, sent_end)
        if left_trimmed is None or right_trimmed is None:
            continue

        if _has_enough_content(text, left_trimmed[0], left_trimmed[1], min_claim_chars) and (
            _has_enough_content(text, right_trimmed[0], right_trimmed[1], min_claim_chars)
        ):
            clauses.append(left_trimmed)
            cursor = right_trimmed[0]

    final_trimmed = _trim_span(text, cursor, sent_end)
    if final_trimmed is not None:
        clauses.append(final_trimmed)

    return clauses if clauses else [(sent_start, sent_end)]


def decompose_claims(
    text: str,
    *,
    include_context: bool = True,
    split_clauses: bool = True,
    min_claim_chars: int = 5,
) -> tuple[ExtractedClaim, ...]:
    """Deterministically decompose text into claims with exact offsets and block-scoped context."""
    if min_claim_chars < 1:
        raise ValueError(f"min_claim_chars must be >= 1, got {min_claim_chars}.")
    if not text.strip():
        return ()

    blocks = _split_blocks(text)
    claims: list[ExtractedClaim] = []
    sentence_index = 0
    claim_counter = 0

    for block_start, block_end in blocks:
        # Reset context at each paragraph or bullet boundary so unrelated items never bleed.
        prev_sentence_text: str | None = None
        for sent_start, sent_end in _split_sentences(text, block_start, block_end):
            full_sentence = text[sent_start:sent_end]
            if len(full_sentence) < min_claim_chars:
                continue

            clause_spans = (
                _split_clauses(text, sent_start, sent_end, min_claim_chars=min_claim_chars)
                if split_clauses
                else [(sent_start, sent_end)]
            )
            kept_clauses = [
                (c_start, c_end)
                for c_start, c_end in clause_spans
                if (c_end - c_start) >= min_claim_chars
            ]
            if not kept_clauses:
                continue

            first_clause_text = text[kept_clauses[0][0] : kept_clauses[0][1]]
            for clause_idx, (c_start, c_end) in enumerate(kept_clauses):
                context_prefix: str | None = None
                if include_context:
                    context_prefix = first_clause_text if clause_idx > 0 else prev_sentence_text

                claim_counter += 1
                claims.append(
                    ExtractedClaim(
                        claim_id=f"c{claim_counter}",
                        text=text[c_start:c_end],
                        context_prefix=context_prefix,
                        start_char=c_start,
                        end_char=c_end,
                        sentence_index=sentence_index,
                    )
                )

            prev_sentence_text = full_sentence
            sentence_index += 1

    if not claims:
        # Preserve ultra-short QA answers (e.g. "1987", "HDFC", "yes") without dropping them.
        trimmed_all = _trim_span(text, 0, len(text))
        if trimmed_all is not None:
            slice_text = text[trimmed_all[0] : trimmed_all[1]]
            if any(ch.isalnum() for ch in slice_text):
                claims.append(
                    ExtractedClaim(
                        claim_id="c1",
                        text=slice_text,
                        context_prefix=None,
                        start_char=trimmed_all[0],
                        end_char=trimmed_all[1],
                        sentence_index=0,
                    )
                )

    return tuple(claims)
