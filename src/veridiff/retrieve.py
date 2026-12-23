"""Pure-Python BM25 evidence retriever with numeric and entity boosts."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter
from collections.abc import Sequence

from veridiff.layers.numeric import QuantityKind, extract_quantities
from veridiff.schemas import EvidenceSpan, ExtractedClaim, SourceChunk

_TOKEN_RE = re.compile(r"[0-9a-zçğıöşü]+", re.UNICODE)
_ENTITY_RE = re.compile(
    r"\b(?:"
    r"[A-ZÇĞİÖŞÜ][A-ZÇĞİÖŞÜ0-9]{1,}"
    r"|"
    r"[A-ZÇĞİÖŞÜ][a-zçğıöşü0-9]+(?:[A-ZÇĞİÖŞÜ][a-zçğıöşü0-9]*)*"
    r")\b",
    re.UNICODE,
)

_ENTITY_STOPWORDS: frozenset[str] = frozenset(
    {
        # English
        "the",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "they",
        "their",
        "he",
        "she",
        "we",
        "our",
        "you",
        "your",
        "there",
        "here",
        "in",
        "on",
        "at",
        "for",
        "from",
        "with",
        "and",
        "but",
        "or",
        "if",
        "when",
        "while",
        "after",
        "before",
        "however",
        "therefore",
        "also",
        "all",
        "some",
        "no",
        "yes",
        # Turkish
        "bu",
        "şu",
        "bir",
        "ve",
        "ile",
        "ancak",
        "fakat",
        "için",
        "her",
        "tüm",
        "bazı",
        "hiç",
        "çok",
        "daha",
        "ise",
        "olarak",
        "olan",
        "göre",
    }
)

_CONTEXT_WEIGHT = 0.4
_COMPETING_NUMERIC_FACTOR = 0.25


def _normalize_text(text: str) -> str:
    """Normalize to NFC and lowercase safely for Turkish dotted capital I (``İ``)."""
    return unicodedata.normalize("NFC", text).replace("İ", "i").lower().replace("\u0307", "")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(_normalize_text(text))


def _canonical_numeric_keys(text: str) -> frozenset[str]:
    """Extract canonical numeric and date keys aligned with Layer 1 normalization."""
    keys: set[str] = set()
    for q in extract_quantities(text):
        if q.kind is QuantityKind.DATE and q.date_parts is not None:
            y, m, d = q.date_parts
            keys.add(f"DATE:{y}:{m}:{d}")
            if q.alt_date_parts is not None:
                ay, am, ad = q.alt_date_parts
                keys.add(f"DATE:{ay}:{am}:{ad}")
            if y is not None:
                keys.add(f"YEAR:{y}")
        elif q.value is not None:
            # Round to 4 significant decimal digits so equivalent unit/magnitude forms match.
            rounded = f"{q.value:.4g}"
            keys.add(f"VAL:{rounded}")
    return frozenset(keys)


def _extract_entity_tokens(text: str) -> frozenset[str]:
    nfc = unicodedata.normalize("NFC", text)
    entities: set[str] = set()
    for match in _ENTITY_RE.finditer(nfc):
        norm = _normalize_text(match.group(0))
        if len(norm) >= 2 and norm not in _ENTITY_STOPWORDS:
            entities.add(norm)
    return frozenset(entities)


class _IndexedChunk:
    __slots__ = ("chunk", "length", "norm_tokens", "numeric_tokens", "term_counts")

    def __init__(self, chunk: SourceChunk) -> None:
        tokens = _tokenize(chunk.text)
        self.chunk = chunk
        self.term_counts: Counter[str] = Counter(tokens)
        self.length = len(tokens)
        self.norm_tokens = frozenset(self.term_counts.keys())
        self.numeric_tokens = _canonical_numeric_keys(chunk.text)


class BM25Retriever:
    """Okapi BM25 retriever with Turkish-safe tokenization and numeric/entity boosts."""

    def __init__(
        self,
        chunks: Sequence[SourceChunk],
        *,
        k1: float = 1.5,
        b: float = 0.75,
        numeric_boost: float = 1.5,
        entity_boost: float = 0.75,
    ) -> None:
        if k1 < 0.0:
            raise ValueError(f"k1 must be >= 0.0, got {k1}.")
        if not 0.0 <= b <= 1.0:
            raise ValueError(f"b must be between 0.0 and 1.0, got {b}.")
        if numeric_boost < 0.0:
            raise ValueError(f"numeric_boost must be >= 0.0, got {numeric_boost}.")
        if entity_boost < 0.0:
            raise ValueError(f"entity_boost must be >= 0.0, got {entity_boost}.")

        self._k1 = k1
        self._b = b
        self._numeric_boost = numeric_boost
        self._entity_boost = entity_boost
        self._docs: tuple[_IndexedChunk, ...] = tuple(_IndexedChunk(c) for c in chunks)

        n_docs = len(self._docs)
        if n_docs == 0:
            self._avgdl = 0.0
            self._idf: dict[str, float] = {}
            return

        self._avgdl = sum(doc.length for doc in self._docs) / n_docs
        doc_freq: Counter[str] = Counter()
        for doc in self._docs:
            doc_freq.update(doc.norm_tokens)

        # Non-negative Lucene-style BM25 IDF so single-chunk corpora still score positively.
        self._idf = {
            term: math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5)) for term, df in doc_freq.items()
        }

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 3,
        context_prefix: str | None = None,
        min_score: float = 0.0,
    ) -> tuple[EvidenceSpan, ...]:
        """Return up to ``top_k`` source chunks ranked by BM25 plus numeric and entity boosts."""
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        if not self._docs or not query.strip():
            return ()

        term_weights: dict[str, float] = {}
        if context_prefix:
            for token in _tokenize(context_prefix):
                term_weights[token] = _CONTEXT_WEIGHT
        for token in _tokenize(query):
            term_weights[token] = 1.0

        query_nums = _canonical_numeric_keys(query)
        entity_source = f"{context_prefix} {query}" if context_prefix else query
        query_entities = _extract_entity_tokens(entity_source)

        scored: list[tuple[float, int, SourceChunk]] = []
        avgdl = self._avgdl if self._avgdl > 0.0 else 1.0

        for idx, doc in enumerate(self._docs):
            bm25_score = 0.0
            for term, weight in term_weights.items():
                tf = doc.term_counts.get(term, 0)
                if tf == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = tf + self._k1 * (1.0 - self._b + self._b * (doc.length / avgdl))
                bm25_score += weight * idf * (tf * (self._k1 + 1.0)) / denom

            num_boost = 0.0
            exact_num_overlap = query_nums & doc.numeric_tokens if query_nums else frozenset()
            if exact_num_overlap:
                num_boost = self._numeric_boost * (len(exact_num_overlap) / len(query_nums))
            elif query_nums and doc.numeric_tokens and bm25_score > 0.0:
                # Preserve retrieval of competing numbers so contradicted claims find their source.
                num_boost = _COMPETING_NUMERIC_FACTOR * self._numeric_boost

            ent_boost = 0.0
            entity_overlap = query_entities & doc.norm_tokens if query_entities else frozenset()
            if entity_overlap:
                ent_boost = self._entity_boost * (len(entity_overlap) / len(query_entities))

            total_score = bm25_score + num_boost + ent_boost
            if total_score > min_score:
                scored.append((total_score, idx, doc.chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return tuple(
            EvidenceSpan(
                source_id=chunk.source_id,
                text=chunk.text,
                start_char=chunk.start_char,
                end_char=chunk.end_char,
                page_num=chunk.page_num,
                retrieval_score=round(score, 6),
                chunk_id=chunk.chunk_id,
                section=chunk.section,
            )
            for score, _, chunk in scored[:top_k]
        )


def retrieve_evidence(
    claims: Sequence[ExtractedClaim],
    chunks: Sequence[SourceChunk],
    *,
    top_k: int = 3,
) -> dict[str, tuple[EvidenceSpan, ...]]:
    """Retrieve top-k evidence spans for every claim using its context prefix."""
    retriever = BM25Retriever(chunks)
    return {
        claim.claim_id: retriever.retrieve(
            claim.text,
            top_k=top_k,
            context_prefix=claim.context_prefix,
        )
        for claim in claims
    }
