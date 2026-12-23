# VeriDiff Release Roadmap (`v0.1.0` → `v0.1.7` → `v0.2.0`)

VeriDiff follows a StrataScan-style sequential patch-versioned delivery model: every phase in the `v0.1.x` series (`v0.1.0` through `v0.1.7`) is implemented atomically, verified, documented with exact commit/test proof, and (where required) independently audited before advancing to the next patch version. The **`v0.2.0`** cycle starts only after **`v0.1.7`** is complete and publicly released.

## Active Status

- **Current version:** `v0.1.6`
- **Completed:** `v0.1.0`, `v0.1.1`, `v0.1.2`, `v0.1.3`, `v0.1.4`, `v0.1.5`, `v0.1.6`
- **Next:** `v0.1.7` (Scientific benchmark, `dev`-only calibration, 5-way ablation & public release — optional skill check before start)
- **Target completion for `v0.1` cycle:** `v0.1.7` (public GitHub release)

---

## `v0.1.x` Sequential Version Tracker

| Version | Phase | Scope | Key Deliverables | Audit Gate | Status | Commit & Proof |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`v0.1.0`** | Phase 0 | Foundation & Contracts | Repo scaffold, strict Pydantic v2 schemas, `RESERVED_TEST_SEEDS` guard, `ARCHITECTURE.md`, GitHub Actions CI | — | Done | `b51c6f8` — 22 tests, ruff/mypy green |
| **`v0.1.1`** | Phase 1 | Ingestion, Decomposition & Retrieval | `ingest.py` (text/MD/JSON/PDF), deterministic `decompose.py` (context window), `retrieve.py` (BM25 + numeric/entity boost) | — | Done | `df3b65e` — 42 tests, 92% cov, ruff/mypy green |
| **`v0.1.2`** | Phase 2 | Layer 1 Deterministic Normalizer | `layers/numeric.py` (EN/TR numbers, dates, percentages, currencies, units + risk signal) | `eval-code-auditor` | Done | `d0b8a45` — 70 tests, 93% cov (`numeric.py` 95%), `PASS WITH NOTES` |
| **`v0.1.3`** | Phase 3 | Layer 2 Local ONNX NLI | `layers/nli_onnx.py` (INT8 `DeBERTa-v3-small` EN + `mDeBERTa-v3-base` TR), local cache, `<500 MB` RSS RAM guard | `eval-code-auditor` | Done | 88 tests, 93.22% cov (`nli_onnx.py` 91%); EN INT8 `peak_rss=434.1 MB` (`strict_ram_guard=True`), `7.4 ms/pair`, deterministic `batch_size=1`, `PASS` |
| **`v0.1.4`** | Phase 4 | Decision Engine, Layer 3 & SDK | `engine.py`, optional `layers/llm_judge.py` (OFF by default), calibrated `tau_low`/`tau_high` gate, `verify()` SDK | `eval-code-auditor` | Done | 104 tests, 93.73% cov (`llm_judge.py` 95%, `engine.py` 93%); live `verify()` `411.9 ms`, `peak_rss=443.1 MB`, `$0.0000`; `PASS` (after P1 `numeric_note` PII fix) |
| **`v0.1.5`** | Phase 5 | Local SQLite `@trace`, PII & CLI | `store.py` (`.veridiff/traces.db`), `trace.py` (`--redact-pii`), `eval.py`, `cli.py` (`verify`, `eval run`, `eval diff`, CI exit-code gate) | `eval-code-auditor` | Done | 118 tests, 92.76% cov (`store.py` 96%, `eval.py` 90%, `cli.py` 89%, `trace.py` 86%); live CLI `eval diff` exit code `1`, `peak_rss=429.3–457.8 MB`; `PASS` |
| **`v0.1.6`** | Phase 6 | FastAPI & Split-Pane Web UI/UX | `server.py` + `static/` (`veridiff ui`, Scroll-to-Evidence, Decision Card, 3 demos, visual `Eval Diff`, Dark/Light, `j`/`k`, JSON/MD export) | `eval-code-auditor` | Done | 126 tests, 92.28% cov (`server.py` 87%, `store.py` 97%, `cli.py` 89%); live browser verified (`Peak RSS=434–456 MB`, 0 JS/CSP/network errors); `PASS` (after P1 `NaN` `allow_inf_nan=False` fix) |
| **`v0.1.7`** | Phase 7 | Scientific Benchmark & Release | `RAGTruth` / `HaluEval` / 25–30 TR field benchmark, `dev`-only calibration, held-out 5-way ablation, failure taxonomy, public release & `v0.1.7` tag | `eval-code-auditor` | Next | — |

---

## Per-Version Completion Protocol

Every `v0.1.N` release follows the exact same strict exit gate:

1. **Atomic Scope:** Implement only the deliverables assigned to the active version; defer later versions and `v0.2.x` items.
2. **Version Sync:** Keep `pyproject.toml`, `src/veridiff/__init__.py`, and `tests/test_schemas.py` aligned to `0.1.N`.
3. **Quality Gates (all green, strict offline):**
   ```bash
   ruff check .
   ruff format --check .
   mypy src tests
   HF_HUB_OFFLINE=1 pytest -v --cov=veridiff --cov-report=term-missing --cov-fail-under=85
   ```
4. **Mandatory Per-Phase Review & Status Check:** After **every** version (`v0.1.4`–`v0.1.7` and every `v0.2.x` release), run a read-only `eval-code-auditor` review + full status check (including live smoke test when applicable) and resolve blocking/high findings **before** advancing to the next version.
5. **Tracker Sync:** Update `ROADMAP.md` with test count, coverage percentage, hardware/benchmark proof, and audit verdict, and keep `README.md` and `ARCHITECTURE.md` status tables aligned.
6. **Conventional Commit:** Commit with `feat(v0.1.N): ...` (or matching Conventional Commit type) before advancing to `v0.1.(N+1)`.

---

## Live Findings Queued for `v0.1.7` (`dev`-Split Calibration & Ablation)

During live `v0.1.6` browser smoke testing against `Xenova/nli-deberta-v3-small` INT8, four concrete retrieval/NLI sensitivities were observed and intentionally deferred (no ad-hoc tuning before `v0.1.7` `dev` split):

1. **Heading-only Markdown stubs:** `ingest_markdown` emits `# Title` chunks with no body text, which can draw spurious high-contradiction NLI scores (`con=0.927` at `bm25=0.38`).
2. **Unconditional `context_prefix` in BM25:** `engine.py` injects `context_prefix` into BM25 retrieval even when `_needs_context(claim)` is `False`, pulling neighboring unrelated chunks into `evidence_spans`.
3. **No BM25 relevance floor before `_has_conflicting_spans`:** Single-token overlap (e.g., `"a"`, homonym `"runs"`) lets low-relevance distractors (`bm25=0.19`) trigger `con=0.9999` and veto `ent=0.9902` on the true match (`bm25=13.94`).
4. **SNLI/MNLI 3-sentence premise dilution:** Verbatim sentences scoring `ent=0.996` alone dropped to `ent=0.0003, neu=0.998` inside a 3-sentence chunk, motivating sentence-level premise scoring comparison on `dev`.

---

## Queued `v0.2.x` Backlog (Starts After `v0.1.7`)

Once `v0.1.7` is tagged and published, development shifts to `v0.2.x` in the same sequential style:

| Version | Scope | Summary |
| :--- | :--- | :--- |
| **`v0.2.0`** | Post-`v0.1` Audit & Hardening | Ruthless external-style audit and P0/P1 fixes across security, calibration, privacy boundaries, and edge cases (incl. `v0.1.2` P3 notes: lowercase `b`/`t` plain-number suffixes, invalid named dates like `31 Feb 2026`, NFD offset note; and `v0.1.6` deferred P2/P3 notes: loopback `Origin`/`Host` guard, async non-PDF upload decode, pre-parse JSON body cap, SQLite `?mode=ro` read-only opens + sidecar `0o600` tightening on reopen, IPv6 `::1` URL brackets, Markdown `\n` table cell escaping, strict XOR `ExportMarkdownRequest`, `MemoryError -> 507` & `_ScorerPool` switch tests) |
| **`v0.2.1`** | Advanced Document Parsing | Scanned PDF OCR support and complex table extraction |
| **`v0.2.2`** | Hybrid Retrieval & Decomposition | ONNX dense-embedding hybrid retrieval (`retrieval_mode="hybrid"`) and optional LLM claim decomposition (`decompose_mode="llm"`) |
| **`v0.2.3`** | Harder Reasoning & TR Expansion | Multi-hop and cross-sentence coreference handling plus an expanded Turkish field evaluation set |
| **`v0.2.4`** | Packaging & Bilingual Docs | Clean-venv wheel smoke test in CI, comprehensive `USER_GUIDE.md` & `USER_GUIDE.tr.md`, and `v0.2.4` tag |
