# VeriDiff Release Roadmap (`v0.1.0` → `v0.2.0`)

VeriDiff follows a StrataScan-style versioned sequential delivery model: every phase in `v0.1.0` (`v0.1 / Phase 0` through `v0.1 / Phase 7`) is completed, verified, documented with exact commit/test proof, and (where required) independently audited before moving to the next phase. The **`v0.2.0`** cycle starts only after **`v0.1.0`** is tagged and released.

## Active Status

- **Release line:** `v0.1.0-dev`
- **Completed:** `v0.1 / Phase 0`, `v0.1 / Phase 1`, `v0.1 / Phase 2`
- **Next:** `v0.1 / Phase 3`
- **Target tag for cycle completion:** `v0.1.0` (public GitHub release)

---

## `v0.1.0` Sequential Phase Tracker

| Phase | Scope | Key Deliverables | Audit Gate | Status | Commit & Proof |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`v0.1 / Phase 0`** | Foundation & Contracts | Repo scaffold, strict Pydantic v2 schemas, `RESERVED_TEST_SEEDS` guard, `ARCHITECTURE.md`, GitHub Actions CI | — | Done | `b51c6f8` — 22 tests, ruff/mypy green |
| **`v0.1 / Phase 1`** | Ingestion, Decomposition & Retrieval | `ingest.py` (text/MD/JSON/PDF), deterministic `decompose.py` (context window), `retrieve.py` (BM25 + numeric/entity boost) | — | Done | `df3b65e` — 42 tests, 92% cov, ruff/mypy green |
| **`v0.1 / Phase 2`** | Layer 1 Deterministic Normalizer | `layers/numeric.py` (EN/TR numbers, dates, percentages, currencies, units + risk signal) | `eval-code-auditor` | Done | 70 tests, 93% cov (`numeric.py` 95%), `PASS WITH NOTES` |
| **`v0.1 / Phase 3`** | Layer 2 Local ONNX NLI | `layers/nli_onnx.py` (INT8 `DeBERTa-v3-small` EN + `mDeBERTa-v3-base` TR), local cache, `<500 MB` RSS RAM guard | — | Next | — |
| **`v0.1 / Phase 4`** | Decision Engine, Layer 3 & SDK | `engine.py`, optional `layers/llm_judge.py` (OFF by default), calibrated `tau_low`/`tau_high` gate, `verify()` SDK | `eval-code-auditor` | Pending | — |
| **`v0.1 / Phase 5`** | Local SQLite `@trace`, PII & CLI | `store.py` (`.veridiff/traces.db`), `trace.py` (`--redact-pii`), `eval.py`, `cli.py` (`verify`, `eval run`, `eval diff`, CI exit-code gate) | `eval-code-auditor` | Pending | — |
| **`v0.1 / Phase 6`** | FastAPI & Split-Pane Web UI/UX | `server.py` + `static/` (`veridiff ui`, Scroll-to-Evidence, Decision Card, 3 demos, visual `Eval Diff`, Dark/Light, `j`/`k`, JSON/MD export) | — | Pending | — |
| **`v0.1 / Phase 7`** | Scientific Benchmark & Release | `RAGTruth` / `HaluEval` / 25–30 TR field benchmark, `dev`-only calibration, held-out 5-way ablation, failure taxonomy, public release & `v0.1.0` tag | `eval-code-auditor` | Pending | — |

---

## Per-Phase Completion Protocol

Every `v0.1 / Phase N` follows the exact same strict exit gate:

1. **Atomic Scope:** Implement only the deliverables assigned to the active phase; defer later phases and `v0.2.0` items.
2. **Quality Gates (all green):**
   ```bash
   ruff check .
   ruff format --check .
   mypy src tests
   pytest -v --cov=veridiff --cov-report=term-missing
   ```
3. **Independent Audit:** On gated phases (`Phase 2`, `Phase 4`, `Phase 5`, `Phase 7`), run the read-only `eval-code-auditor` check and resolve any blocking findings.
4. **Tracker Sync:** Update `ROADMAP.md` with the test count, coverage percentage, audit verdict, and commit reference, and keep `README.md` and `ARCHITECTURE.md` status tables aligned.
5. **Conventional Commit:** Commit with `feat(v0.1/phase-N): ...` (or matching Conventional Commit type) before advancing to `Phase N+1`.

---

## Queued `v0.2.0` Backlog (Starts After `v0.1.0` Tag)

Once `v0.1.0` is tagged and published, development shifts to `v0.2.0` in the same sequential style:

| Phase | Scope | Summary |
| :--- | :--- | :--- |
| **`v0.2 / Phase 1`** | Post-`v0.1.0` Audit & Hardening | Ruthless external-style audit and P0/P1 fixes across security, calibration, privacy boundaries, and edge cases (incl. Phase 2 P3 notes: lowercase `b`/`t` plain-number suffixes, invalid named dates like `31 Feb 2026`, NFD offset note) |
| **`v0.2 / Phase 2`** | Advanced Document Parsing | Scanned PDF OCR support and complex table extraction |
| **`v0.2 / Phase 3`** | Hybrid Retrieval & Decomposition | ONNX dense-embedding hybrid retrieval (`retrieval_mode="hybrid"`) and optional LLM claim decomposition (`decompose_mode="llm"`) |
| **`v0.2 / Phase 4`** | Harder Reasoning & TR Expansion | Multi-hop and cross-sentence coreference handling plus an expanded Turkish field evaluation set |
| **`v0.2 / Phase 5`** | Packaging & Bilingual Docs | Clean-venv wheel smoke test in CI, comprehensive `USER_GUIDE.md` & `USER_GUIDE.tr.md`, and `v0.2.0` tag |
