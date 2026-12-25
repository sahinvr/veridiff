# VeriDiff Release Roadmap (`v0.1.0` → `v0.1.12` → `v0.2.0`)

VeriDiff follows a sequential patch-versioned delivery model: every phase in the `v0.1.x` series (`v0.1.0` through `v0.1.12`) is implemented atomically, verified, documented with exact commit/test proof, and (where required) independently audited before advancing to the next patch version. The **`v0.2.0`** cycle starts after **`v0.1.12`**.

## Active Status

- **Current version:** `v0.1.12`
- **Completed:** `v0.1.0`–`v0.1.12`
- **Next:** `v0.2.0` (Optional post-`v0.1` enhancements)
- **Target completion for `v0.1` cycle:** `v0.1.12` (public presentation & release-asset polish)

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
| **`v0.1.6`** | Phase 6 | FastAPI & Split-Pane Web UI/UX | `server.py` + `static/` (`veridiff ui`, Scroll-to-Evidence, Decision Card, 3 demos, visual `Eval Diff`, Dark/Light, `j`/`k`, JSON/MD export) | `eval-code-auditor` | Done | `82a6234` — 126 tests, 92.28% cov; live browser verified (`Peak RSS=434–456 MB`, 0 JS/CSP/network errors); CI `✓`; `PASS` |
| **`v0.1.7`** | Phase 7 | Scientific Benchmark & Release | `RAGTruth` / `HaluEval` / 28-case TR field benchmark, `dev`-only calibration, held-out 5-way ablation, failure taxonomy, `dev`-validated `ingest`/`engine` refinements | `eval-code-auditor` | Done | `343d004` — 133 tests, 92.31% cov, `mypy --strict` across 37 files; `RAGTruth test` `local_hybrid` Resp MF1 `0.643` / AUROC `0.674`; `HaluEval` MF1 `0.729` / AUROC `0.739`; EN standalone RSS `454.1 MB` (`<500 MB`); `PASS WITH NOTES` |
| **`v0.1.8`** | Phase 7b | Pre-Release Hardening Patch | Security `Origin` guard & pre-parse `413` cap, XOR `ExportMarkdownRequest`, async text upload decode, SQLite `?mode=ro` + sidecar `0o600` on reopen, short-QA claim preservation, strict `ingest_markdown` wrapper check, IPv6 URL brackets, Markdown `\n` escaping, benchmark harness & CI `mypy` alignment | `eval-code-auditor` | Done | `56170a4` — 141 tests, 92.79% cov (`server.py` 91%, `store.py` 96%, `decompose.py` 94%); no-`pyarrow` CI check OK; `PASS WITH NOTES` |
| **`v0.1.9`** | Phase 7c | Calibration, Accuracy & Showcase | `en_accurate` (`Xenova/deberta-v3-base-tasksource-nli`, `onnx/model_quantized.onnx`), context-scoped `numeric.py`, `T=2.5` EN temperature scaling, disjoint `tr_dev_12.jsonl` TR calibration (`tau=0.10/0.35`), `README.md` UI screenshots, clean-venv wheel smoke test | `eval-code-auditor` | Done | `52a50c8` — 145 tests, 93.02% cov (`numeric.py` 96%, `nli_onnx.py` 92%, `schemas.py` 99%, `server.py` 91%); wheel OK (`veridiff-0.1.9-py3-none-any.whl`, `90,446 B`); no-`pyarrow` CI OK; `PASS WITH NOTES` |
| **`v0.1.10`** | Phase 7d | Live L3 Pareto & Gate Calibration | Live `gemini-2.5-flash` Layer 3 Pareto (`tr_field_28` + `halueval_test`, `194` cached calls, `thinkingBudget=0`, `429`/`503` retry backoff), re-calibrated `en` `tau=0.35/0.50 @ T=2.5`, `VerificationConfig` auto-profile defaults, typed `for_profile`, `app.js` offline guard, removed unused `EN_MNLI_FEVER_ANLI_SPEC`, refreshed `v0.1.10` UI screenshots | `eval-code-auditor` | Done | `c1315b3` — 146 tests, 92.83% cov (`llm_judge.py` 93%, `schemas.py` 98%, `nli_onnx.py` 92%, `numeric.py` 96%); wheel OK (`veridiff-0.1.10-py3-none-any.whl`, `92,467 B`); no-`pyarrow` CI OK; `PASS WITH NOTES` (0 P1 / 0 P2) |
| **`v0.1.11`** | Phase 7e | Public Release & CI Wheel Gate | `eval diff` `expected_verdict` & `shared_ids` delta fixes, `EvalGateConfig` finite/non-bool bounds, `LlmJudgeConfig` strict `int` validation, `app.js` EN offline cache check, projected-cost footnote helper, expanded offline/concurrency tests, CI clean-venv wheel smoke test, public repo launch | `eval-code-auditor` | Done | `be565f5` — 152 tests, 93.11% cov (`eval.py` 93%, `llm_judge.py` 94%); wheel OK (`veridiff-0.1.11-py3-none-any.whl`, `93,608 B`); `NO_PYARROW_IMPORT_OK`; CI 3.11/3.12 green; `PASS WITH NOTES` (0 P1) |
| **`v0.1.12`** | Phase 7f | Public Presentation & Release Asset Polish | `git clone` & first-run `Quickstart` fix, `3 - Alpha` classifier, English EN demo titles, refreshed `v0.1.12` UI screenshots, internal jargon cleanup across docs, `v0.1.10` report `*` footnote, streamlined `README.md`, and `.whl`/`.tar.gz` release assets | `eval-code-auditor` | Done | 152 tests, 93.11% cov; `veridiff-0.1.12-py3-none-any.whl` (`91K`) & `.tar.gz` (`470K`); `CLEAN_VENV_OK: 0.1.12`; `NO_INTERNAL_JARGON`; `PASS WITH NOTES` (0 P1 / 0 P2) |

---

## Per-Version Completion Protocol

Every `v0.1.N` release follows the exact same strict exit gate:

1. **Atomic Scope:** Implement only the deliverables assigned to the active version; defer later versions and `v0.2.x` items.
2. **Version Sync:** Keep `pyproject.toml`, `src/veridiff/__init__.py`, `src/veridiff/static/index.html`, and `tests/test_schemas.py` aligned to `0.1.N`.
3. **Quality Gates (all green, strict offline):**
   ```bash
   ruff check .
   ruff format --check .
   mypy src tests benchmarks
   HF_HUB_OFFLINE=1 pytest -v --cov=veridiff --cov-report=term-missing --cov-fail-under=85
   ```
4. **Mandatory Per-Phase Review & Status Check:** After **every** version (`v0.1.4`–`v0.1.7` and every `v0.2.x` release), run a read-only `eval-code-auditor` review + full status check (including live smoke test when applicable) and resolve blocking/high findings **before** advancing to the next version.
5. **Tracker Sync:** Update `ROADMAP.md` with test count, coverage percentage, hardware/benchmark proof, and audit verdict, and keep `README.md` and `ARCHITECTURE.md` status tables aligned.
6. **Conventional Commit:** Commit with `feat(v0.1.N): ...` (or matching Conventional Commit type) before advancing to `v0.1.(N+1)`.

---

## `v0.1.7` `dev` Calibration Outcomes (Resolved)

Of the four live `v0.1.6` observations evaluated strictly on `RAGTruth dev` (`seed=101`, 120 responses / 847 claims):

1. **Heading-only Markdown stubs (`ingest.py`):** Fixed — skips empty heading-only wrapper chunks when child sections follow while preserving full breadcrumbs.
2. **Unconditional `context_prefix` in BM25 (`engine.py`):** Fixed — `selective_bm25_context=True` lifted Claim AUROC `0.635 → 0.646` and Response AUROC `0.615 → 0.631`.
3. **BM25 relevance floor before `_has_conflicting_spans` (`engine.py`):** Fixed — `DEFAULT_BM25_REL_FLOOR = 0.35` lifted Claim Macro-F1 `0.351 → 0.372`, Claim AUROC `0.646 → 0.652`, Response AUROC `0.631 → 0.636`, and cut p50 latency by **22%** (`787.5 → 611.0 ms`).
4. **SNLI 3-sentence premise dilution (`sentence_window=True`):** Rejected on `dev` — degraded Claim AUROC `0.652 → 0.632` and Response Macro-F1 `0.400 → 0.323`; not shipped.

Full held-out results and failure taxonomy are published in [benchmarks/results/v0.1.7_benchmark_report.md](benchmarks/results/v0.1.7_benchmark_report.md).

---

## `v0.1.9` Quality & Calibration Outcomes

- **`en_accurate` model upgrade:** Pinned `Xenova/deberta-v3-base-tasksource-nli` (`onnx/model_quantized.onnx`, `tau=0.20/0.45`, `T=1.0`, `max_ram_mb=700`) after catching collapsed upstream `model_int8.onnx`/`model_uint8.onnx` exports. On held-out `RAGTruth test`: Resp AUROC `0.674 → 0.772`, Claim AUROC `0.624 → 0.722`, Claim Pos-F1 `0.170 → 0.217` (Precision `0.133 → 0.311`), Claim ECE `0.174 → 0.069`, total claim errors `227 → 163`. Standalone RSS: `560.7 MB`.
- **Context-scoped numeric matching (`numeric.py`):** Sentence-clamped, lexical-overlap-scoped conflict matching cut held-out `numeric_unit_or_rounding` FPs `38 → 22` (`en`) and `20` (`en_accurate`).
- **Turkish profile calibration (`tr_field_28`):** Calibrated `multilingual` defaults (`tau=0.10/0.35`) on disjoint `benchmarks/data/tr_dev_12.jsonl`; `tr_field_28` 3-class accuracy jumped `0.536 → 0.821` and `layer2_only` P/R moved `0.00/0.00 → 1.00/0.24`. Standalone TR RSS: `715.7 MB`.
- **Temperature scaling, showcase & packaging:** EN `T=2.5` reduced `RAGTruth test` Resp ECE `0.344 → 0.188` and Claim ECE `0.174 → 0.114` (trade-off: fixed `tau_high=0.75` raised gray-zone escalation to `36.0%` on RAGTruth and `38.4%` on HaluEval — resolved in `v0.1.10`). Embedded 2 UI screenshots in `docs/assets/` and verified clean-venv wheel install (`veridiff-0.1.9-py3-none-any.whl`).
- **Comparability note:** `v0.1.8` added deterministic `case_id` sorting before stratified sampling and fixed short-QA claim preservation (`RAGTruth test`: `1,080 → 1,156` claims; `HaluEval test`: `145 → 151` claims), so `v0.1.7` and `v0.1.9` `HaluEval` samples differ (`bm25_only` AUROC `0.314 → 0.133`). Full report: [benchmarks/results/v0.1.9_benchmark_report.md](benchmarks/results/v0.1.9_benchmark_report.md).

---

## `v0.1.10` Live Layer 3 Pareto & Gate Calibration Outcomes

- **Live Layer 3 (`gemini-2.5-flash`, `thinkingBudget=0`, `$0.30/1M` in, `$2.50/1M` out, `194` matched live cached calls):**
  - `tr_field_28` (28 cases, Turkish): `full_hybrid` (`esc=32.1%`, `$0.0735/1k`) saved **60.1%** vs `llm_only` (`$0.1844/1k`) while lifting `local_hybrid` AUROC `0.880 → 0.952`, Strict MF1 `0.886 → 0.963`, and 3-class accuracy **`0.821 → 0.964`** (beating `llm_only`'s `0.893`).
  - `halueval_test` (150 cases): `full_hybrid` (`esc=10.6%`, `$0.0206/1k`) saved **88.8%** vs `llm_only` (`$0.1834/1k`) while lifting AUROC `0.540 → 0.598` and Strict MF1 `0.478 → 0.539`; `local_hybrid_accurate` achieved **95.6%** of `llm_only` Macro-F1 (`0.615` vs `0.643`) at `$0.0000`.
- **Re-calibrated `en` gate (`DEFAULT_TAU_HIGH = 0.50 @ T=2.5`):** On `ragtruth_test_150`, escalation dropped **`36.0% → 17.0%`** (`$0.0158*/1k`), `local_hybrid` Resp Macro-F1 jumped **`0.619 → 0.697`** (`+7.7 pp` unrounded vs `v0.1.9`, `+5.4 pp` vs `v0.1.7`), and Recall lifted `0.48 → 0.69` while preserving Resp ECE `0.188` and Claim ECE `0.114`.
- **Profile defaults & hardening closures:** Direct `VerificationConfig(language=...)` applies profile defaults automatically while preserving explicit overrides & historical JSON; `for_profile()` now uses explicit typed kwargs; `app.js` `runVerify()` checks offline model cache; removed unused `EN_MNLI_FEVER_ANLI_SPEC`; refreshed `docs/assets/*.png` with `v0.1.10` badge; `strict_ram_guard=True` verified on all three standalone RSS probes (`en=419.9 MB`, `en_accurate=503.7 MB`, `multilingual=696.5 MB`).
- **Scope note:** Free-tier Gemini RPM throttling slowed `ragtruth_test_30` live calls to `<1 req/min` after `201` cached calls, so `ragtruth_test_150` reports updated local metrics plus projected escalation cost. Full report: [benchmarks/results/v0.1.10_live_l3_report.md](benchmarks/results/v0.1.10_live_l3_report.md).

---

## Queued `v0.2.x` Backlog (Starts After `v0.1.12`)

Once `v0.1.12` is tagged and published, development shifts to `v0.2.x` in the same sequential style:

| Version | Scope | Summary |
| :--- | :--- | :--- |
| **`v0.2.0`** | Post-`v0.1` Audit & Hardening | Optional remaining polish (incl. `v0.1.2` P3 notes: lowercase `b`/`t` plain-number suffixes, invalid named dates like `31 Feb 2026`, NFD offset note; chunked/malformed `Content-Length` handling, async inline JSON ingestion, main DB reopen `chmod`, optional live Layer 3 judge benchmark with API key) |
| **`v0.2.1`** | Advanced Document Parsing | Scanned PDF OCR support and complex table extraction |
| **`v0.2.2`** | Hybrid Retrieval & Decomposition | ONNX dense-embedding hybrid retrieval (`retrieval_mode="hybrid"`) and optional LLM claim decomposition (`decompose_mode="llm"`) |
| **`v0.2.3`** | Harder Reasoning & TR Expansion | Multi-hop and cross-sentence coreference handling plus expanded realistic Turkish evaluation set (`tr_real_50`) |
| **`v0.2.4`** | Bilingual Docs & Polish | Comprehensive `USER_GUIDE.md` & `USER_GUIDE.tr.md` and `v0.2.4` tag (CI clean-venv wheel smoke test shipped early in `v0.1.11`) |
