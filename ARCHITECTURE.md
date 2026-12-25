# VeriDiff Architecture

VeriDiff is a **local-first, zero-Docker, 3-layer hybrid hallucination verification and regression `eval diff` engine**. It focuses narrowly on claim grounding verification and version-over-version regression gating, using `@trace` + SQLite strictly as a thin capture adapter rather than attempting to become a full observability platform.

## Design Constraints & Locked Contracts

- **Single Lean Package:** Default install avoids PyTorch and Node.js. Core runtime uses **ONNX Runtime** (quantized) targeting **`<500 MB` peak RSS RAM** for the default EN INT8 profile on 8 GB Apple Silicon (`arm64`), **`<700 MB`** for optional `en_accurate` (`Xenova/deberta-v3-base-tasksource-nli`, `onnx/model_quantized.onnx`), and **`<900 MB`** for `multilingual`/TR (`mDeBERTa-v3-base` INT8). PyTorch remains an optional extra (`veridiff[torch]`).
- **Privacy & Zero-Cost Default:** Layer 1 (deterministic checks) and Layer 2 (local ONNX NLI) run fully offline with zero telemetry and zero API calls. Layer 3 (LLM Judge) is **OFF by default** (`enable_llm_judge=False`). Optional `--redact-pii` masks sensitive patterns before storage or optional escalation.
- **Language Strategy:** Primary benchmark is **English** (`RAGTruth` and `HaluEval`) for comparable open-source metrics; an optional **Multilingual (Turkish)** NLI profile and a curated 25–30 case Turkish field test set evaluate real-world generalization separately.
- **Input Scope (v1):** Plain text, Markdown, JSON/chunk lists, and text-based PDF (`pypdf`). OCR and complex table parsing are deferred to v2.
- **UI Architecture:** FastAPI REST server + embedded modern HTML/CSS/JS (zero Node.js, ~30 MB RAM) with Split-Pane `Quick Verify`, Scroll-to-Evidence, transparent layer Decision Card, 3 one-click demo scenarios, visual `Eval Diff`, Dark/Light theme, `j`/`k` navigation, and JSON/Markdown export.

## 3-Layer Verification Pipeline

```mermaid
flowchart LR
    A["Sources (Text, MD, PDF, Chunks)"] --> C["Claim Decomposer (Deterministic + Context Window)"]
    B["AI Output / Answer"] --> C
    C --> D["Evidence Retriever (BM25 + Numeric/Entity Boost, Top-k)"]
    A --> D
    D --> E["Layer 1: Numeric, Date, Unit Normalizer and Risk Signal"]
    E --> F["Layer 2: Quantized ONNX NLI (en / en_accurate / multilingual TR)"]
    F --> G{"Calibration Gate (tau_low, tau_high)"}
    G -->|"High Confidence"| H["Local Verdict (SUPPORTED / UNSUPPORTED / CONTRADICTED)"]
    G -->|"Gray Zone + L3 Enabled"| I["Layer 3: Selective LLM Judge (OpenAI-compat / Gemini / Ollama)"]
    G -->|"Gray Zone + L3 Disabled"| H
    I --> H
    H --> J["Outputs (SDK verify, SQLite @trace, CLI eval diff, FastAPI Web UI)"]
```

### Layer Contracts

1. **Layer 1 (`numeric.py`, 0 ms, $0):** Normalizes EN/TR numbers, dates, percentages, currencies, and durations (`1.5M` vs `1,500,000`, unit conversions) with sentence-clamped, lexical-overlap-scoped conflict matching to suppress cross-entity false positives. Emits risk signals (`mismatch_detected`, `missing_values`, `conflicting_pairs`) rather than hard regex verdicts.
2. **Layer 2 (`nli_onnx.py`, CPU):** Runs quantized ONNX models with dev-calibrated profile defaults (`VerificationConfig.for_profile()` and `get_profile_defaults()`):
   - `en` (default): `Xenova/nli-deberta-v3-small` (`onnx/model_int8.onnx`), `tau=0.35/0.50`, `T=2.5`, `max_ram_mb=500`
   - `en_accurate`: `Xenova/deberta-v3-base-tasksource-nli` (`onnx/model_quantized.onnx`), `tau=0.20/0.45`, `T=1.0`, `max_ram_mb=700`
   - `multilingual`/TR: `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` (`onnx/model_int8.onnx`), `tau=0.10/0.35`, `T=1.0`, `max_ram_mb=900`
   Produces normalized `NliProbabilities` summing to `1.0`.
3. **Calibration Gate & Layer 3 (`engine.py`, `llm_judge.py`):**
   - **High confidence (`>= tau_high`):** `entailment >= tau_high` with no numeric risk and no conflicting evidence spans → `SUPPORTED`; `contradiction >= tau_high` → `CONTRADICTED`.
   - **Low-signal neutral (`max(entailment, contradiction) < tau_low`):** with no numeric conflict → `UNSUPPORTED` locally (avoids wasting Layer 3 on clearly ungrounded claims).
   - **Gray zone (`tau_low <= max(entailment, contradiction) < tau_high`, OR Layer 1 numeric risk, OR conflicting evidence spans):** returns conservatively locally (`UNSUPPORTED` or `CONTRADICTED` on clear conflict) when `enable_llm_judge=False`; escalates only the ambiguous claim to the structured-output LLM Judge when explicitly enabled.

## Core Data Contracts (`src/veridiff/schemas.py`)

All contracts use immutable, strict Pydantic v2 models (`extra="forbid"`, `frozen=True`):

- `Verdict`: `SUPPORTED` | `UNSUPPORTED` | `CONTRADICTED`
- `EvidenceSpan`: `source_id`, `chunk_id`, `section`, `text`, `start_char`, `end_char`, `page_num`, `retrieval_score`
- `LayerSignals`: `numeric`, `nli_probs`, `nli_model`, `gate_reason`, `llm_escalated`, `llm_model`, `llm_rationale`
- `ClaimResult`: `claim_id`, `claim_text`, `context_prefix`, `verdict`, `confidence`, `evidence_spans`, `signals`, `latency_ms`
- `VerificationConfig`: privacy-first defaults (`enable_llm_judge=False`, `redact_pii=False`, `max_ram_mb=500`, `tau_low=0.35`, `tau_high=0.50`), automatically resolving profile-calibrated `tau_low`, `tau_high`, and `max_ram_mb` on both direct `VerificationConfig(language=...)` and typed `VerificationConfig.for_profile(language, ...)` (preserving explicit overrides & historical JSON)
- `VerificationReport`: exact claim verdict rates (`faithfulness_score`, `contradiction_rate`, `unsupported_rate`) validated to sum to `1.0` when claims are present and `0.0` when empty (never fabricating `1.0` faithfulness)
- `EvalDiffReport`: baseline vs candidate deltas, `regressions` (`PASS -> FAIL`), `improvements` (`FAIL -> PASS`), and `gate_passed` / `gate_reasons`

## Scientific Evaluation & Zero-Leakage Contract

1. **Strict `dev` / `held-out test` Isolation:** `RESERVED_TEST_SEEDS = {42, 43, 44, 45}` are programmatically guarded via `assert_not_reserved_seed()`. Thresholds (`tau_low`, `tau_high`) and heuristics are calibrated **strictly on the `dev` split**.
2. **Datasets:** `RAGTruth` (`wandb/RAGTruth-processed`) primary, `HaluEval` (`flowaicom/HaluEval`) secondary, and a separate 25–30 case Turkish field test set.
3. **Multi-Dimensional Metrics:** Claim- and response-level Macro-F1, Precision, Recall, AUROC, Expected Calibration Error (ECE), p50/p95 latency (ms), peak RSS RAM (MB), and estimated cost per 1,000 claims.
4. **Fair 5-Way Ablation Matrix (+ LLM-Only Reference):**
   - `(a)` BM25 baseline
   - `(b)` Layer 1 only (deterministic numeric/date/unit)
   - `(c)` Layer 2 only (ONNX NLI)
   - `(d)` Local Hybrid (`L1 + L2`, $0 API cost)
   - `(e)` Full Hybrid (`L1 + L2 + L3` selective LLM escalation)
   - *(Reference)* LLM-as-a-Judge only (Pareto cost vs accuracy baseline)
5. **Honest Failure Taxonomy & CI Discipline:** Errors are categorized (multi-hop reasoning, pronoun/context loss, Turkish NLI limits, numeric rounding/unit ambiguity). Every phase gate requires passing `ruff`, `mypy --strict`, and deterministic offline `pytest`.

## `v0.1.x` Sequential Versions (`v0.1.0` → `v0.1.12`)

> Live commit hashes, test/coverage proof, and the queued `v0.2.x` backlog (starting after `v0.1.12`) are tracked in [ROADMAP.md](ROADMAP.md).

| Version | Scope | Status | Audit Gate |
| :--- | :--- | :--- | :--- |
| **`v0.1.0`** | Repo scaffold, strict schemas, constants, architecture docs, CI | Done | — |
| **`v0.1.1`** | Input ingestion (text/MD/JSON/PDF), deterministic claim splitter, BM25 retriever | Done | — |
| **`v0.1.2`** | Layer 1 EN/TR numeric/date/unit normalizer & risk signal | Done | `eval-code-auditor` (`PASS WITH NOTES`) |
| **`v0.1.3`** | Layer 2 quantized ONNX NLI (EN + TR) + cache + `<500 MB` RAM check | Done | `eval-code-auditor` (`PASS WITH NOTES` → hardened) |
| **`v0.1.4`** | 3-layer decision engine, optional Layer 3 LLM judge, `verify()` SDK | Done | `eval-code-auditor` (`PASS`) |
| **`v0.1.5`** | Local SQLite `.veridiff/traces.db`, `@trace`, `--redact-pii`, CLI `eval diff` | Done | `eval-code-auditor` (`PASS`) |
| **`v0.1.6`** | FastAPI + embedded Split-Pane Web UI/UX (`veridiff ui`) | Done | `eval-code-auditor` (`PASS`) |
| **`v0.1.7`** | RAGTruth / HaluEval / TR benchmark, 5-way ablation, failure analysis, public release | Done | `eval-code-auditor` (`PASS WITH NOTES`) |
| **`v0.1.8`** | Pre-release hardening: Origin/413 guards, SQLite `?mode=ro`, short-QA claims, CI alignment | Done | `eval-code-auditor` (`PASS WITH NOTES`) |
| **`v0.1.9`** | `en_accurate` Tasksource-NLI profile, context-scoped numeric check, temperature scaling, TR calibration, README UI screenshots | Done | `eval-code-auditor` (`PASS WITH NOTES`) |
| **`v0.1.10`** | Live `gemini-2.5-flash` Layer 3 Pareto evaluation, re-calibrated `en` gate (`0.35/0.50 @ T=2.5`), profile auto-defaults & UI polish | Done | `eval-code-auditor` (`PASS WITH NOTES`, 0 P1 / 0 P2) |
| **`v0.1.11`** | `eval diff` `expected_verdict` & `shared_ids` delta fixes, finite-bounds gate, expanded offline/concurrency tests, CI clean-venv wheel smoke test & public release docs | Done | `eval-code-auditor` (`PASS WITH NOTES`, 0 P1) |
| **`v0.1.12`** | Public presentation polish: working first-run Quickstart, `3 - Alpha` metadata, English EN demo titles, refreshed `v0.1.12` UI screenshots, jargon cleanup & release assets | Done | `eval-code-auditor` (`PASS WITH NOTES`, 0 P1 / 0 P2) |
