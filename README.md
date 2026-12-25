# VeriDiff

[![CI](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/linter-ruff-d7ff64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type Checked: Mypy Strict](https://img.shields.io/badge/mypy-strict-2563eb)](https://mypy-lang.org/)

**Local-first, zero-Docker, 3-layer hybrid hallucination verification and regression `eval diff` engine.**

> Status: **`v0.1.11`** — Complete `v0.1.x` cycle (`v0.1.0`–`v0.1.11`): strict Pydantic contracts (auto-calibrated per profile), ingestion/decomposition/BM25 retrieval, Layer 1 EN/TR context-scoped numeric/date/unit normalizer, Layer 2 quantized ONNX NLI (`en`, `en_accurate` Tasksource-NLI, `multilingual`/TR + temperature scaling & re-calibrated `tau=0.35/0.50` gate), 3-layer `verify()` SDK with live-validated optional Layer 3 **`gemini-2.5-flash`** LLM Judge (OFF by default), local SQLite `@trace` + `--redact-pii` + CLI `eval diff` CI gate (honoring `expected_verdict` & `shared_ids` deltas), FastAPI + embedded zero-Node Split-Pane Web UI (`veridiff ui`), reproducible scientific + live Pareto benchmarks (`v0.1.7` → `v0.1.9` → `v0.1.10`), and CI clean-venv wheel verification (`v0.1.11`).

---

## Why VeriDiff?

Evaluating RAG and agent outputs locally usually forces you to choose between heavy Docker/Postgres stacks or stitching together separate tools for tracing, NLI verification, and regression testing. **VeriDiff** is built specifically as a **local/offline RAG evaluation and CI regression gate (`veridiff eval diff`)** — **not** a low-latency synchronous chatbot guardrail (CPU NLI inference trades real-time speed for privacy and zero-Docker simplicity, especially `en_accurate` at ~2.7–4.2 s/response):

- **Ultra-lightweight ONNX Runtime default:** Standalone EN INT8 profile measures **`419.9 MB` peak RSS RAM** (`<500 MB` budget), optional `en_accurate` (`Xenova/deberta-v3-base-tasksource-nli` quantized) measures **`503.7 MB`** (`<700 MB` budget), and `multilingual`/TR (`mDeBERTa-v3-base` INT8) measures **`696.5 MB`** (`<900 MB` budget) on Apple Silicon CPU with zero mandatory PyTorch or Node.js dependency (`strict_ram_guard=True` on all three).
- **3-layer hybrid verification:**
  1. **Layer 1 (Deterministic, 0 ms, $0):** Sentence-clamped, context-scoped EN/TR number, date, percentage, currency, and unit normalization emitting risk signals.
  2. **Layer 2 (Quantized ONNX NLI, CPU):** Fast local entailment/contradiction scoring with profile-calibrated thresholds and temperature scaling (`en`: `Xenova/nli-deberta-v3-small`, `T=2.5`, `tau=0.35/0.50`; `en_accurate`: `Xenova/deberta-v3-base-tasksource-nli`, `onnx/model_quantized.onnx`, `T=1.0`, `tau=0.20/0.45`; `multilingual`/TR: `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, `T=1.0`, `tau=0.10/0.35`).
  3. **Layer 3 (Optional selective LLM Judge):** **OFF by default**; escalates only ambiguous gray-zone claims when explicitly enabled (retry/backoff + Gemini 2.5 `thinkingBudget=0`).
- **Zero-Docker SQLite, CI gate & Split-Pane UI:** Thin `@trace` capture to `.veridiff/traces.db`, `veridiff eval diff` regression gates (`exit code 1` on regressions), and `veridiff ui` with Scroll-to-Evidence highlighting, Decision Card, 3 one-click demos, Dark/Light mode, `j`/`k` shortcuts, and JSON/Markdown export.

---

## Quickstart

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .

# Optional extras:
# pip install -e ".[bench]"   # pyarrow for HuggingFace parquet benchmarks
# pip install -e ".[torch]"   # optional PyTorch/Transformers extra
# pip install -e ".[dev]"     # pytest, coverage, ruff, mypy
```

### Python SDK

```python
from veridiff import verify

report = verify(
    answer="Standard customers may request a refund within 30 days.",
    sources="Standard customers may request a full refund within 14 days of purchase.",
)
print(report.faithfulness_score, report.contradiction_rate, report.claims[0].verdict)
```

### CLI & Local Web UI

```bash
# Single verification with calibrated profile (0 bytes leave your machine)
veridiff verify --answer "Refunds take 30 days." --source-text "Refunds are valid for 14 days." --fail-on-contradiction
veridiff verify --language en_accurate --answer "Refunds take 30 days." --source-text "Refunds are valid for 14 days."

# Tagged regression eval & CI gate
veridiff eval run --dataset eval_v1.jsonl --tag v1
veridiff eval run --dataset eval_v2.jsonl --tag v2
veridiff eval diff v1 v2 --format markdown

# Launch embedded zero-Node Split-Pane Web UI
veridiff ui --offline --strict-ram
```

---

## Embedded Web UI (`veridiff ui`)

Zero Node.js, served locally from FastAPI with Split-Pane evidence highlighting, per-layer Decision Card, Dark/Light mode, `j`/`k` claim stepping, one-click demos, and JSON/Markdown export.

| Quick Verify & Decision Card (Light Mode) | Eval Diff Regression View (Dark Mode) |
| :---: | :---: |
| ![VeriDiff Quick Verify Light Mode](docs/assets/ui-quick-verify-light.png) | ![VeriDiff Eval Diff Dark Mode](docs/assets/ui-eval-diff-dark.png) |

---

## Scientific Benchmark & Live Layer 3 Pareto Summary (`v0.1.10`)

Executed on Apple Silicon (`arm64`, Python `3.11.15`) under strict `dev`/`held-out test` isolation (`RESERVED_TEST_SEEDS = {42, 43, 44, 45}`). Full live Pareto report: [benchmarks/results/v0.1.10_live_l3_report.md](benchmarks/results/v0.1.10_live_l3_report.md). Prior offline ablations & failure taxonomy are preserved in [benchmarks/results/v0.1.9_benchmark_report.md](benchmarks/results/v0.1.9_benchmark_report.md) and [benchmarks/results/v0.1.7_benchmark_report.md](benchmarks/results/v0.1.7_benchmark_report.md).

### Live Layer 3 Pareto (`gemini-2.5-flash`, `thinkingBudget=0`, Actual USD Cost)

Pricing: `$0.30/1M` input, `$2.50/1M` output tokens (`194` live cached API calls across `tr_field_28` and `halueval_test`).

| Dataset | Mode | Resp Macro-F1 | Resp AUROC | Resp P / R | Strict MF1 | 3-Class Acc | Escalation | Cost / 1k Claims | Savings vs LLM |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `tr_field_28` (28, TR) | `local_hybrid` | 0.714 | 0.880 | 0.91 / 0.59 | 0.886 | 0.821 | 0.0% | $0.0000 | 100.0% |
| **`tr_field_28` (28, TR)** | **`full_hybrid` (live)** | **0.750** | **0.952** | **1.00 / 0.59** | **0.963** | **0.964** | **32.1%** | **$0.0735** | **60.1%** |
| `tr_field_28` (28, TR) | `llm_only` (live) | 0.892 | 1.000 | 1.00 / 0.82 | 1.000 | 0.893 | 92.9% | $0.1844 | 0.0% |
| `HaluEval test` (150) | `local_hybrid` (`en`) | 0.592 | 0.540 | 0.75 / 0.36 | 0.478 | — | 0.0% | $0.0000 | 100.0% |
| **`HaluEval test` (150)** | **`local_hybrid_accurate`** | **0.615** | **0.573** | **0.84 / 0.36** | **0.465** | — | **0.0%** | **$0.0000** | **100.0%** |
| **`HaluEval test` (150)** | **`full_hybrid` (live)** | **0.592** | **0.598** | **0.75 / 0.36** | **0.539** | — | **10.6%** | **$0.0206** | **88.8%** |
| `HaluEval test` (150) | `llm_only` (live) | 0.643 | 0.786 | 1.00 / 0.36 | 0.748 | — | 94.7% | $0.1834 | 0.0% |

### `RAGTruth test` (150 Responses / 1,156 Claims — Re-Calibrated `en` Gate `0.35 / 0.50 @ T=2.5`)

| Mode / Profile | Resp Macro-F1 | Resp AUROC | Resp P / R | Resp ECE | Claim Pos-F1 / AUROC | Claim ECE | Escalation | Cost / 1k Claims |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`local_hybrid` (`en`, `0.35/0.50`)** | **0.697** | **0.708** | **0.57 / 0.69** | **0.188** | **0.199 / 0.652** | **0.114** | **0.0%** | **$0.0000** |
| `full_hybrid_projected` (`en`) | 0.697 | 0.708 | 0.57 / 0.69 | 0.188 | 0.199 / 0.652 | 0.114 | 17.0% | $0.0158* |
| **`local_hybrid_accurate`** | **0.653** | **0.772** | **0.66 / 0.40** | **0.137** | **0.217 / 0.722** | **0.069** | **0.0%** | **$0.0000** |

### Key Takeaways & Honest Scope Notes

- **Live Layer 3 Pareto proven:** On `tr_field_28` (curated synthetic smoke/field set — see scope note below), `full_hybrid` cuts cost by **60.1%** (`$0.0735` vs `$0.1844 / 1k`) while lifting Resp AUROC `0.880 → 0.952`, Strict MF1 `0.886 → 0.963`, and 3-class accuracy **`0.821 → 0.964`** (exceeding `llm_only`'s `0.893`). On `HaluEval test`, `full_hybrid` handles **89.4%** of claims locally (**88.8%** cost savings, `$0.0206` vs `$0.1834 / 1k`) and lifts AUROC `0.540 → 0.598` & Strict MF1 `0.478 → 0.539`, while `local_hybrid_accurate` reaches **95.6%** of `llm_only` Macro-F1 (`0.615` vs `0.643`) at **`$0.0000`**.
- **Primary (`CONTRADICTED`-only) vs Strict Grounding (`CONTRADICTED + UNSUPPORTED`):** Primary metrics count only direct contradictions as hallucinated (precision-oriented CI alerting), whereas Strict Grounding treats any claim not explicitly `SUPPORTED` as flagged (high-recall review triage). This explains why `HaluEval` `llm_only` reaches **`Strict MF1 = 0.748`** despite **`Primary Recall = 0.36`**: many `HaluEval` hallucinations are ungrounded fabrications (`UNSUPPORTED`) rather than direct contradictions.
- **Turkish field set (`tr_field_28`) note:** `tr_field_28` is a **curated synthetic smoke/field set** (not an external academic benchmark; it includes 7/28 self-referential VeriDiff cases and a numeric-heavy mix). It is retained unchanged for `v0.1.7 → v0.1.10` continuity; an expanded realistic `tr_real_50` dataset is queued for `v0.2.3`.
- **EN gate re-calibration (`RAGTruth dev`, `T=2.5`):** Lowering `DEFAULT_TAU_HIGH` from `0.75` to `0.50` slashed `RAGTruth test` escalation **`36.0% → 17.0%`** and lifted `local_hybrid` Resp Macro-F1 **`0.619 → 0.697`** (`+7.7 pp` unrounded vs `v0.1.9`, `+5.4 pp` vs `v0.1.7`) while keeping Claim ECE `0.114` and Resp ECE `0.188`.
- **Scope & comparability note:** Free-tier Gemini RPM throttling slowed live `ragtruth_test_30` to `<1 req/min` after `201` cached calls, so `RAGTruth test` (`150`) reports local metrics and projected escalation cost (`*`, `gpt-4o-mini` list pricing). `v0.1.7` and `v0.1.9+` `HaluEval` draws differ due to `v0.1.8` deterministic `case_id` sorting and short-QA claim preservation (`145 → 151` claims).

---

## `v0.1.x` Sequential Roadmap

> Live commit hashes, coverage, audit gates, and the queued `v0.2.x` backlog are tracked in [ROADMAP.md](ROADMAP.md). See [ARCHITECTURE.md](ARCHITECTURE.md) for system contracts and pipeline diagrams.

| Version | Scope | Status |
| :--- | :--- | :--- |
| **`v0.1.0`** | Repo scaffold, strict schemas, leakage guards, architecture docs, CI | Completed |
| **`v0.1.1`** | Input ingestion (text/MD/JSON/PDF), claim splitter, BM25 retriever | Completed |
| **`v0.1.2`** | Layer 1 EN/TR numeric, date, and unit normalizer | Completed |
| **`v0.1.3`** | Layer 2 quantized ONNX NLI (EN + multilingual/TR) & RAM guard | Completed |
| **`v0.1.4`** | 3-layer decision engine, optional Layer 3 LLM judge, `verify()` SDK | Completed |
| **`v0.1.5`** | Local SQLite `@trace`, `--redact-pii`, CLI `eval diff` & CI exit gate | Completed |
| **`v0.1.6`** | FastAPI + embedded Split-Pane Web UI/UX (`veridiff ui`) | Completed |
| **`v0.1.7`** | `RAGTruth` / `HaluEval` / TR benchmark, 5-way ablation, failure taxonomy | Completed |
| **`v0.1.8`** | Pre-release hardening: Origin/pre-parse guards, `?mode=ro` SQLite, short-QA claims, CI alignment | Completed |
| **`v0.1.9`** | `en_accurate` Tasksource-NLI profile, context-scoped numeric check, temperature scaling, TR calibration, UI screenshots & clean-venv wheel test | Completed |
| **`v0.1.10`** | Live `gemini-2.5-flash` Layer 3 Pareto validation (`Item C`), re-calibrated `en` gate (`0.35/0.50 @ T=2.5`), audit P2/P3 polish & `v0.1.10` UI screenshots | Completed |
| **`v0.1.11`** | Pre-public polish: `eval diff` `expected_verdict` & `shared_ids` delta fixes, `EvalGateConfig` finite-bounds check, expanded offline/concurrency tests, CI clean-venv wheel smoke test & public release | Completed |

---

## Development Checks

```bash
ruff check .
ruff format --check .
mypy src tests benchmarks
HF_HUB_OFFLINE=1 pytest -v --cov=veridiff --cov-fail-under=85
```

## License

MIT — see [LICENSE](LICENSE).
