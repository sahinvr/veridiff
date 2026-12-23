# VeriDiff

[![CI](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/linter-ruff-d7ff64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type Checked: Mypy Strict](https://img.shields.io/badge/mypy-strict-2563eb)](https://mypy-lang.org/)

**Local-first, zero-Docker, 3-layer hybrid hallucination verification and regression `eval diff` engine.**

> Status: **`v0.1.9`** — Complete `v0.1.x` cycle (`v0.1.0`–`v0.1.9`): strict Pydantic contracts, ingestion/decomposition/BM25 retrieval, Layer 1 EN/TR context-scoped numeric/date/unit normalizer, Layer 2 quantized ONNX NLI (`en`, `en_accurate` Tasksource-NLI, `multilingual`/TR calibrated + temperature scaling), 3-layer `verify()` SDK (optional Layer 3 LLM Judge OFF by default), local SQLite `@trace` + `--redact-pii` + CLI `eval diff` CI gate, FastAPI + embedded zero-Node Split-Pane Web UI (`veridiff ui`), and reproducible scientific benchmarks (`v0.1.7` → `v0.1.9`). Live Layer 3 Pareto evaluation (`Item C`) is queued for **`v0.1.10`**.

---

## Why VeriDiff?

Evaluating RAG and agent outputs locally usually forces you to choose between heavy Docker/Postgres stacks or stitching together separate tools for tracing, NLI verification, and regression testing. **VeriDiff** keeps everything in one lean Python package:

- **Ultra-lightweight ONNX Runtime default:** Standalone EN INT8 profile measures **`451.5 MB` peak RSS RAM** (`<500 MB` budget), optional `en_accurate` (`Xenova/deberta-v3-base-tasksource-nli` quantized) measures **`560.7 MB`** (`<700 MB` budget), and `multilingual`/TR (`mDeBERTa-v3-base` INT8) measures **`715.7 MB`** on Apple Silicon CPU with zero mandatory PyTorch or Node.js dependency.
- **3-layer hybrid verification:**
  1. **Layer 1 (Deterministic, 0 ms, $0):** Sentence-clamped, context-scoped EN/TR number, date, percentage, currency, and unit normalization emitting risk signals.
  2. **Layer 2 (Quantized ONNX NLI, CPU):** Fast local entailment/contradiction scoring with profile-calibrated thresholds and temperature scaling (`en`: `Xenova/nli-deberta-v3-small`, `T=2.5`, `tau=0.35/0.75`; `en_accurate`: `Xenova/deberta-v3-base-tasksource-nli`, `onnx/model_quantized.onnx`, `T=1.0`, `tau=0.20/0.45`; `multilingual`/TR: `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, `T=1.0`, `tau=0.10/0.35`).
  3. **Layer 3 (Optional selective LLM Judge):** **OFF by default**; escalates only ambiguous gray-zone claims when explicitly enabled.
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

## Scientific Benchmark Summary (`v0.1.9`)

Executed on Apple Silicon (`arm64`, Python `3.11.15`) under strict `dev`/`held-out test` isolation (`RESERVED_TEST_SEEDS = {42, 43, 44, 45}`). Full ablation tables, dual operating points, `v0.1.7 → v0.1.9` comparison, and failure taxonomy are in [benchmarks/results/v0.1.9_benchmark_report.md](benchmarks/results/v0.1.9_benchmark_report.md) (baseline preserved in [benchmarks/results/v0.1.7_benchmark_report.md](benchmarks/results/v0.1.7_benchmark_report.md)).

### Primary Operating Point (Balanced Detection, `$0` Local Default)

| Dataset | Mode / Profile | Resp Macro-F1 | Resp AUROC | Resp ECE | Claim Pos-F1 / AUROC | Claim ECE | p50 (ms) | Escalation | Cost / 1k Claims |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `RAGTruth test` (150) | `bm25_only` | 0.611 | 0.674 | 0.243 | 0.126 / 0.624 | 0.129 | 4.4 | 0.0% | $0.0000 |
| `RAGTruth test` (150) | `layer1_only` | 0.561 | 0.578 | 0.206 | 0.151 / 0.543 | 0.109 | 4.5 | 0.0% | $0.0000 |
| `RAGTruth test` (150) | `layer2_only` (`en`) | 0.577 | 0.690 | 0.187 | 0.098 / 0.632 | 0.102 | 623.3 | 0.0% | $0.0000 |
| **`RAGTruth test` (150)** | **`local_hybrid` (`en`)** | **0.619** | **0.708** | **0.188** | **0.178 / 0.652** | **0.114** | **624.1** | **0.0%** | **$0.0000** |
| **`RAGTruth test` (150)** | **`local_hybrid_accurate`** | **0.653** | **0.772** | **0.137** | **0.217 / 0.722** | **0.069** | **2683.3** | **0.0%** | **$0.0000** |
| `RAGTruth test` (150) | `full_hybrid_accurate` (proj.) | 0.653 | 0.772 | 0.137 | 0.217 / 0.722 | 0.069 | 2737.8 | 35.7% | $0.0332* |
| `HaluEval test` (150) | `local_hybrid` (`en`) | 0.579 | 0.540 | 0.265 | — | — | 24.5 | 0.0% | $0.0000 |
| **`HaluEval test` (150)** | **`local_hybrid_accurate`** | **0.615** | **0.573** | **0.229** | — | — | **169.5** | **0.0%** | **$0.0000** |
| `tr_field_28` (28, TR) | `layer1_only` | 0.819 | 0.826 | 0.136 | — | — | 0.4 | 0.0% | $0.0000 |
| `tr_field_28` (28, TR) | `layer2_only` (`multilingual`) | 0.505 | 0.909 | 0.470 | — | — | 36.2 | 0.0% | $0.0000 |
| **`tr_field_28` (28, TR)** | **`local_hybrid` (`multilingual`)** | **0.714** | **0.880** | **0.253** | — | — | **39.7** | **0.0%** | **$0.0000** |

### Highlights vs `v0.1.7`

- **EN Accurate (`en_accurate`):** `RAGTruth test` Resp AUROC **`0.674 → 0.772`**, Claim AUROC **`0.624 → 0.722`**, Claim Pos-F1 **`0.170 → 0.217`** (Precision `0.133 → 0.311`), Claim ECE **`0.174 → 0.069`**, total claim errors **`227 → 163`** (`-28%`).
- **Context-scoped Layer 1 (`numeric.py`):** `numeric_unit_or_rounding` FP dropped **`38 → 22`** (`en`, `-42%`) and **`20`** (`en_accurate`, `-47%`).
- **Turkish field set (`tr_field_28`, curated in-house set calibrated on disjoint `tr_dev_12.jsonl`):** 3-class exact verdict accuracy **`0.536 → 0.821`** (`+28.5 pp`), `layer2_only` P/R **`0.00/0.00 → 1.00/0.24`**.
- **Temperature scaling (`en` default `T=2.5`):** `RAGTruth test` Resp ECE **`0.344 → 0.188`**, Claim ECE **`0.174 → 0.114`**.
- **Honest comparability & trade-off notes:**
  - `v0.1.8` added deterministic `case_id` sorting before stratified sampling and fixed short-QA claim preservation (`RAGTruth test`: `1,080 → 1,156` claims; `HaluEval test`: `145 → 151` claims, `bm25_only` AUROC `0.314 → 0.133`), so `v0.1.7` and `v0.1.9` `HaluEval` draws are not 1:1 identical samples. Within the same `v0.1.9` sample, `local_hybrid_accurate` (`MF1 0.615`) beats `bm25_only` (`0.226`), `layer1_only` (`0.442`), and `layer2_only` (`0.550`).
  - Applying `T=2.5` directly before the fixed `tau_high=0.75` gate lowered `en` recall and increased projected gray-zone escalation (`16.9% → 36.0%` on RAGTruth, `13.1% → 38.4%` on HaluEval). Decoupling reported confidence calibration from the decision gate is queued alongside live Layer 3 Pareto evaluation (`Item C`) in **`v0.1.10`**.
- `*` **Projected cost:** No external LLM API keys or Ollama were configured during benchmarking; `full_hybrid*` reports measured gray-zone escalation rates vs `$0.0930*` LLM-Only reference cost (no simulated Layer 3 accuracy).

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
| **`v0.1.10`** | Live Layer 3 LLM Judge Pareto validation (`Item C`) & post-hoc temperature/gate decoupling | Planned |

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
