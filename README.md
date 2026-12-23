# VeriDiff

[![CI](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/linter-ruff-d7ff64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type Checked: Mypy Strict](https://img.shields.io/badge/mypy-strict-2563eb)](https://mypy-lang.org/)

**Local-first, zero-Docker, 3-layer hybrid hallucination verification and regression `eval diff` engine.**

> Status: **`v0.1.8`** — Complete `v0.1.x` cycle (`v0.1.0`–`v0.1.8`): strict Pydantic contracts, ingestion/decomposition/BM25 retrieval, Layer 1 EN/TR numeric/date/unit normalizer, Layer 2 quantized INT8 ONNX NLI, 3-layer `verify()` SDK (optional Layer 3 LLM Judge OFF by default), local SQLite `@trace` + `--redact-pii` + CLI `eval diff` CI gate, FastAPI + embedded zero-Node Split-Pane Web UI (`veridiff ui`), reproducible scientific benchmark (`v0.1.7`), and pre-release hardening patch (`v0.1.8`).

---

## Why VeriDiff?

Evaluating RAG and agent outputs locally usually forces you to choose between heavy Docker/Postgres stacks or stitching together separate tools for tracing, NLI verification, and regression testing. **VeriDiff** keeps everything in one lean Python package:

- **Ultra-lightweight ONNX Runtime default:** Standalone EN INT8 profile measures **`454.1 MB` peak RSS RAM** (`<500 MB` budget) on Apple Silicon CPU with zero mandatory PyTorch or Node.js dependency.
- **3-layer hybrid verification:**
  1. **Layer 1 (Deterministic, 0 ms, $0):** EN/TR number, date, percentage, currency, and unit normalization emitting risk signals.
  2. **Layer 2 (Quantized ONNX NLI, CPU):** Fast local entailment/contradiction scoring (`Xenova/nli-deberta-v3-small` for EN; `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` for multilingual/TR).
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
# Single verification (0 bytes leave your machine)
veridiff verify --answer "Refunds take 30 days." --source-text "Refunds are valid for 14 days." --fail-on-contradiction

# Tagged regression eval & CI gate
veridiff eval run --dataset eval_v1.jsonl --tag v1
veridiff eval run --dataset eval_v2.jsonl --tag v2
veridiff eval diff v1 v2 --format markdown

# Launch embedded zero-Node Split-Pane Web UI
veridiff ui --offline --strict-ram
```

---

## Scientific Benchmark Summary (`v0.1.7`)

Executed on Apple Silicon (`arm64`, Python `3.11.15`) under strict `dev`/`held-out test` isolation (`RESERVED_TEST_SEEDS = {42, 43, 44, 45}`). Full ablation tables, dual operating points, rejected hypotheses, and failure taxonomy are in [benchmarks/results/v0.1.7_benchmark_report.md](benchmarks/results/v0.1.7_benchmark_report.md).

### Primary Operating Point (Balanced Detection, `$0` Local Default)

| Dataset | Mode | Resp Macro-F1 | Resp AUROC | Claim AUROC | p50 (ms) | Escalation | Cost / 1k Claims |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `RAGTruth test` (150) | `bm25_only` | 0.542 | 0.585 | 0.581 | 3.9 | 0.0% | $0.0000 |
| `RAGTruth test` (150) | `layer1_only` | 0.570 | 0.587 | 0.552 | 3.8 | 0.0% | $0.0000 |
| `RAGTruth test` (150) | `layer2_only` | 0.630 | 0.648 | 0.605 | 555.3 | 0.0% | $0.0000 |
| **`RAGTruth test` (150)** | **`local_hybrid`** | **0.643** | **0.674** | **0.624** | **545.5** | **0.0%** | **$0.0000** |
| `RAGTruth test` (150) | `full_hybrid` (proj.) | 0.643 | 0.674 | 0.624 | 533.2 | 16.9% | $0.0158* |
| **`HaluEval test` (150)** | **`local_hybrid`** | **0.729** | **0.739** | — | **24.3** | **0.0%** | **$0.0000** |
| `HaluEval test` (150) | `full_hybrid` (proj.) | 0.729 | 0.739 | — | 24.9 | 13.1% | $0.0122* |
| `tr_field_28` (28, TR) | `layer1_only` | 0.819 | 0.826 | — | 0.3 | 0.0% | $0.0000 |
| `tr_field_28` (28, TR) | `local_hybrid` | 0.678 | 0.880 | — | 30.9 | 0.0% | $0.0000 |

- Standalone EN Peak RSS: **`454.1 MB`** (`strict_ram_guard=True`); Multilingual/TR (`mDeBERTa-v3-base` INT8): **`728.0 MB`**.
- `*` **Honest projection note:** External LLM API keys were absent during benchmarking; `full_hybrid` reports measured gray-zone escalation rates (`16.9%` / `13.1%`) vs `$0.0930*` LLM-Only reference cost (no simulated Layer 3 accuracy).
- **Known limits (top failure taxonomy buckets across 227 held-out claim errors):** `multi_hop_or_cross_sentence` (`100`), `pronoun_or_context_loss` (`56`), `numeric_unit_or_rounding` (`40`), `paraphrase_or_subtle_baseless` (`22`), `turkish_nli_boundary` (`9`).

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
