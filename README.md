# VeriDiff

[![CI](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml/badge.svg)](https://github.com/sahinvr/veridiff/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Code Style: Ruff](https://img.shields.io/badge/linter-ruff-d7ff64?logo=ruff&logoColor=black)](https://docs.astral.sh/ruff/)
[![Type Checked: Mypy Strict](https://img.shields.io/badge/mypy-strict-2563eb)](https://mypy-lang.org/)

**Local-first, zero-Docker, 3-layer hybrid hallucination verification and regression `eval diff` engine.**

> Status: **v0.1.6** — `v0.1.0`–`v0.1.6` (scaffold & contracts, ingestion/decomposition/BM25 retrieval, Layer 1 EN/TR numeric/date/unit normalizer, Layer 2 quantized INT8 ONNX NLI, 3-layer `verify()` SDK with optional Layer 3 LLM Judge OFF by default, local SQLite `@trace` + `--redact-pii` + CLI `eval diff` CI gate, and FastAPI + embedded zero-Node Split-Pane Web UI via `veridiff ui`) are complete.

---

## Why VeriDiff?

Evaluating RAG and agent outputs locally usually forces you to choose between heavy Docker/Postgres stacks or stitching together separate tools for tracing, NLI verification, and regression testing. **VeriDiff** keeps everything in one lightweight Python package:

- **Ultra-lightweight ONNX Runtime default:** Targets `<500 MB` peak RSS RAM on CPU with zero mandatory PyTorch dependency (PyTorch remains optional via `.[torch]`).
- **3-layer hybrid verification:**
  1. **Layer 1 (Deterministic, 0 ms, $0):** EN/TR number, date, percentage, currency, and unit normalization emitting risk signals.
  2. **Layer 2 (Quantized ONNX NLI, CPU):** Fast local entailment/contradiction scoring (`Xenova/nli-deberta-v3-small` for EN; `Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7` for multilingual/TR).
  3. **Layer 3 (Optional selective LLM Judge):** **OFF by default**; escalates only ambiguous gray-zone claims when explicitly enabled.
- **Zero-Docker SQLite & regression CI gate:** Thin `@trace` capture to `.veridiff/traces.db` and `eval diff` reporting faithfulness, contradiction rate, latency, cost, and `PASS -> FAIL` regressions.
- **Scientific evaluation protocol:** Programmatically guarded `dev`/`held-out test` split isolation (`RESERVED_TEST_SEEDS`), 5-way ablation matrix on `RAGTruth` / `HaluEval` plus a separate Turkish field test set, and explicit failure taxonomy.

See [ARCHITECTURE.md](ARCHITECTURE.md) for full technical contracts and the 3-layer pipeline diagram, and [ROADMAP.md](ROADMAP.md) for live `v0.1.x` version tracking and the queued `v0.2.x` backlog.

---

## Development Setup

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"

ruff check .
ruff format --check .
mypy src tests
pytest -v
```

---

## `v0.1.x` Sequential Roadmap

> Live commit hashes, coverage, audit gates, and the queued `v0.2.x` backlog are tracked in [ROADMAP.md](ROADMAP.md). Development advances strictly by patch version (`v0.1.0` → `v0.1.7`); `v0.2.0` begins only after `v0.1.7` is released.

| Version | Scope | Status |
| :--- | :--- | :--- |
| **`v0.1.0`** | Repo scaffold, strict schemas, leakage guards, architecture docs, CI | Completed |
| **`v0.1.1`** | Input ingestion (text/MD/JSON/PDF), claim splitter, BM25 retriever | Completed |
| **`v0.1.2`** | Layer 1 EN/TR numeric, date, and unit normalizer | Completed |
| **`v0.1.3`** | Layer 2 quantized ONNX NLI (EN + multilingual/TR) & RAM guard | Completed |
| **`v0.1.4`** | 3-layer decision engine, optional Layer 3 LLM judge, `verify()` SDK | Completed |
| **`v0.1.5`** | Local SQLite `@trace`, `--redact-pii`, CLI `eval diff` & CI exit gate | Completed |
| **`v0.1.6`** | FastAPI + embedded Split-Pane Web UI/UX (`veridiff ui`) | Completed |
| **`v0.1.7`** | `RAGTruth` / `HaluEval` / TR benchmark, 5-way ablation, failure taxonomy, public release | **Next** |

---

## License

MIT — see [LICENSE](LICENSE).
