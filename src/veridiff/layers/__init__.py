"""Verification layers package (populated across Phases 2-4).

Planned layers:
- Layer 1 (`numeric.py`): deterministic EN/TR numeric, date, percentage, and unit normalization.
- Layer 2 (`nli_onnx.py`): quantized ONNX Runtime NLI inference (EN DeBERTa / TR mDeBERTa).
- Layer 3 (`llm_judge.py`): optional selective LLM judge escalation (disabled by default).
"""
