"""Deterministic 100%-offline unit tests for Layer 2 ONNX NLI scorer and RAM guard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from veridiff import (
    EN_TASKSOURCE_NLI_SPEC,
    EvidenceSpan,
    LanguageProfile,
    ModelSpec,
    OnnxNliScorer,
    check_ram_budget,
    default_cache_dir,
    get_model_spec,
    get_peak_rss_mb,
    get_profile_defaults,
    is_model_cached,
    logits_to_nli_probabilities,
    parse_label_mapping,
    resolve_model_files,
)


class _FakeInput:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeSession:
    """Minimal ONNX InferenceSession test double returning controlled 3-class logits."""

    def __init__(
        self,
        logits_queue: list[np.ndarray[Any, np.dtype[np.float32]]],
        *,
        input_names: tuple[str, ...] = ("input_ids", "attention_mask", "token_type_ids"),
    ) -> None:
        self._input_names = input_names
        self._logits_queue = list(logits_queue)
        self.recorded_feeds: list[dict[str, np.ndarray[Any, np.dtype[np.int64]]]] = []

    def get_inputs(self) -> list[_FakeInput]:
        return [_FakeInput(name) for name in self._input_names]

    def run(
        self,
        _outputs: object,
        feed: dict[str, np.ndarray[Any, np.dtype[np.int64]]],
    ) -> list[np.ndarray[Any, np.dtype[np.float32]]]:
        self.recorded_feeds.append(feed)
        return [self._logits_queue.pop(0)]


def _build_in_memory_tokenizer() -> Tokenizer:
    vocab = {
        "[PAD]": 0,
        "[UNK]": 1,
        "returns": 2,
        "14": 3,
        "days": 4,
        "30": 5,
        "shipping": 6,
        "free": 7,
        "it": 8,
        "acme": 9,
        "policy": 10,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    tok.enable_truncation(max_length=32)
    tok.enable_padding(pad_id=0, pad_token="[PAD]")
    return tok


def test_get_model_spec_for_en_and_multilingual() -> None:
    en = get_model_spec(LanguageProfile.EN)
    en_acc = get_model_spec(LanguageProfile.EN_ACCURATE)
    multi = get_model_spec(LanguageProfile.MULTILINGUAL)
    assert "deberta-v3-small" in en.repo_id
    assert en_acc == EN_TASKSOURCE_NLI_SPEC
    assert "tasksource-nli" in en_acc.repo_id
    assert en_acc.onnx_filename == "onnx/model_quantized.onnx"
    assert en_acc.fallback_onnx_filename == "onnx/model_quantized.onnx"
    assert "mDeBERTa-v3-base" in multi.repo_id
    assert en.onnx_filename == "onnx/model_int8.onnx"
    assert en.fallback_onnx_filename == "onnx/model_quantized.onnx"

    assert get_profile_defaults(LanguageProfile.EN) == (0.35, 0.75, 2.5)
    assert get_profile_defaults(LanguageProfile.EN_ACCURATE) == (0.20, 0.45, 1.0)
    assert get_profile_defaults(LanguageProfile.MULTILINGUAL) == (0.10, 0.35, 1.0)

    assert OnnxNliScorer(language=LanguageProfile.EN)._temperature == pytest.approx(2.5)
    assert OnnxNliScorer(language=LanguageProfile.EN_ACCURATE)._temperature == pytest.approx(1.0)
    assert OnnxNliScorer(language=LanguageProfile.MULTILINGUAL)._temperature == pytest.approx(1.0)
    assert OnnxNliScorer(
        language=LanguageProfile.EN, model_spec=ModelSpec(repo_id="custom/nli")
    )._temperature == pytest.approx(1.0)
    assert OnnxNliScorer(
        language=LanguageProfile.EN, temperature=1.8
    )._temperature == pytest.approx(1.8)


def test_parse_label_mapping_en_and_multilingual_orderings(tmp_path: Path) -> None:
    en_cfg = tmp_path / "en_config.json"
    en_cfg.write_text(
        json.dumps({"id2label": {"0": "contradiction", "1": "entailment", "2": "neutral"}}),
        encoding="utf-8",
    )
    assert parse_label_mapping(en_cfg) == (1, 2, 0)

    tr_cfg = tmp_path / "tr_config.json"
    tr_cfg.write_text(
        json.dumps({"id2label": {"0": "entailment", "1": "neutral", "2": "contradiction"}}),
        encoding="utf-8",
    )
    assert parse_label_mapping(tr_cfg) == (0, 1, 2)

    label2id_cfg = tmp_path / "l2i_config.json"
    label2id_cfg.write_text(
        json.dumps({"label2id": {"ENTAILMENT": 2, "NEUTRAL": 0, "CONTRADICTION": 1}}),
        encoding="utf-8",
    )
    assert parse_label_mapping(label2id_cfg) == (2, 0, 1)

    bad_cfg = tmp_path / "bad_config.json"
    bad_cfg.write_text(json.dumps({"id2label": {"0": "entailment", "1": "neutral"}}), "utf-8")
    with pytest.raises(ValueError, match="missing required NLI labels"):
        parse_label_mapping(bad_cfg)


def test_logits_to_nli_probabilities_stability_and_mapping() -> None:
    # EN order: (entailment=1, neutral=2, contradiction=0)
    extreme = logits_to_nli_probabilities([1000.0, -1000.0, 0.0], (1, 2, 0))
    assert extreme.contradiction == pytest.approx(1.0)
    assert extreme.entailment == pytest.approx(0.0)
    assert extreme.neutral == pytest.approx(0.0)

    neg = logits_to_nli_probabilities([-3.0, -1.0, -2.0], (1, 2, 0))
    assert neg.entailment > neg.neutral > neg.contradiction
    assert neg.entailment + neg.neutral + neg.contradiction == pytest.approx(1.0)

    with pytest.raises(ValueError, match="1D logits array"):
        logits_to_nli_probabilities([1.0, 2.0], (0, 1, 2))


def test_ram_budget_helpers() -> None:
    peak = get_peak_rss_mb()
    assert peak > 0.0

    measured, ok = check_ram_budget(int(peak) + 512)
    assert ok is True
    assert measured > 0.0

    with pytest.warns(ResourceWarning, match="exceeded VeriDiff RAM budget"):
        _, ok_low = check_ram_budget(1)
    assert ok_low is False

    with pytest.raises(MemoryError, match="exceeded VeriDiff RAM budget"):
        check_ram_budget(1, strict=True)


def test_default_cache_dir_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    custom = tmp_path / "custom-cache"
    monkeypatch.setenv("VERIDIFF_CACHE_DIR", str(custom))
    assert default_cache_dir() == custom


def test_resolve_model_files_and_offline_cache_guards(tmp_path: Path) -> None:
    spec = ModelSpec(repo_id="local/test-nli")

    # Local model_dir using fallback model_quantized.onnx.
    model_dir = tmp_path / "model"
    (model_dir / "onnx").mkdir(parents=True)
    fallback_path = model_dir / "onnx" / "model_quantized.onnx"
    tok_path = model_dir / "tokenizer.json"
    cfg_path = model_dir / "config.json"
    fallback_path.write_bytes(b"fake-onnx")
    tok_path.write_text("{}", encoding="utf-8")
    cfg_path.write_text("{}", encoding="utf-8")

    resolved = resolve_model_files(spec, model_dir=model_dir)
    assert resolved.model_path == fallback_path
    assert resolved.tokenizer_path == tok_path
    assert resolved.config_path == cfg_path

    # Missing file inside model_dir raises FileNotFoundError.
    cfg_path.unlink()
    with pytest.raises(FileNotFoundError, match="Missing config file"):
        resolve_model_files(spec, model_dir=model_dir)

    # Empty cache dir with local_files_only=True fails offline without network calls.
    empty_cache = tmp_path / "empty-cache"
    empty_cache.mkdir()
    assert is_model_cached(spec, cache_dir=empty_cache) is False
    with pytest.raises(FileNotFoundError, match="local_files_only=True"):
        resolve_model_files(spec, cache_dir=empty_cache, local_files_only=True)


def test_scorer_batch_inference_and_optional_token_type_ids() -> None:
    tok = _build_in_memory_tokenizer()
    # Batch 1: 2 items (with token_type_ids)
    logits = np.asarray(
        [
            [0.1, 4.0, 0.2],  # entailment (index 1)
            [3.8, 0.1, 0.2],  # contradiction (index 0)
        ],
        dtype=np.float32,
    )
    fake_session = _FakeSession([logits], input_names=("input_ids", "attention_mask"))
    scorer = OnnxNliScorer(
        language=LanguageProfile.EN,
        temperature=1.0,
        _session=fake_session,
        _tokenizer=tok,
        _label_indices=(1, 2, 0),
    )

    assert scorer.is_loaded is True
    assert scorer.score_pairs(()) == ()

    results = scorer.score_pairs(
        [
            ("returns 14 days", "returns 14 days"),
            ("returns 14 days", "returns 30 days"),
        ],
        batch_size=4,
    )
    assert len(results) == 2
    assert results[0].entailment > 0.9
    assert results[1].contradiction > 0.9

    # token_type_ids must NOT be sent when the ONNX graph does not declare it.
    assert set(fake_session.recorded_feeds[0].keys()) == {"input_ids", "attention_mask"}
    assert fake_session.recorded_feeds[0]["input_ids"].dtype == np.int64
    assert fake_session.recorded_feeds[0]["input_ids"].shape[0] == 2


def test_scorer_score_claim_selects_most_decisive_span_and_context_manager() -> None:
    tok = _build_in_memory_tokenizer()
    logits_queue = [
        np.asarray([[0.1, 0.2, 3.5]], dtype=np.float32),  # span 0: neutral
        np.asarray([[4.2, 0.1, 0.1]], dtype=np.float32),  # span 1: strong contradiction
        np.asarray([[0.2, 2.0, 0.5]], dtype=np.float32),  # span 2: moderate entailment
    ]
    fake_session = _FakeSession(logits_queue)
    spans = (
        EvidenceSpan(source_id="d", text="shipping free", start_char=0, end_char=13),
        EvidenceSpan(source_id="d", text="returns 14 days", start_char=14, end_char=29),
        EvidenceSpan(source_id="d", text="acme policy", start_char=30, end_char=41),
    )

    with OnnxNliScorer(
        language=LanguageProfile.EN,
        temperature=1.0,
        _session=fake_session,
        _tokenizer=tok,
        _label_indices=(1, 2, 0),
    ) as scorer:
        assert scorer.score_claim("returns 30 days", ()) == (None, None)
        best_probs, best_idx = scorer.score_claim(
            "it 30 days",
            spans,
            context_prefix="acme returns",
        )
        assert best_idx == 1
        assert best_probs is not None
        assert best_probs.contradiction > 0.9
        # Default batch_size=1 guarantees deterministic per-span scoring.
        assert len(fake_session.recorded_feeds) == 3
        assert "token_type_ids" in fake_session.recorded_feeds[0]

    assert scorer.is_loaded is False


def test_scorer_constructor_and_batch_validation() -> None:
    with pytest.raises(ValueError, match="max_length"):
        OnnxNliScorer(max_length=8)
    with pytest.raises(ValueError, match="num_threads"):
        OnnxNliScorer(num_threads=0)
    with pytest.raises(ValueError, match="max_ram_mb"):
        OnnxNliScorer(max_ram_mb=64)

    scorer = OnnxNliScorer()
    with pytest.raises(ValueError, match="batch_size"):
        scorer.score_pairs([("a", "b")], batch_size=0)


def test_parse_label_mapping_negative_oob_and_label2id_fallback(tmp_path: Path) -> None:
    neg_cfg = tmp_path / "neg.json"
    neg_cfg.write_text(
        json.dumps({"id2label": {"-1": "entailment", "0": "neutral", "1": "contradiction"}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Label index must be >= 0"):
        parse_label_mapping(neg_cfg)

    # id2label has generic LABEL_0 names -> falls back to label2id.
    fallback_cfg = tmp_path / "fallback.json"
    fallback_cfg.write_text(
        json.dumps(
            {
                "id2label": {"0": "LABEL_0", "1": "LABEL_1", "2": "LABEL_2"},
                "label2id": {"entailment": 2, "neutral": 0, "contradiction": 1},
            }
        ),
        encoding="utf-8",
    )
    assert parse_label_mapping(fallback_cfg) == (2, 0, 1)

    with pytest.raises(ValueError, match="out of bounds"):
        logits_to_nli_probabilities([1.0, 2.0, 3.0], (0, 1, 5))

    with pytest.raises(ValueError, match="finite"):
        logits_to_nli_probabilities([1.0, float("nan"), 0.0], (0, 1, 2))

    # Temperature scaling > 1 softens overconfident probabilities while preserving argmax.
    sharp = logits_to_nli_probabilities([4.0, 0.5, 0.2], (0, 1, 2), temperature=1.0)
    soft = logits_to_nli_probabilities([4.0, 0.5, 0.2], (0, 1, 2), temperature=2.5)
    assert soft.entailment < sharp.entailment
    assert soft.entailment > soft.neutral > soft.contradiction
    for bad_t in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="temperature"):
            logits_to_nli_probabilities([1.0, 0.0, 0.0], (0, 1, 2), temperature=bad_t)
        with pytest.raises(ValueError, match="temperature"):
            OnnxNliScorer(temperature=bad_t)


def test_resolve_model_files_cache_first_and_error_message(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = ModelSpec(repo_id="local/cache-first")
    calls: list[bool] = []

    def _fake_download(
        repo_id: str,
        filename: str,
        cache_dir: str,
        local_files_only: bool,
    ) -> str:
        calls.append(local_files_only)
        path = tmp_path / Path(filename).name
        path.write_bytes(b"ok")
        return str(path)

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _fake_download)
    resolved = resolve_model_files(spec, cache_dir=tmp_path, local_files_only=False)
    assert resolved.model_path.exists()
    # Must resolve strictly from cache first without making any network call.
    assert calls and all(flag is True for flag in calls)

    # Network-mode error must NOT falsely claim local_files_only=True.
    from huggingface_hub.errors import EntryNotFoundError

    def _missing_download(
        repo_id: str,
        filename: str,
        cache_dir: str,
        local_files_only: bool,
    ) -> str:
        raise EntryNotFoundError("not found")

    monkeypatch.setattr("huggingface_hub.hf_hub_download", _missing_download)
    with pytest.raises(FileNotFoundError, match="Hugging Face Hub"):
        resolve_model_files(spec, cache_dir=tmp_path, local_files_only=False)


def test_selective_context_injection_and_score_claim_spans() -> None:
    tok = _build_in_memory_tokenizer()
    logits_queue = [
        np.asarray([[0.1, 4.0, 0.1]], dtype=np.float32),  # span 0: entailment
        np.asarray([[4.0, 0.1, 0.1]], dtype=np.float32),  # span 1: contradiction
    ]
    fake_session = _FakeSession(logits_queue)
    scorer = OnnxNliScorer(
        language=LanguageProfile.EN,
        temperature=1.0,
        _session=fake_session,
        _tokenizer=tok,
        _label_indices=(1, 2, 0),
    )

    # Self-contained claim must NOT prepend context_prefix (prevents false-premise poisoning).
    all_probs = scorer.score_claim_spans(
        "acme policy",
        ("acme policy", "returns 30 days"),
        context_prefix="returns 14 days",
    )
    assert len(all_probs) == 2
    assert all_probs[0].entailment > 0.9
    assert all_probs[1].contradiction > 0.9
    # Verify "returns" (token id 2 from context_prefix) was NOT injected.
    assert 2 not in fake_session.recorded_feeds[0]["input_ids"][0].tolist()

    # Pronoun claim ("it 30 days") MUST prepend context_prefix automatically.
    fake_session2 = _FakeSession([np.asarray([[0.1, 3.5, 0.2]], dtype=np.float32)])
    scorer2 = OnnxNliScorer(
        language=LanguageProfile.EN,
        _session=fake_session2,
        _tokenizer=tok,
        _label_indices=(1, 2, 0),
    )
    single = scorer2.score_claim_spans(
        "it 30 days",
        ("acme policy",),
        context_prefix="returns 14 days",
    )
    assert len(single) == 1
    assert 2 in fake_session2.recorded_feeds[0]["input_ids"][0].tolist()
    assert scorer2.model_id == "Xenova/nli-deberta-v3-small"


def test_scorer_load_rolls_back_state_on_strict_ram_memory_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_dir = tmp_path / "model"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "onnx" / "model_int8.onnx").write_bytes(b"fake")
    tok = _build_in_memory_tokenizer()
    tok.save(str(model_dir / "tokenizer.json"))
    (model_dir / "config.json").write_text(
        json.dumps({"id2label": {"0": "contradiction", "1": "entailment", "2": "neutral"}}),
        encoding="utf-8",
    )

    class _DummyOrtSession:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput("input_ids"), _FakeInput("attention_mask")]

    monkeypatch.setattr("onnxruntime.InferenceSession", _DummyOrtSession)
    monkeypatch.setattr(
        "veridiff.layers.nli_onnx.check_ram_budget",
        lambda *_a, **_kw: (_ for _ in ()).throw(MemoryError("RAM limit exceeded")),
    )

    scorer = OnnxNliScorer(model_dir=model_dir, strict_ram_guard=True)
    with pytest.raises(MemoryError, match="RAM limit exceeded"):
        scorer.load()
    assert scorer.is_loaded is False
