"""Layer 2: local CPU quantized INT8 ONNX NLI scorer with cache and RAM budget guards."""

from __future__ import annotations

import gc
import json
import os
import resource
import sys
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt

from veridiff.constants import (
    DEFAULT_EN_NLI_MODEL,
    DEFAULT_MAX_RAM_MB,
    DEFAULT_MULTI_NLI_MODEL,
)
from veridiff.schemas import EvidenceSpan, LanguageProfile, NliProbabilities

_REQUIRED_LABELS = ("entailment", "neutral", "contradiction")


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Descriptor identifying a quantized ONNX NLI model repository and its files."""

    repo_id: str
    onnx_filename: str = "onnx/model_int8.onnx"
    fallback_onnx_filename: str = "onnx/model_quantized.onnx"
    tokenizer_filename: str = "tokenizer.json"
    config_filename: str = "config.json"
    max_length: int = 512


@dataclass(frozen=True, slots=True)
class ResolvedModelFiles:
    """Verified local filesystem paths for an ONNX NLI model."""

    repo_id: str
    model_path: Path
    tokenizer_path: Path
    config_path: Path


def get_model_spec(language: LanguageProfile) -> ModelSpec:
    """Return the default quantized INT8 ONNX NLI model specification for ``language``."""
    if language is LanguageProfile.MULTILINGUAL:
        return ModelSpec(repo_id=DEFAULT_MULTI_NLI_MODEL)
    return ModelSpec(repo_id=DEFAULT_EN_NLI_MODEL)


def default_cache_dir() -> Path:
    """Return the local VeriDiff model cache directory, honoring ``VERIDIFF_CACHE_DIR``."""
    env_override = os.environ.get("VERIDIFF_CACHE_DIR")
    if env_override:
        return Path(env_override).expanduser()
    return Path.home() / ".cache" / "veridiff" / "models"


def _resolve_from_model_dir(spec: ModelSpec, model_dir: Path) -> ResolvedModelFiles:
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory does not exist: '{model_dir}'.")

    onnx_candidates = (
        model_dir / spec.onnx_filename,
        model_dir / Path(spec.onnx_filename).name,
        model_dir / spec.fallback_onnx_filename,
        model_dir / Path(spec.fallback_onnx_filename).name,
    )
    model_path = next((p for p in onnx_candidates if p.is_file()), None)
    if model_path is None:
        raise FileNotFoundError(
            f"No ONNX model file found in '{model_dir}' "
            f"(checked {spec.onnx_filename} and {spec.fallback_onnx_filename})."
        )

    tokenizer_path = model_dir / spec.tokenizer_filename
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"Missing tokenizer file: '{tokenizer_path}'.")

    config_path = model_dir / spec.config_filename
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing config file: '{config_path}'.")

    return ResolvedModelFiles(
        repo_id=spec.repo_id,
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        config_path=config_path,
    )


def resolve_model_files(
    spec: ModelSpec,
    *,
    cache_dir: Path | None = None,
    model_dir: Path | None = None,
    local_files_only: bool = False,
) -> ResolvedModelFiles:
    """Resolve ONNX model, tokenizer, and config paths locally or via Hugging Face Hub."""
    if model_dir is not None:
        return _resolve_from_model_dir(spec, model_dir)

    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    target_dir = cache_dir if cache_dir is not None else default_cache_dir()
    if not local_files_only:
        target_dir.mkdir(parents=True, exist_ok=True)

    try:
        try:
            model_str = hf_hub_download(
                repo_id=spec.repo_id,
                filename=spec.onnx_filename,
                cache_dir=str(target_dir),
                local_files_only=local_files_only,
            )
        except (EntryNotFoundError, LocalEntryNotFoundError):
            model_str = hf_hub_download(
                repo_id=spec.repo_id,
                filename=spec.fallback_onnx_filename,
                cache_dir=str(target_dir),
                local_files_only=local_files_only,
            )

        tokenizer_str = hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.tokenizer_filename,
            cache_dir=str(target_dir),
            local_files_only=local_files_only,
        )
        config_str = hf_hub_download(
            repo_id=spec.repo_id,
            filename=spec.config_filename,
            cache_dir=str(target_dir),
            local_files_only=local_files_only,
        )
    except (EntryNotFoundError, LocalEntryNotFoundError) as exc:
        raise FileNotFoundError(
            f"Model '{spec.repo_id}' is not available in cache '{target_dir}' "
            "with local_files_only=True."
        ) from exc

    return ResolvedModelFiles(
        repo_id=spec.repo_id,
        model_path=Path(model_str),
        tokenizer_path=Path(tokenizer_str),
        config_path=Path(config_str),
    )


def is_model_cached(spec: ModelSpec, *, cache_dir: Path | None = None) -> bool:
    """Return True if all required files for ``spec`` are already cached locally."""
    try:
        resolve_model_files(spec, cache_dir=cache_dir, local_files_only=True)
    except FileNotFoundError:
        return False
    return True


def parse_label_mapping(config_path: Path) -> tuple[int, int, int]:
    """Parse ``config.json`` and return ``(entailment_idx, neutral_idx, contradiction_idx)``."""
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise ValueError(f"Expected JSON object in '{config_path}'.")

    label_to_idx: dict[str, int] = {}
    id2label = raw.get("id2label")
    if isinstance(id2label, Mapping):
        for key, value in id2label.items():
            if not isinstance(value, str):
                continue
            try:
                idx = int(key)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid id2label key '{key}' in '{config_path}'.") from exc
            label_to_idx[value.strip().lower()] = idx
    elif isinstance(raw.get("label2id"), Mapping):
        label2id = raw["label2id"]
        for key, value in label2id.items():
            if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, int):
                continue
            label_to_idx[key.strip().lower()] = value

    missing = [name for name in _REQUIRED_LABELS if name not in label_to_idx]
    if missing:
        raise ValueError(
            f"Config '{config_path}' is missing required NLI labels: {', '.join(missing)}."
        )

    entail_idx = label_to_idx["entailment"]
    neutral_idx = label_to_idx["neutral"]
    contradict_idx = label_to_idx["contradiction"]
    if len({entail_idx, neutral_idx, contradict_idx}) != 3:
        raise ValueError(f"Config '{config_path}' has duplicate NLI label indices.")

    return entail_idx, neutral_idx, contradict_idx


def logits_to_nli_probabilities(
    logits: Sequence[float] | npt.NDArray[np.floating[Any]],
    label_indices: tuple[int, int, int],
) -> NliProbabilities:
    """Apply numerically stable softmax to 3-class logits and map to ``NliProbabilities``."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 3:
        raise ValueError(f"Expected 1D logits array with >= 3 classes, got shape {arr.shape}.")

    shifted = arr - float(np.max(arr))
    exp_vals = np.exp(shifted)
    denom = float(np.sum(exp_vals))
    if denom <= 0.0 or not np.isfinite(denom):
        raise ValueError("Failed to compute finite softmax denominator from logits.")
    probs = exp_vals / denom

    entail_idx, neutral_idx, contradict_idx = label_indices
    return NliProbabilities(
        entailment=float(np.clip(probs[entail_idx], 0.0, 1.0)),
        neutral=float(np.clip(probs[neutral_idx], 0.0, 1.0)),
        contradiction=float(np.clip(probs[contradict_idx], 0.0, 1.0)),
    )


def get_peak_rss_mb() -> float:
    """Return process peak resident set size in MiB across macOS and Linux."""
    ru_maxrss = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    if sys.platform == "darwin":
        return ru_maxrss / (1024.0 * 1024.0)
    return ru_maxrss / 1024.0


def check_ram_budget(
    max_ram_mb: int = DEFAULT_MAX_RAM_MB,
    *,
    strict: bool = False,
) -> tuple[float, bool]:
    """Check current peak RSS against ``max_ram_mb`` budget; warn or raise on overrun."""
    peak_mb = get_peak_rss_mb()
    within_budget = peak_mb <= float(max_ram_mb)
    if not within_budget:
        message = (
            f"Peak RSS ({peak_mb:.1f} MB) exceeded VeriDiff RAM budget ({max_ram_mb} MB). "
            "Consider closing unused sessions or switching to a smaller quantized model."
        )
        if strict:
            raise MemoryError(message)
        warnings.warn(message, ResourceWarning, stacklevel=2)
    return peak_mb, within_budget


def _resolve_pad_token(tokenizer: Any, config_path: Path) -> tuple[int, str]:
    pad_id = 0
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        cfg = {}
    if isinstance(cfg, Mapping) and isinstance(cfg.get("pad_token_id"), int):
        pad_id = cfg["pad_token_id"]

    for candidate in ("[PAD]", "<pad>"):
        tok_id = tokenizer.token_to_id(candidate)
        if isinstance(tok_id, int):
            return tok_id, candidate

    decoded = tokenizer.id_to_token(pad_id)
    if isinstance(decoded, str) and decoded:
        return pad_id, decoded
    return pad_id, "[PAD]"


class OnnxNliScorer:
    """CPU-only quantized INT8 ONNX Runtime NLI scorer with lazy loading and RAM guard."""

    def __init__(
        self,
        *,
        language: LanguageProfile = LanguageProfile.EN,
        model_spec: ModelSpec | None = None,
        cache_dir: Path | None = None,
        model_dir: Path | None = None,
        local_files_only: bool = False,
        max_length: int = 512,
        num_threads: int = 2,
        max_ram_mb: int = DEFAULT_MAX_RAM_MB,
        strict_ram_guard: bool = False,
        _session: Any = None,
        _tokenizer: Any = None,
        _label_indices: tuple[int, int, int] | None = None,
    ) -> None:
        if max_length < 16:
            raise ValueError(f"max_length must be >= 16, got {max_length}.")
        if num_threads < 1:
            raise ValueError(f"num_threads must be >= 1, got {num_threads}.")
        if max_ram_mb < 128:
            raise ValueError(f"max_ram_mb must be >= 128, got {max_ram_mb}.")

        self._spec = model_spec if model_spec is not None else get_model_spec(language)
        self._cache_dir = cache_dir
        self._model_dir = model_dir
        self._local_files_only = local_files_only
        self._max_length = min(max_length, self._spec.max_length)
        self._num_threads = num_threads
        self._max_ram_mb = max_ram_mb
        self._strict_ram_guard = strict_ram_guard

        self._session: Any = _session
        self._tokenizer: Any = _tokenizer
        self._label_indices: tuple[int, int, int] | None = _label_indices
        self._input_names: frozenset[str] | None = None
        if _session is not None:
            self._input_names = frozenset(inp.name for inp in _session.get_inputs())

    @property
    def model_id(self) -> str:
        """Return the Hugging Face repo ID backing this scorer."""
        return self._spec.repo_id

    @property
    def is_loaded(self) -> bool:
        """Return True when the ONNX session, tokenizer, and label map are ready."""
        return (
            self._session is not None
            and self._tokenizer is not None
            and self._label_indices is not None
        )

    def load(self) -> None:
        """Lazily load tokenizer, label mapping, and CPU ONNX Runtime session."""
        if self.is_loaded:
            return

        import onnxruntime as ort
        from tokenizers import Tokenizer

        files = resolve_model_files(
            self._spec,
            cache_dir=self._cache_dir,
            model_dir=self._model_dir,
            local_files_only=self._local_files_only,
        )
        label_indices = parse_label_mapping(files.config_path)

        # Load ONNX session FIRST and collect temporary protobuf allocations before
        # loading tokenizer.json so their transient spikes do not stack above 500 MB.
        sess_options = ort.SessionOptions()
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        sess_options.enable_mem_pattern = False
        sess_options.enable_cpu_mem_arena = False
        sess_options.intra_op_num_threads = min(self._num_threads, os.cpu_count() or 2)
        sess_options.inter_op_num_threads = 1

        session = ort.InferenceSession(
            str(files.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        gc.collect()

        tokenizer = Tokenizer.from_file(str(files.tokenizer_path))
        tokenizer.enable_truncation(max_length=self._max_length)
        pad_id, pad_token = _resolve_pad_token(tokenizer, files.config_path)
        tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        self._tokenizer = tokenizer
        self._session = session
        self._label_indices = label_indices
        self._input_names = frozenset(inp.name for inp in session.get_inputs())
        check_ram_budget(self._max_ram_mb, strict=self._strict_ram_guard)

    def score_pairs(
        self,
        pairs: Sequence[tuple[str, str]],
        *,
        # Default batch_size=1 keeps DynamicQuantizeLinear activation scales per-pair
        # so probabilities are 100% deterministic and independent of neighboring items.
        batch_size: int = 1,
    ) -> tuple[NliProbabilities, ...]:
        """Score a batch of ``(premise, hypothesis)`` pairs into normalized NLI probabilities."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if not pairs:
            return ()

        self.load()
        assert self._tokenizer is not None
        assert self._session is not None
        assert self._label_indices is not None
        if self._input_names is None:
            self._input_names = frozenset(inp.name for inp in self._session.get_inputs())

        results: list[NliProbabilities] = []
        for start in range(0, len(pairs), batch_size):
            batch = list(pairs[start : start + batch_size])
            encodings = self._tokenizer.encode_batch(batch)

            feed: dict[str, npt.NDArray[np.int64]] = {}
            if "input_ids" in self._input_names:
                feed["input_ids"] = np.asarray([enc.ids for enc in encodings], dtype=np.int64)
            if "attention_mask" in self._input_names:
                feed["attention_mask"] = np.asarray(
                    [enc.attention_mask for enc in encodings], dtype=np.int64
                )
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.asarray(
                    [enc.type_ids for enc in encodings], dtype=np.int64
                )

            raw_output = self._session.run(None, feed)[0]
            logits_batch = np.asarray(raw_output, dtype=np.float64)
            if logits_batch.ndim != 2 or logits_batch.shape[0] != len(batch):
                raise ValueError(
                    f"Unexpected ONNX output shape {logits_batch.shape} for batch of {len(batch)}."
                )

            for row in logits_batch:
                results.append(logits_to_nli_probabilities(row, self._label_indices))

        return tuple(results)

    def score_pair(self, premise: str, hypothesis: str) -> NliProbabilities:
        """Score a single ``(premise, hypothesis)`` pair."""
        return self.score_pairs(((premise, hypothesis),), batch_size=1)[0]

    def score_claim(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
    ) -> tuple[NliProbabilities | None, int | None]:
        """Score a claim against evidence spans and return the most decisive span result."""
        if not evidence_spans:
            return None, None

        hypothesis = (
            f"{context_prefix.strip()} {claim_text.strip()}"
            if context_prefix and context_prefix.strip()
            else claim_text
        )
        pairs = [
            (item.text if isinstance(item, EvidenceSpan) else item, hypothesis)
            for item in evidence_spans
        ]
        all_probs = self.score_pairs(pairs)

        best_idx = 0
        best_decisive = -1.0
        for idx, probs in enumerate(all_probs):
            decisive = max(probs.entailment, probs.contradiction)
            if decisive > best_decisive:
                best_decisive = decisive
                best_idx = idx

        return all_probs[best_idx], best_idx

    def close(self) -> None:
        """Release the ONNX session and tokenizer references to free memory."""
        self._session = None
        self._tokenizer = None
        self._label_indices = None
        self._input_names = None

    def __enter__(self) -> OnnxNliScorer:
        self.load()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()
