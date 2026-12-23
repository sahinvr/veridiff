"""Layer 2: local CPU quantized INT8 ONNX NLI scorer with cache and RAM budget guards."""

from __future__ import annotations

import gc
import json
import math
import os
import re
import resource
import sys
import unicodedata
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any

import numpy as np
import numpy.typing as npt

from veridiff.constants import (
    DEFAULT_EN_ACCURATE_NLI_MODEL,
    DEFAULT_EN_ACCURATE_TAU_HIGH,
    DEFAULT_EN_ACCURATE_TAU_LOW,
    DEFAULT_EN_NLI_MODEL,
    DEFAULT_EN_TEMPERATURE,
    DEFAULT_MAX_RAM_MB,
    DEFAULT_MULTI_NLI_MODEL,
    DEFAULT_MULTI_TAU_HIGH,
    DEFAULT_MULTI_TAU_LOW,
    DEFAULT_TAU_HIGH,
    DEFAULT_TAU_LOW,
)
from veridiff.schemas import EvidenceSpan, LanguageProfile, NliProbabilities

_REQUIRED_LABELS = ("entailment", "neutral", "contradiction")

# Unresolved pronouns / demonstratives that justify prepending context_prefix into NLI hypothesis.
_ANAPHORA_RE = re.compile(
    r"(?<![a-zçğıöşü])(?:"
    r"it|its|they|their|them|he|his|she|her|this|that|these|those|"
    r"bu|şu|bunlar|şunlar|onlar|bunun|onun"
    r")(?![a-zçğıöşü])"
    r"|^(?:o)(?![a-zçğıöşü])",
    re.UNICODE,
)


def _needs_context(claim_text: str) -> bool:
    """Return True when ``claim_text`` contains unresolved pronouns or demonstratives."""
    nfc = unicodedata.normalize("NFC", claim_text.strip())
    lowered = nfc.replace("İ", "i").lower().replace("\u0307", "")
    return _ANAPHORA_RE.search(lowered) is not None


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


EN_TASKSOURCE_NLI_SPEC = ModelSpec(
    repo_id=DEFAULT_EN_ACCURATE_NLI_MODEL,
    onnx_filename="onnx/model_quantized.onnx",
    fallback_onnx_filename="onnx/model_quantized.onnx",
)
EN_MNLI_FEVER_ANLI_SPEC = ModelSpec(
    repo_id="Xenova/DeBERTa-v3-base-mnli-fever-anli",
    onnx_filename="onnx/model_quantized.onnx",
    fallback_onnx_filename="onnx/model_quantized.onnx",
)


def get_model_spec(language: LanguageProfile) -> ModelSpec:
    """Return the default quantized ONNX NLI model specification for ``language``."""
    if language is LanguageProfile.EN_ACCURATE:
        return EN_TASKSOURCE_NLI_SPEC
    if language is LanguageProfile.MULTILINGUAL:
        return ModelSpec(repo_id=DEFAULT_MULTI_NLI_MODEL)
    return ModelSpec(repo_id=DEFAULT_EN_NLI_MODEL)


def get_profile_defaults(language: LanguageProfile) -> tuple[float, float, float]:
    """Return dev-calibrated ``(tau_low, tau_high, temperature)`` defaults for ``language``."""
    if language is LanguageProfile.EN_ACCURATE:
        return (DEFAULT_EN_ACCURATE_TAU_LOW, DEFAULT_EN_ACCURATE_TAU_HIGH, 1.0)
    if language is LanguageProfile.MULTILINGUAL:
        return (DEFAULT_MULTI_TAU_LOW, DEFAULT_MULTI_TAU_HIGH, 1.0)
    return (DEFAULT_TAU_LOW, DEFAULT_TAU_HIGH, DEFAULT_EN_TEMPERATURE)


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


def _download_from_hub(
    spec: ModelSpec,
    target_dir: Path,
    *,
    local_files_only: bool,
) -> ResolvedModelFiles:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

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
        if local_files_only:
            raise FileNotFoundError(
                f"Model '{spec.repo_id}' is not available in cache '{target_dir}' "
                "with local_files_only=True."
            ) from exc
        raise FileNotFoundError(
            f"Required files for model '{spec.repo_id}' could not be retrieved "
            "from Hugging Face Hub."
        ) from exc

    return ResolvedModelFiles(
        repo_id=spec.repo_id,
        model_path=Path(model_str),
        tokenizer_path=Path(tokenizer_str),
        config_path=Path(config_str),
    )


def resolve_model_files(
    spec: ModelSpec,
    *,
    cache_dir: Path | None = None,
    model_dir: Path | None = None,
    local_files_only: bool = False,
) -> ResolvedModelFiles:
    """Resolve model files cache-first so cached models never make outbound HTTP requests."""
    if model_dir is not None:
        return _resolve_from_model_dir(spec, model_dir)

    target_dir = cache_dir if cache_dir is not None else default_cache_dir()

    # Always check the local cache first to honor the zero-network-once-cached contract.
    try:
        return _download_from_hub(spec, target_dir, local_files_only=True)
    except FileNotFoundError:
        if local_files_only:
            raise

    return _download_from_hub(spec, target_dir, local_files_only=False)


def is_model_cached(
    spec: ModelSpec,
    *,
    cache_dir: Path | None = None,
    model_dir: Path | None = None,
) -> bool:
    """Return True if all required files for ``spec`` are already available locally."""
    try:
        resolve_model_files(
            spec,
            cache_dir=cache_dir,
            model_dir=model_dir,
            local_files_only=True,
        )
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
            if idx < 0:
                raise ValueError(f"Label index must be >= 0, got {idx} in '{config_path}'.")
            label_to_idx[value.strip().lower()] = idx

    # Fall back to label2id when id2label is absent or does not contain all 3 required labels.
    if not all(name in label_to_idx for name in _REQUIRED_LABELS) and isinstance(
        raw.get("label2id"), Mapping
    ):
        label2id = raw["label2id"]
        for key, value in label2id.items():
            if not isinstance(key, str) or isinstance(value, bool) or not isinstance(value, int):
                continue
            if value < 0:
                raise ValueError(f"Label index must be >= 0, got {value} in '{config_path}'.")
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
    *,
    temperature: float = 1.0,
) -> NliProbabilities:
    """Apply temperature-scaled stable softmax to 3-class logits and map to probabilities."""
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0.0, got {temperature}.")

    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 1 or arr.shape[0] < 3:
        raise ValueError(f"Expected 1D logits array with >= 3 classes, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Logits must contain only finite values.")

    for idx in label_indices:
        if idx < 0 or idx >= arr.shape[0]:
            raise ValueError(
                f"Label index {idx} is out of bounds for logits length {arr.shape[0]}."
            )

    shifted = (arr - float(np.max(arr))) / float(temperature)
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
    if isinstance(cfg, Mapping):
        raw_pad_id = cfg.get("pad_token_id")
        if isinstance(raw_pad_id, int) and not isinstance(raw_pad_id, bool):
            pad_id = raw_pad_id

    for candidate in ("[PAD]", "<pad>"):
        tok_id = tokenizer.token_to_id(candidate)
        if isinstance(tok_id, int):
            return tok_id, candidate

    decoded = tokenizer.id_to_token(pad_id)
    if isinstance(decoded, str) and decoded:
        return pad_id, decoded
    return pad_id, "[PAD]"


class OnnxNliScorer:
    """CPU-only quantized INT8 ONNX Runtime NLI scorer with lazy loading and RAM guard.

    Note: ``score_pairs`` defaults to ``batch_size=1`` because dynamic INT8 activation
    quantization computes per-batch scales across mixed inputs. Callers sharing one
    scorer instance across threads (e.g. FastAPI) should serialize inference calls.
    """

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
        temperature: float | None = None,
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

        if temperature is None:
            resolved_temperature = get_profile_defaults(language)[2] if model_spec is None else 1.0
        else:
            resolved_temperature = temperature
        if not math.isfinite(resolved_temperature) or resolved_temperature <= 0.0:
            raise ValueError(f"temperature must be finite and > 0.0, got {resolved_temperature}.")

        self._spec = model_spec if model_spec is not None else get_model_spec(language)
        self._cache_dir = cache_dir
        self._model_dir = model_dir
        self._local_files_only = local_files_only
        self._max_length = min(max_length, self._spec.max_length)
        self._num_threads = num_threads
        self._max_ram_mb = max_ram_mb
        self._strict_ram_guard = strict_ram_guard
        self._temperature = float(resolved_temperature)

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
        """Lazily load session, tokenizer, and label map while honoring RAM budget guards."""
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

        session: Any = ort.InferenceSession(
            str(files.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        gc.collect()

        tokenizer: Any = Tokenizer.from_file(str(files.tokenizer_path))
        tokenizer.enable_truncation(max_length=self._max_length)
        pad_id, pad_token = _resolve_pad_token(tokenizer, files.config_path)
        tokenizer.enable_padding(pad_id=pad_id, pad_token=pad_token)

        try:
            check_ram_budget(self._max_ram_mb, strict=self._strict_ram_guard)
        except MemoryError:
            # Release local references before propagating so is_loaded stays False cleanly.
            del session
            del tokenizer
            gc.collect()
            raise

        self._tokenizer = tokenizer
        self._session = session
        self._label_indices = label_indices
        self._input_names = frozenset(inp.name for inp in session.get_inputs())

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
                results.append(
                    logits_to_nli_probabilities(
                        row, self._label_indices, temperature=self._temperature
                    )
                )

        return tuple(results)

    def score_pair(self, premise: str, hypothesis: str) -> NliProbabilities:
        """Score a single ``(premise, hypothesis)`` pair."""
        return self.score_pairs(((premise, hypothesis),), batch_size=1)[0]

    def score_claim_spans(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
        use_context: bool | None = None,
    ) -> tuple[NliProbabilities, ...]:
        """Score a claim against every evidence span, injecting context selectively."""
        if not evidence_spans:
            return ()

        clean_claim = claim_text.strip()
        should_use_context = use_context if use_context is not None else _needs_context(clean_claim)
        if should_use_context and context_prefix and context_prefix.strip():
            hypothesis = f"{context_prefix.strip()} {clean_claim}"
        else:
            hypothesis = clean_claim

        pairs = [
            (item.text if isinstance(item, EvidenceSpan) else item, hypothesis)
            for item in evidence_spans
        ]
        return self.score_pairs(pairs)

    def score_claim(
        self,
        claim_text: str,
        evidence_spans: Sequence[EvidenceSpan] | Sequence[str],
        *,
        context_prefix: str | None = None,
        use_context: bool | None = None,
    ) -> tuple[NliProbabilities | None, int | None]:
        """Score a claim against evidence spans and return the most decisive span result."""
        all_probs = self.score_claim_spans(
            claim_text,
            evidence_spans,
            context_prefix=context_prefix,
            use_context=use_context,
        )
        if not all_probs:
            return None, None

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
