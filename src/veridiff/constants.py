"""Shared constants and leakage-prevention guards for VeriDiff."""

from __future__ import annotations

from typing import Final

RESERVED_TEST_SEEDS: Final[frozenset[int]] = frozenset({42, 43, 44, 45})
DEFAULT_TAU_LOW: Final[float] = 0.35
DEFAULT_TAU_HIGH: Final[float] = 0.75
DEFAULT_MAX_RAM_MB: Final[int] = 500
DEFAULT_EN_NLI_MODEL: Final[str] = "Xenova/nli-deberta-v3-small"
DEFAULT_MULTI_NLI_MODEL: Final[str] = "Xenova/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
PROBABILITY_SUM_TOLERANCE: Final[float] = 1e-3


def assert_not_reserved_seed(seed: int) -> None:
    """Raise ValueError if a seed belongs to the locked held-out test suite."""
    if seed in RESERVED_TEST_SEEDS:
        reserved = ", ".join(str(s) for s in sorted(RESERVED_TEST_SEEDS))
        raise ValueError(
            f"Seed {seed} is reserved for held-out test evaluation ({reserved}). "
            "Use a distinct seed for dev/calibration runs to prevent data leakage."
        )
