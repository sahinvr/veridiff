"""Tests for shared constants and held-out seed leakage guards."""

from __future__ import annotations

import pytest

from veridiff.constants import (
    DEFAULT_EN_NLI_MODEL,
    DEFAULT_MAX_RAM_MB,
    DEFAULT_MULTI_NLI_MODEL,
    DEFAULT_TAU_HIGH,
    DEFAULT_TAU_LOW,
    RESERVED_TEST_SEEDS,
    assert_not_reserved_seed,
)


def test_reserved_test_seeds_locked() -> None:
    assert frozenset({42, 43, 44, 45}) == RESERVED_TEST_SEEDS


@pytest.mark.parametrize("seed", sorted(RESERVED_TEST_SEEDS))
def test_assert_not_reserved_seed_rejects_held_out_seeds(seed: int) -> None:
    with pytest.raises(ValueError, match="reserved for held-out test evaluation"):
        assert_not_reserved_seed(seed)


@pytest.mark.parametrize("seed", [0, 7, 100, 200, 2026])
def test_assert_not_reserved_seed_allows_dev_seeds(seed: int) -> None:
    assert_not_reserved_seed(seed)


def test_default_constants_respect_hardware_and_threshold_contracts() -> None:
    assert 0.0 <= DEFAULT_TAU_LOW < DEFAULT_TAU_HIGH <= 1.0
    assert DEFAULT_MAX_RAM_MB == 500
    assert "deberta-v3-small" in DEFAULT_EN_NLI_MODEL
    assert "mDeBERTa-v3-base" in DEFAULT_MULTI_NLI_MODEL
