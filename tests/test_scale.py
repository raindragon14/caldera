"""Tests for exact O(T log T) Rousseeuw-Croux Qn scale and DegenerateColumnScaleError."""

from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from caldera import DegenerateColumnScaleError
from caldera.scale import qn_scale, qn_scale_bruteforce, qn_scale_fast, standardize_qn


@pytest.mark.parametrize("n_obs", [10, 64, 65, 150, 250])
def test_qn_parity_fixed_sizes(n_obs: int) -> None:
    rng = np.random.default_rng(100 + n_obs)
    x_norm = rng.standard_normal(n_obs)
    x_heavy = rng.standard_t(3, size=n_obs) * 17.5 - 3.2
    x_ties = rng.integers(-6, 7, size=n_obs).astype(np.float64) * 0.25

    for arr in (x_norm, x_heavy, x_ties):
        fast = qn_scale_fast(arr)
        brute = qn_scale_bruteforce(arr)
        assert abs(fast - brute) < 1e-12
        assert abs(qn_scale(arr) - brute) < 1e-12


@given(
    values=st.lists(
        st.floats(min_value=-1e4, max_value=1e4, allow_nan=False, allow_infinity=False),
        min_size=6,
        max_size=140,
    )
)
@settings(max_examples=40, deadline=None)
def test_qn_parity_hypothesis(values: list[float]) -> None:
    arr = np.asarray(values, dtype=np.float64)
    fast = qn_scale_fast(arr)
    brute = qn_scale_bruteforce(arr)
    assert abs(fast - brute) < 1e-12


def test_degenerate_column_scale_raises() -> None:
    rng = np.random.default_rng(42)
    x_mat = rng.standard_normal((20, 4))
    x_mat[:, 2] = 3.14  # zero dispersion
    with pytest.raises(DegenerateColumnScaleError):
        standardize_qn(x_mat)
