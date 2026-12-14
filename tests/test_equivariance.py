"""Tests for exact diagonal scale equivariance (Proposition 3)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from hypothesis import given, settings
from hypothesis import strategies as st

from caldera import TRTM, TRTMOr


@given(
    scales=st.lists(
        st.floats(min_value=0.01, max_value=100.0, allow_nan=False, allow_infinity=False),
        min_size=8,
        max_size=8,
    )
)
@settings(max_examples=15, deadline=None)
def test_exact_diagonal_scale_equivariance_trtm(scales: list[float]) -> None:
    rng = np.random.default_rng(77)
    x_mat = rng.standard_t(3, size=(24, 8))
    c_vec = np.asarray(scales, dtype=np.float64)
    x_scaled = x_mat * c_vec[None, :]

    base = TRTM().fit(x_mat)
    scaled = TRTM().fit(x_scaled)

    assert base.correlation_ is not None and scaled.correlation_ is not None
    assert base.covariance_ is not None and scaled.covariance_ is not None
    assert base.alpha_ == scaled.alpha_

    corr_err = float(np.max(np.abs(scaled.correlation_ - base.correlation_)))
    expected_cov = (c_vec[:, None] * base.covariance_) * c_vec[None, :]
    cov_err = float(np.max(np.abs(scaled.covariance_ - expected_cov)))

    assert corr_err < 1e-9
    assert cov_err < 1e-9


def test_exact_diagonal_scale_equivariance_trtm_or() -> None:
    rng = np.random.default_rng(88)
    x_mat = rng.standard_t(3, size=(30, 10))
    c_vec = np.geomspace(0.01, 100.0, 10)
    x_scaled = x_mat * c_vec[None, :]

    base = TRTMOr().fit(x_mat)
    scaled = TRTMOr().fit(x_scaled)

    assert base.correlation_ is not None and scaled.correlation_ is not None
    assert base.covariance_ is not None and scaled.covariance_ is not None

    corr_err = float(np.max(np.abs(scaled.correlation_ - base.correlation_)))
    expected_cov = (c_vec[:, None] * base.covariance_) * c_vec[None, :]
    cov_err = float(np.max(np.abs(scaled.covariance_ - expected_cov)))

    assert corr_err < 1e-9
    assert cov_err < 1e-9


def test_exact_diagonal_scale_equivariance_adaptive_gamma() -> None:
    research_dir = str(Path(__file__).resolve().parents[1] / "research")
    if research_dir not in sys.path:
        sys.path.insert(0, research_dir)
    from adaptive_gamma import AdaptiveGammaTRTM

    rng = np.random.default_rng(99)
    x_mat = rng.standard_t(3, size=(40, 12))
    c_vec = np.geomspace(0.01, 100.0, 12)
    x_scaled = x_mat * c_vec[None, :]

    base = AdaptiveGammaTRTM().fit(x_mat)
    scaled = AdaptiveGammaTRTM().fit(x_scaled)

    assert base.correlation_ is not None and scaled.correlation_ is not None
    assert base.covariance_ is not None and scaled.covariance_ is not None
    assert base.selected_gamma_ == scaled.selected_gamma_
    assert float(np.max(np.abs(scaled.correlation_ - base.correlation_))) < 1e-9
    expected_cov = (c_vec[:, None] * base.covariance_) * c_vec[None, :]
    assert float(np.max(np.abs(scaled.covariance_ - expected_cov))) < 1e-9
