"""Tests for directional breakdown resistance under synchronous crashes (Theorem 4)."""

from __future__ import annotations

import numpy as np

from caldera import TRTM
from caldera.benchmarks.simulate import generate_sparse_toeplitz
from caldera.estimator import solve_gmv_weights


def test_synchronous_crash_exclusion_and_gmv_ratio() -> None:
    n_obs, n_assets = 50, 50
    x_clean, sigma0, _, _ = generate_sparse_toeplitz(
        n_obs=n_obs,
        n_assets=n_assets,
        rho=0.5,
        df=3.0,
        crash_frac=0.0,
        seed=314,
    )
    d0 = np.linspace(0.02, 0.06, n_assets, dtype=np.float64)
    m_crash = 5  # 10% synchronous crashes
    x_contam = x_clean.copy()
    crash_indices = np.array([3, 12, 24, 35, 47])
    for idx in crash_indices:
        x_contam[idx] = -10.0 * np.ones(n_assets, dtype=np.float64) * d0

    est = TRTM(gamma=0.75).fit(x_contam)
    assert est.retained_mask_ is not None
    assert est.covariance_ is not None

    # 100% of contaminated rows must be excluded from H*
    assert not np.any(est.retained_mask_[crash_indices])
    assert int(np.sum(est.retained_mask_)) >= int(np.ceil(0.75 * n_obs))
    assert m_crash == 5

    w_opt = solve_gmv_weights(sigma0)
    opt_var = float(w_opt @ sigma0 @ w_opt)
    w_trtm = solve_gmv_weights(est.covariance_)
    gmv_ratio = float(w_trtm @ sigma0 @ w_trtm) / opt_var
    assert gmv_ratio < 1.25
