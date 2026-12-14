"""Tests for singular-regime global SPD convergence (Theorem 2) and Lemma 1."""

from __future__ import annotations

import numpy as np

from caldera import TRTM
from caldera.config import DEFAULT_ALPHA_GRID
from caldera.scale import standardize_qn
from caldera.screening import select_retained_subset, stahel_donoho_outlyingness
from caldera.spatial import spatial_median
from caldera.tyler import cwh_plugin_alpha, regularized_tyler, scatter_to_correlation


def test_singular_regime_global_spd_convergence() -> None:
    rng = np.random.default_rng(2025)
    n_obs, n_assets = 40, 60  # c = 1.5 singular regime
    x_mat = rng.standard_t(3, size=(n_obs, n_assets))

    est = TRTM().fit(x_mat)
    assert est.converged_ is True
    assert est.covariance_ is not None
    assert est.correlation_ is not None

    cov = est.covariance_
    corr = est.correlation_
    assert np.max(np.abs(cov - cov.T)) < 1e-12
    assert np.max(np.abs(corr - corr.T)) < 1e-12
    assert np.max(np.abs(np.diag(corr) - 1.0)) < 1e-12
    min_eig = float(np.min(np.linalg.eigvalsh(cov)))
    assert min_eig > 0.0

    # Verify global convergence across every alpha in DEFAULT_ALPHA_GRID
    z_mat, _, _ = standardize_qn(x_mat)
    scores = stahel_donoho_outlyingness(z_mat)
    ret_idx, _ = select_retained_subset(scores, gamma=0.75)
    z_sub = z_mat[ret_idx]
    z_act = z_sub - spatial_median(z_sub)[None, :]

    for alpha in DEFAULT_ALPHA_GRID:
        m_hat, _, converged = regularized_tyler(z_act, alpha=alpha)
        assert converged is True
        assert abs(float(np.trace(m_hat)) - float(n_assets)) < 1e-10
        assert float(np.min(np.linalg.eigvalsh(m_hat))) > 0.0
        r_hat = scatter_to_correlation(m_hat)
        assert np.max(np.abs(np.diag(r_hat) - 1.0)) < 1e-12


def test_lemma1_cwh_shrinkage_collapse_bound() -> None:
    rng = np.random.default_rng(7)
    n_obs, n_assets = 80, 40
    z_clean = rng.standard_normal((n_obs, n_assets))
    eps = 0.25  # eps^2 = 0.0625 > 1/N = 0.025
    m_crash = int(round(eps * n_obs))
    z_contam = z_clean.copy()
    z_contam[:m_crash] = -50.0 * np.ones((m_crash, n_assets))

    alpha_hat = cwh_plugin_alpha(z_contam)
    upper_bound = 2.0 / (n_obs * (eps * eps - 1.0 / n_assets))
    assert alpha_hat < upper_bound
