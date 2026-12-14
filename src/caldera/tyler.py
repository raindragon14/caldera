"""Trace-normalized regularized Tyler fixed-point solver and CWH plug-in."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, solve_triangular

from caldera.config import QUADRATIC_EPS, TYLER_MAX_ITER, TYLER_TOL


def regularized_tyler(
    Z_act: NDArray[np.float64],
    alpha: float,
    init: NDArray[np.float64] | None = None,
    tol: float = TYLER_TOL,
    max_iter: int = TYLER_MAX_ITER,
) -> tuple[NDArray[np.float64], int, bool]:
    """Solve the trace-normalized regularized Tyler fixed-point iteration via Cholesky.

    Returns (M_hat, n_iter, converged) where tr(M_hat) == N and M_hat is SPD.
    """
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"Shrinkage alpha must lie in (0, 1), got {alpha}.")
    h_act, n_assets = Z_act.shape
    if h_act < 2:
        raise ValueError(f"Tyler iteration requires at least 2 active rows, got {h_act}.")

    eye = np.eye(n_assets, dtype=np.float64)
    if init is None:
        m_curr = eye.copy()
    else:
        m_curr = np.array(init, dtype=np.float64, copy=True)
        m_curr = 0.5 * (m_curr + m_curr.T)
        tr_init = float(np.trace(m_curr))
        if tr_init > 0.0:
            m_curr *= n_assets / tr_init
        else:
            m_curr = eye.copy()

    z_t = Z_act.T  # (N, h_act)
    scale_factor = (1.0 - alpha) * (float(n_assets) / float(h_act))
    converged = False
    n_iter = 0

    for k in range(1, max_iter + 1):
        n_iter = k
        try:
            chol_l, _ = cho_factor(m_curr, lower=True, check_finite=False)
            whitened = solve_triangular(chol_l, z_t, lower=True, check_finite=False)
        except np.linalg.LinAlgError:
            # Tiny diagonal jitter only if intermediate iterate loses numerical SPD
            m_curr = 0.5 * (m_curr + m_curr.T) + 1e-12 * eye
            chol_l, _ = cho_factor(m_curr, lower=True, check_finite=False)
            whitened = solve_triangular(chol_l, z_t, lower=True, check_finite=False)

        quad = np.maximum(np.sum(whitened * whitened, axis=0), QUADRATIC_EPS)
        weighted_z = z_t / quad[None, :]
        m_tilde = scale_factor * (weighted_z @ Z_act) + alpha * eye
        tr_val = float(np.trace(m_tilde))
        m_next = (float(n_assets) / tr_val) * m_tilde
        m_next = 0.5 * (m_next + m_next.T)

        diff_norm = float(np.linalg.norm(m_next - m_curr, ord="fro"))
        curr_norm = max(float(np.linalg.norm(m_curr, ord="fro")), QUADRATIC_EPS)
        m_curr = m_next
        if diff_norm / curr_norm < tol:
            converged = True
            break

    return m_curr, n_iter, converged


def scatter_to_correlation(M: NDArray[np.float64]) -> NDArray[np.float64]:
    """Normalize an SPD scatter matrix M to exact symmetric unit-diagonal correlation."""
    diag = np.sqrt(np.maximum(np.diag(M), QUADRATIC_EPS))
    corr: NDArray[np.float64] = M / np.outer(diag, diag)
    corr = 0.5 * (corr + corr.T)
    np.fill_diagonal(corr, 1.0)
    return corr


def cwh_plugin_alpha(Z_act: NDArray[np.float64]) -> float:
    """Compute Chen-Wiesel-Hero (2011, Theorem 2) elliptical plug-in shrinkage intensity.

    Follows Lemma 1 of the manuscript using the unit-trace spatial-sign matrix S_norm.
    """
    m_obs, n_assets = Z_act.shape
    if m_obs < 2 or n_assets < 3:
        return 0.5

    norms = np.maximum(np.linalg.norm(Z_act, axis=1), QUADRATIC_EPS)
    u_mat = Z_act / norms[:, None]
    s_norm = (u_mat.T @ u_mat) / float(m_obs)
    s_sq_tr = float(np.sum(s_norm * s_norm))

    inv_n = 1.0 / float(n_assets)
    num = (1.0 - 2.0 * inv_n) * s_sq_tr + 1.0
    denom = (
        (float(m_obs) + 1.0 + 2.0 * float(m_obs - 1) * inv_n) * s_sq_tr
        + 1.0
        - (float(m_obs) * inv_n) * (1.0 + 2.0 * inv_n)
    )
    if denom <= QUADRATIC_EPS:
        return 1.0 - 1e-4
    alpha = num / denom
    return float(np.clip(alpha, 1e-4, 1.0 - 1e-4))
