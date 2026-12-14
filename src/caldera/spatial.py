"""Modified Weiszfeld algorithm for the multivariate L1 spatial median."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from caldera.config import ACTIVE_EPS, WEISZFELD_MAX_ITER, WEISZFELD_TOL


def spatial_median(
    Z_sub: NDArray[np.float64],
    tol: float = WEISZFELD_TOL,
    max_iter: int = WEISZFELD_MAX_ITER,
) -> NDArray[np.float64]:
    """Compute multivariate L1 spatial median via Vardi & Zhang (2000) modified Weiszfeld."""
    data = np.asarray(Z_sub, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] < 1:
        raise ValueError("Z_sub must be a non-empty 2D array.")

    mu = np.median(data, axis=0).astype(np.float64, copy=True)
    if data.shape[0] == 1:
        return mu

    for _ in range(max_iter):
        diff = data - mu[None, :]
        dists = np.linalg.norm(diff, axis=1)
        coincident = dists <= ACTIVE_EPS
        non_coincident = ~coincident

        if not np.any(non_coincident):
            break

        inv_d = 1.0 / dists[non_coincident]
        w_sum = float(np.sum(inv_d))
        t_vec = (inv_d[:, None] * data[non_coincident]).sum(axis=0) / w_sum

        n_zero = int(np.sum(coincident))
        if n_zero > 0:
            r_vec = (inv_d[:, None] * (data[non_coincident] - mu[None, :])).sum(axis=0)
            r_norm = float(np.linalg.norm(r_vec))
            if r_norm <= n_zero:
                break
            gamma = min(1.0, float(n_zero) / r_norm)
            mu_next = (1.0 - gamma) * t_vec + gamma * mu
        else:
            mu_next = t_vec

        step = float(np.linalg.norm(mu_next - mu))
        scale = max(float(np.linalg.norm(mu)), 1.0)
        mu = mu_next
        if step / scale < tol:
            break

    return mu
