"""Monte Carlo crash generators for sparse-Toeplitz and dense one-factor panels."""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import NDArray

CrashType = Literal["synchronous", "sectoral", "two_cluster", "scattered"]


def _draw_heavy_tailed_core(
    rng: np.random.Generator,
    n_obs: int,
    cov_base: NDArray[np.float64],
    df: float,
) -> NDArray[np.float64]:
    """Draw variance-matched multivariate Student-t (or Normal if df <= 0) returns."""
    n_assets = cov_base.shape[0]
    chol = np.linalg.cholesky(cov_base)
    z = rng.standard_normal((n_obs, n_assets)) @ chol.T
    if df <= 0.0 or np.isinf(df):
        return z
    chi2 = rng.chisquare(df, size=n_obs)
    scale = np.sqrt((df - 2.0) / chi2)[:, None] if df > 2.0 else np.sqrt(df / chi2)[:, None]
    return z * scale


def _inject_crashes(
    rng: np.random.Generator,
    X: NDArray[np.float64],
    d0: NDArray[np.float64],
    crash_frac: float,
    crash_type: CrashType,
    crash_mag: float,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Replace m = round(crash_frac * T) rows with directional or scattered shocks."""
    n_obs, n_assets = X.shape
    out = X.copy()
    mask = np.zeros(n_obs, dtype=bool)
    m_crash = int(round(crash_frac * n_obs))
    if m_crash <= 0:
        return out, mask

    crash_idx = rng.choice(n_obs, size=m_crash, replace=False)
    mask[crash_idx] = True

    exp_shocks = rng.exponential(scale=0.5, size=m_crash)
    noise = 0.25 * rng.standard_normal((m_crash, n_assets))

    if crash_type == "synchronous":
        direction = np.ones((1, n_assets), dtype=np.float64)
        shocks = -abs(crash_mag) * (1.0 + exp_shocks)[:, None] * direction + noise
    elif crash_type == "sectoral":
        direction = np.zeros((1, n_assets), dtype=np.float64)
        k_sec = max(int(round(0.30 * n_assets)), 1)
        direction[0, :k_sec] = 1.0
        shocks = -abs(crash_mag) * (1.0 + exp_shocks)[:, None] * direction + noise
    elif crash_type == "two_cluster":
        # Two opposing zero-sum clusters orthogonal to 1_N
        v1 = np.ones(n_assets, dtype=np.float64)
        v1[n_assets // 2 :] = -1.0
        if n_assets % 2 == 1:
            v1[-1] = 0.0
        shocks = np.empty((m_crash, n_assets), dtype=np.float64)
        half = m_crash // 2
        shocks[:half] = (
            -abs(crash_mag) * (1.0 + exp_shocks[:half])[:, None] * v1[None, :] + noise[:half]
        )
        shocks[half:] = (
            abs(crash_mag) * (1.0 + exp_shocks[half:])[:, None] * v1[None, :] + noise[half:]
        )
    elif crash_type == "scattered":
        rand_dirs = rng.standard_normal((m_crash, n_assets))
        rand_dirs /= np.maximum(np.linalg.norm(rand_dirs, axis=1, keepdims=True), 1e-12)
        shocks = abs(crash_mag) * math_sqrt_n(n_assets) * (1.0 + exp_shocks)[:, None] * rand_dirs
    else:
        raise ValueError(f"Unsupported crash_type {crash_type!r}.")

    out[crash_idx] = shocks * d0[None, :]
    return out, mask


def math_sqrt_n(n_assets: int) -> float:
    """Return sqrt(N) so scattered norms match synchronous crash magnitudes."""
    return float(np.sqrt(float(n_assets)))


def _heterogeneous_vols(n_assets: int) -> NDArray[np.float64]:
    return np.linspace(0.02, 0.06, n_assets, dtype=np.float64)


def generate_sparse_toeplitz(
    n_obs: int,
    n_assets: int,
    rho: float = 0.5,
    df: float = 3.0,
    crash_frac: float = 0.0,
    crash_type: CrashType = "synchronous",
    crash_mag: float = 5.0,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Generate sparse Toeplitz panel (R0_ij = rho^|i-j|) with heterogeneous scales."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n_assets)
    r0 = rho ** np.abs(idx[:, None] - idx[None, :]).astype(np.float64)
    d0 = _heterogeneous_vols(n_assets)
    sigma0 = np.outer(d0, d0) * r0
    clean = _draw_heavy_tailed_core(rng, n_obs, sigma0, df=df)
    x_mat, crash_mask = _inject_crashes(
        rng, clean, d0=d0, crash_frac=crash_frac, crash_type=crash_type, crash_mag=crash_mag
    )
    return x_mat, sigma0, r0, crash_mask


def generate_dense_one_factor(
    n_obs: int,
    n_assets: int,
    rho: float = 0.6,
    df: float = 3.0,
    crash_frac: float = 0.0,
    crash_type: CrashType = "synchronous",
    crash_mag: float = 5.0,
    seed: int = 42,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.bool_]]:
    """Generate dense equicorrelated one-factor panel R0 = rho 1 1^T + (1-rho) I_N."""
    rng = np.random.default_rng(seed)
    r0 = np.full((n_assets, n_assets), rho, dtype=np.float64)
    np.fill_diagonal(r0, 1.0)
    d0 = _heterogeneous_vols(n_assets)
    sigma0 = np.outer(d0, d0) * r0
    clean = _draw_heavy_tailed_core(rng, n_obs, sigma0, df=df)
    x_mat, crash_mask = _inject_crashes(
        rng, clean, d0=d0, crash_frac=crash_frac, crash_type=crash_type, crash_mag=crash_mag
    )
    return x_mat, sigma0, r0, crash_mask
