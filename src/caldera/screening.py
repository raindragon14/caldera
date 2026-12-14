"""Deterministic Stahel-Donoho projection outlyingness screening (Step 2 of TRTM)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from caldera.config import MAD_EPS, NORM_EPS
from caldera.scale import MAD_CONSISTENCY


def build_projection_directions(
    Z: NDArray[np.float64],
    include_ones: bool = True,
) -> NDArray[np.float64]:
    """Construct deterministic unit direction set U(Z) of size M <= T + 1."""
    _, n_assets = Z.shape
    norms = np.linalg.norm(Z, axis=1)
    valid = norms > NORM_EPS
    rays: NDArray[np.float64] = Z[valid] / norms[valid, None]

    if not include_ones:
        if rays.shape[0] == 0:
            ones = np.full((1, n_assets), 1.0 / math.sqrt(n_assets), dtype=np.float64)
            return ones
        return rays

    ones = np.full((1, n_assets), 1.0 / math.sqrt(n_assets), dtype=np.float64)
    if rays.shape[0] == 0:
        return ones
    stacked: NDArray[np.float64] = np.vstack((ones, rays))
    return stacked


def stahel_donoho_outlyingness(
    Z: NDArray[np.float64],
    include_ones: bool = True,
) -> NDArray[np.float64]:
    """Compute deterministic Stahel-Donoho projection outlyingness O_t(Z) for each row."""
    directions = build_projection_directions(Z, include_ones=include_ones)
    proj = Z @ directions.T  # (T, M)
    med = np.median(proj, axis=0)
    abs_dev = np.abs(proj - med[None, :])
    mad = MAD_CONSISTENCY * np.median(abs_dev, axis=0)
    denom = np.maximum(mad, MAD_EPS)
    scores: NDArray[np.float64] = np.max(abs_dev / denom[None, :], axis=1)
    return scores


def select_retained_subset(
    outlyingness: NDArray[np.float64],
    gamma: float = 0.75,
) -> tuple[NDArray[np.intp], NDArray[np.bool_]]:
    """Select the h = max(ceil(gamma * T), 3) rows with smallest O_t(Z).

    Uses mergesort to break ties deterministically by row index.
    """
    if not (0.5 < gamma < 1.0):
        raise ValueError(f"Retention fraction gamma must lie in (0.5, 1.0), got {gamma}.")
    n_obs = outlyingness.shape[0]
    h = max(int(math.ceil(gamma * n_obs)), 3)
    h = min(h, n_obs)
    order = np.argsort(outlyingness, kind="mergesort")
    retained_idx = np.sort(order[:h])
    mask = np.zeros(n_obs, dtype=bool)
    mask[retained_idx] = True
    return retained_idx, mask
