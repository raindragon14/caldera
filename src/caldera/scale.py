"""Exact Rousseeuw-Croux Qn scale, MAD, and diagonal-scale-equivariant standardization."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from caldera.config import SCALE_EPS, DegenerateColumnScaleError

# 1 / (sqrt(2) * Phi^{-1}(5/8))
QN_CONSISTENCY: float = 2.219144465985076
MAD_CONSISTENCY: float = 1.4826

_SMALL_N_CORRECTION: dict[int, float] = {
    2: 0.399356,
    3: 0.99365,
    4: 0.51321,
    5: 0.84401,
    6: 0.72067,
    7: 0.86921,
    8: 0.79056,
    9: 0.88321,
}


def _qn_constants(n: int) -> tuple[int, float]:
    """Return 1-based pairwise order-statistic index k and finite-sample factor d_n."""
    if n < 2:
        raise ValueError(f"Qn requires at least 2 observations, got {n}.")
    h = n // 2 + 1
    k = h * (h - 1) // 2
    if n in _SMALL_N_CORRECTION:
        dn = _SMALL_N_CORRECTION[n]
    elif n % 2 == 1:
        dn = n / (n + 1.4)
    else:
        dn = n / (n + 3.8)
    return k, QN_CONSISTENCY * dn


def qn_scale_bruteforce(x: NDArray[np.float64]) -> float:
    """Compute Rousseeuw-Croux Qn via direct O(T^2) pairwise differences."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    n = arr.size
    k, factor = _qn_constants(n)
    i_idx, j_idx = np.triu_indices(n, k=1)
    diffs = np.abs(arr[i_idx] - arr[j_idx])
    kth = float(np.partition(diffs, k - 1)[k - 1])
    return float(factor * kth)


def _weighted_median(values: NDArray[np.float64], weights: NDArray[np.int64]) -> float:
    """Compute exact weighted median in O(m log m) on active rows (m <= n)."""
    order = np.argsort(values, kind="mergesort")
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    half = 0.5 * float(cum_w[-1])
    idx = int(np.searchsorted(cum_w, half, side="left"))
    return float(v_sorted[idx])


def qn_scale_fast(x: NDArray[np.float64]) -> float:
    """Compute exact Rousseeuw-Croux Qn in O(T log T) via sorted-array binary search.

    Finds the k-th smallest pairwise difference in the virtual lower triangle
    A[i, j] = y[i] - y[i - 1 - j] for 1 <= i < n, 0 <= j < i on sorted y.
    """
    arr = np.asarray(x, dtype=np.float64).ravel()
    n = arr.size
    k, factor = _qn_constants(n)

    y = np.sort(arr)
    rows = np.arange(1, n, dtype=np.int64)
    left = np.zeros(n - 1, dtype=np.int64)
    right = rows - 1
    k_left = 0

    while True:
        weights = np.maximum(right - left + 1, 0)
        total_active = int(weights.sum())
        if total_active <= max(n, 64):
            rem_parts: list[NDArray[np.float64]] = []
            for idx_r in np.flatnonzero(weights > 0):
                i = int(rows[idx_r])
                lo = int(left[idx_r])
                hi = int(right[idx_r])
                j_vals = np.arange(lo, hi + 1, dtype=np.int64)
                rem_parts.append(y[i] - y[i - 1 - j_vals])
            rem = np.concatenate(rem_parts)
            pos = (k - 1) - k_left
            kth = float(np.partition(rem, pos)[pos])
            return float(factor * kth)

        active = weights > 0
        act_rows = rows[active]
        act_left = left[active]
        act_right = right[active]
        act_weights = weights[active]

        mid = (act_left + act_right) // 2
        mid_vals = y[act_rows] - y[act_rows - 1 - mid]
        trial = _weighted_median(mid_vals, act_weights)

        idx_hi = act_rows - 1 - act_left
        idx_lo = act_rows - 1 - act_right
        targets = y[act_rows] - trial

        pos_gt = np.searchsorted(y, targets, side="right")
        k_lt = np.clip(idx_hi - np.maximum(pos_gt, idx_lo) + 1, 0, act_weights)

        pos_ge = np.searchsorted(y, targets, side="left")
        k_le = np.clip(idx_hi - np.maximum(pos_ge, idx_lo) + 1, 0, act_weights)

        # Guard against 1-ulp rounding differences between y[i] - y[idx] and y[i] - trial
        while True:
            can_inc = k_lt < act_weights
            if not np.any(can_inc):
                break
            j_cand = act_left[can_inc] + k_lt[can_inc]
            r_cand = act_rows[can_inc]
            fix = (y[r_cand] - y[r_cand - 1 - j_cand]) < trial
            if not np.any(fix):
                break
            idx_fix = np.flatnonzero(can_inc)[fix]
            k_lt[idx_fix] += 1
        while True:
            can_dec = k_lt > 0
            if not np.any(can_dec):
                break
            j_cand = act_left[can_dec] + k_lt[can_dec] - 1
            r_cand = act_rows[can_dec]
            fix = (y[r_cand] - y[r_cand - 1 - j_cand]) >= trial
            if not np.any(fix):
                break
            idx_fix = np.flatnonzero(can_dec)[fix]
            k_lt[idx_fix] -= 1

        while True:
            can_inc = k_le < act_weights
            if not np.any(can_inc):
                break
            j_cand = act_left[can_inc] + k_le[can_inc]
            r_cand = act_rows[can_inc]
            fix = (y[r_cand] - y[r_cand - 1 - j_cand]) <= trial
            if not np.any(fix):
                break
            idx_fix = np.flatnonzero(can_inc)[fix]
            k_le[idx_fix] += 1
        while True:
            can_dec = k_le > 0
            if not np.any(can_dec):
                break
            j_cand = act_left[can_dec] + k_le[can_dec] - 1
            r_cand = act_rows[can_dec]
            fix = (y[r_cand] - y[r_cand - 1 - j_cand]) > trial
            if not np.any(fix):
                break
            idx_fix = np.flatnonzero(can_dec)[fix]
            k_le[idx_fix] -= 1

        s_lt = k_left + int(k_lt.sum())
        s_le = k_left + int(k_le.sum())

        if s_lt < k <= s_le:
            return float(factor * trial)
        if k <= s_lt:
            right[active] = act_left + k_lt - 1
        else:
            k_left += int(k_le.sum())
            left[active] = act_left + k_le


def qn_scale(x: NDArray[np.float64]) -> float:
    """Compute Gaussian-consistent Rousseeuw-Croux Qn scale."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    if arr.size <= 64:
        return qn_scale_bruteforce(arr)
    return qn_scale_fast(arr)


def mad_scale(x: NDArray[np.float64]) -> float:
    """Compute Gaussian-consistent Median Absolute Deviation (MAD)."""
    arr = np.asarray(x, dtype=np.float64).ravel()
    med = float(np.median(arr))
    return float(MAD_CONSISTENCY * np.median(np.abs(arr - med)))


def standardize_qn(
    X: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Center columns by median and scale by Qn (Step 1 of TRTM).

    Returns (Z, medians, scales) and raises DegenerateColumnScaleError on zero/non-finite scale.
    """
    data = np.asarray(X, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError(f"Expected 2D array X of shape (T, N), got {data.ndim}D.")
    n_obs, n_assets = data.shape
    if n_obs < 4 or n_assets < 2:
        raise ValueError(f"Expected T >= 4 and N >= 2, got T={n_obs}, N={n_assets}.")
    if not np.all(np.isfinite(data)):
        raise ValueError("Input matrix X contains NaN or infinite values.")

    medians = np.median(data, axis=0)
    scales = np.empty(n_assets, dtype=np.float64)
    for j in range(n_assets):
        s_j = qn_scale(data[:, j])
        if not np.isfinite(s_j) or s_j <= SCALE_EPS:
            raise DegenerateColumnScaleError(
                f"Column {j} has degenerate Qn scale ({s_j}); cannot standardize."
            )
        scales[j] = s_j

    z_mat = (data - medians[None, :]) / scales[None, :]
    return z_mat, medians, scales
