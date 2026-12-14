"""Scale-equivariant adaptive-gamma TRTM via First-Exit 50%-Core Envelope detection."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from caldera.config import DEFAULT_ALPHA_GRID, DEFAULT_N_FOLDS, TYLER_MAX_ITER, TYLER_TOL
from caldera.estimator import CVSpace, FoldMode, _BaseTRTM, select_alpha_gmv_cv


def select_adaptive_gamma(
    outlyingness: NDArray[np.float64],
    gamma_min: float = 0.55,
    gamma_max: float = 0.90,
    tau_z: float = 12.5,
    buffer_rows: int = 2,
) -> float:
    """Select retention fraction gamma in [gamma_min, gamma_max] from sorted O_t(Z).

    Uses the bottom 50% of sorted outlyingness scores (guaranteed crash-free for
    epsilon < 0.50) to build a robust core envelope (median + MAD). Scans upward from
    ceil(gamma_min * T) to floor(gamma_max * T) and stops at the first row exceeding
    tau_z core MADs above the bottom-50% median, trimming with a small row buffer.
    Strictly invariant to positive diagonal column scaling because O_t(Z) is.
    """
    n_obs = outlyingness.shape[0]
    sorted_o = np.sort(outlyingness)
    half = max(n_obs // 2, 2)
    core = sorted_o[:half]
    core_med = float(np.median(core))
    core_mad = max(1.4826 * float(np.median(np.abs(core - core_med))), 1e-12)

    k_lo = max(int(math.ceil(gamma_min * n_obs)), 4)
    k_hi = min(int(math.floor(gamma_max * n_obs)), n_obs - 1)
    if k_hi <= k_lo:
        return gamma_max

    for k in range(k_lo, k_hi + 1):
        z_score = (float(sorted_o[k]) - core_med) / core_mad
        if z_score > tau_z:
            return float(np.clip((k - buffer_rows) / float(n_obs), gamma_min, gamma_max))

    return gamma_max


class AdaptiveGammaTRTM(_BaseTRTM):
    """TRTM variant with scale-equivariant First-Exit Core-Envelope adaptive gamma."""

    def __init__(
        self,
        gamma_min: float = 0.55,
        gamma_max: float = 0.90,
        tau_z: float = 12.5,
        buffer_rows: int = 2,
        alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
        n_folds: int = DEFAULT_N_FOLDS,
        fold_mode: FoldMode = "strided",
        cv_space: CVSpace = "standardized",
        tol: float = TYLER_TOL,
        max_iter: int = TYLER_MAX_ITER,
    ) -> None:
        super().__init__(gamma=0.75, tol=tol, max_iter=max_iter)
        self.gamma_min = float(gamma_min)
        self.gamma_max = float(gamma_max)
        self.tau_z = float(tau_z)
        self.buffer_rows = int(buffer_rows)
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.n_folds = int(n_folds)
        self.fold_mode: FoldMode = fold_mode
        self.cv_space: CVSpace = cv_space
        self.selected_gamma_: float | None = None

    def fit(self, X: NDArray[np.float64]) -> AdaptiveGammaTRTM:
        _, _, _, outlyingness, _, _, _, _ = self._screen_and_center(
            X, gamma_override=self.gamma_max
        )
        gamma_hat = select_adaptive_gamma(
            outlyingness,
            gamma_min=self.gamma_min,
            gamma_max=self.gamma_max,
            tau_z=self.tau_z,
            buffer_rows=self.buffer_rows,
        )
        self.selected_gamma_ = gamma_hat
        z_act, medians, scales, outlyingness, retained_mask, active_mask, mu_s, _ = (
            self._screen_and_center(X, gamma_override=gamma_hat)
        )
        alpha_cv, cv_scores = select_alpha_gmv_cv(
            Z_act=z_act,
            scales=scales,
            alpha_grid=self.alpha_grid,
            n_folds=self.n_folds,
            fold_mode=self.fold_mode,
            cv_space=self.cv_space,
            tol=self.tol,
            max_iter=self.max_iter,
        )
        self._finalize(
            z_act=z_act,
            medians=medians,
            scales=scales,
            outlyingness=outlyingness,
            retained_mask=retained_mask,
            active_mask=active_mask,
            mu_s=mu_s,
            alpha=alpha_cv,
            cv_scores=cv_scores,
        )
        return self
