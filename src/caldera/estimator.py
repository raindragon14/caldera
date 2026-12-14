"""TRTM and TRTM-Or estimators with scikit-learn-compatible .fit(X) API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, cho_solve

from caldera.config import (
    ACTIVE_EPS,
    DEFAULT_ALPHA_GRID,
    DEFAULT_GAMMA,
    DEFAULT_N_FOLDS,
    QUADRATIC_EPS,
    TYLER_MAX_ITER,
    TYLER_TOL,
)
from caldera.scale import standardize_qn
from caldera.screening import select_retained_subset, stahel_donoho_outlyingness
from caldera.spatial import spatial_median
from caldera.tyler import cwh_plugin_alpha, regularized_tyler, scatter_to_correlation

FoldMode = Literal["strided", "contiguous"]
CVSpace = Literal["standardized", "covariance"]


def solve_gmv_weights(cov_or_corr: NDArray[np.float64]) -> NDArray[np.float64]:
    """Compute unconstrained Global Minimum Variance weights w = S^{-1} 1 / (1^T S^{-1} 1)."""
    n_assets = cov_or_corr.shape[0]
    ones = np.ones(n_assets, dtype=np.float64)
    try:
        fac = cho_factor(cov_or_corr, lower=True, check_finite=False)
        raw = cho_solve(fac, ones, check_finite=False)
    except np.linalg.LinAlgError:
        raw = np.linalg.pinv(cov_or_corr) @ ones
    denom = float(np.sum(raw))
    if abs(denom) <= QUADRATIC_EPS:
        return ones / float(n_assets)
    weights: NDArray[np.float64] = raw / denom
    return weights


def _build_folds(n_act: int, n_folds: int, fold_mode: FoldMode) -> list[NDArray[np.intp]]:
    """Partition active indices 0..n_act-1 into K deterministic folds."""
    indices = np.arange(n_act, dtype=np.intp)
    if fold_mode == "strided":
        return [indices[i::n_folds] for i in range(n_folds)]
    if fold_mode == "contiguous":
        return [np.asarray(chunk, dtype=np.intp) for chunk in np.array_split(indices, n_folds)]
    raise ValueError(f"Unsupported fold_mode {fold_mode!r}; expected 'strided' or 'contiguous'.")


def select_alpha_gmv_cv(
    Z_act: NDArray[np.float64],
    scales: NDArray[np.float64],
    alpha_grid: tuple[float, ...],
    n_folds: int = DEFAULT_N_FOLDS,
    fold_mode: FoldMode = "strided",
    cv_space: CVSpace = "standardized",
    tol: float = TYLER_TOL,
    max_iter: int = TYLER_MAX_ITER,
) -> tuple[float, dict[float, float]]:
    """Select shrinkage alpha minimizing K-fold out-of-sample GMV variance on H*_act."""
    if cv_space not in ("standardized", "covariance"):
        raise ValueError(f"Unsupported cv_space {cv_space!r}.")
    n_act = Z_act.shape[0]
    if n_act < n_folds + 1:
        raise ValueError(f"Need at least n_folds + 1 active rows, got {n_act}.")

    sorted_asc = tuple(sorted(float(a) for a in alpha_grid))
    sorted_desc = tuple(reversed(sorted_asc))
    folds = _build_folds(n_act, n_folds, fold_mode)
    losses: dict[float, float] = {a: 0.0 for a in sorted_asc}

    z_cov = Z_act * scales[None, :] if cv_space == "covariance" else Z_act
    scale_outer = np.outer(scales, scales) if cv_space == "covariance" else None

    for val_idx in folds:
        train_mask = np.ones(n_act, dtype=bool)
        train_mask[val_idx] = False
        z_train = Z_act[train_mask]
        z_val = z_cov[val_idx]

        warm_m: NDArray[np.float64] | None = None
        for alpha in sorted_desc:
            m_fold, _, _ = regularized_tyler(
                z_train, alpha=alpha, init=warm_m, tol=tol, max_iter=max_iter
            )
            warm_m = m_fold
            r_fold = scatter_to_correlation(m_fold)
            target_mat = r_fold * scale_outer if scale_outer is not None else r_fold
            w_fold = solve_gmv_weights(target_mat)
            port_ret = z_val @ w_fold
            losses[alpha] += float(np.sum(port_ret * port_ret))

    best_alpha = min(sorted_asc, key=lambda a: losses[a])
    return best_alpha, losses


@dataclass(slots=True)
class TRTMResult:
    """Structured estimation output returned by TRTM and TRTMOr."""

    covariance_: NDArray[np.float64]
    correlation_: NDArray[np.float64]
    scales_: NDArray[np.float64]
    medians_: NDArray[np.float64]
    spatial_median_: NDArray[np.float64]
    outlyingness_: NDArray[np.float64]
    retained_mask_: NDArray[np.bool_]
    active_mask_: NDArray[np.bool_]
    alpha_: float
    cv_scores_: dict[float, float]
    n_iter_: int
    converged_: bool
    condition_number_: float


class _BaseTRTM:
    """Shared Step 1-2 pipeline for TRTM variants."""

    def __init__(
        self,
        gamma: float = DEFAULT_GAMMA,
        tol: float = TYLER_TOL,
        max_iter: int = TYLER_MAX_ITER,
        include_ones_direction: bool = True,
    ) -> None:
        if not (0.5 < gamma < 1.0):
            raise ValueError(f"gamma must lie in (0.5, 1.0), got {gamma}.")
        self.gamma = float(gamma)
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.include_ones_direction = bool(include_ones_direction)

        self.result_: TRTMResult | None = None
        self.covariance_: NDArray[np.float64] | None = None
        self.correlation_: NDArray[np.float64] | None = None
        self.scales_: NDArray[np.float64] | None = None
        self.medians_: NDArray[np.float64] | None = None
        self.spatial_median_: NDArray[np.float64] | None = None
        self.outlyingness_: NDArray[np.float64] | None = None
        self.retained_mask_: NDArray[np.bool_] | None = None
        self.active_mask_: NDArray[np.bool_] | None = None
        self.alpha_: float | None = None
        self.cv_scores_: dict[float, float] | None = None
        self.n_iter_: int | None = None
        self.converged_: bool | None = None
        self.condition_number_: float | None = None

    def _screen_and_center(
        self, X: NDArray[np.float64], gamma_override: float | None = None
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.bool_],
        NDArray[np.bool_],
        NDArray[np.float64],
        NDArray[np.float64],
    ]:
        z_mat, medians, scales = standardize_qn(X)
        outlyingness = stahel_donoho_outlyingness(
            z_mat, include_ones=self.include_ones_direction
        )
        eff_gamma = self.gamma if gamma_override is None else gamma_override
        retained_idx, retained_mask = select_retained_subset(outlyingness, gamma=eff_gamma)
        z_sub = z_mat[retained_idx]
        mu_s = spatial_median(z_sub)
        z_centered = z_sub - mu_s[None, :]
        norms = np.linalg.norm(z_centered, axis=1)
        act_local = norms > ACTIVE_EPS
        if int(np.sum(act_local)) < 4:
            # Fallback to all retained rows if spatial median creates near-ties
            act_local = norms > 0.0
        active_mask = np.zeros(X.shape[0], dtype=bool)
        active_mask[retained_idx[act_local]] = True
        z_act = z_centered[act_local]
        return z_act, medians, scales, outlyingness, retained_mask, active_mask, mu_s, z_mat

    def _finalize(
        self,
        z_act: NDArray[np.float64],
        medians: NDArray[np.float64],
        scales: NDArray[np.float64],
        outlyingness: NDArray[np.float64],
        retained_mask: NDArray[np.bool_],
        active_mask: NDArray[np.bool_],
        mu_s: NDArray[np.float64],
        alpha: float,
        cv_scores: dict[float, float],
    ) -> TRTMResult:
        m_hat, n_iter, converged = regularized_tyler(
            z_act, alpha=alpha, tol=self.tol, max_iter=self.max_iter
        )
        corr = scatter_to_correlation(m_hat)
        cov = np.outer(scales, scales) * corr
        cov = 0.5 * (cov + cov.T)
        eigvals = np.linalg.eigvalsh(cov)
        cond = float(eigvals[-1] / max(eigvals[0], QUADRATIC_EPS))

        res = TRTMResult(
            covariance_=cov,
            correlation_=corr,
            scales_=scales,
            medians_=medians,
            spatial_median_=mu_s,
            outlyingness_=outlyingness,
            retained_mask_=retained_mask,
            active_mask_=active_mask,
            alpha_=alpha,
            cv_scores_=cv_scores,
            n_iter_=n_iter,
            converged_=converged,
            condition_number_=cond,
        )
        self.result_ = res
        self.covariance_ = cov
        self.correlation_ = corr
        self.scales_ = scales
        self.medians_ = medians
        self.spatial_median_ = mu_s
        self.outlyingness_ = outlyingness
        self.retained_mask_ = retained_mask
        self.active_mask_ = active_mask
        self.alpha_ = alpha
        self.cv_scores_ = cv_scores
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.condition_number_ = cond
        return res


class TRTM(_BaseTRTM):
    """Projection-Screened Regularized Tyler's M-Estimator with 3-fold GMV-CV."""

    def __init__(
        self,
        gamma: float = DEFAULT_GAMMA,
        alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
        n_folds: int = DEFAULT_N_FOLDS,
        fold_mode: FoldMode = "strided",
        cv_space: CVSpace = "standardized",
        tol: float = TYLER_TOL,
        max_iter: int = TYLER_MAX_ITER,
        include_ones_direction: bool = True,
    ) -> None:
        super().__init__(
            gamma=gamma,
            tol=tol,
            max_iter=max_iter,
            include_ones_direction=include_ones_direction,
        )
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.n_folds = int(n_folds)
        self.fold_mode: FoldMode = fold_mode
        self.cv_space: CVSpace = cv_space

    def fit(self, X: NDArray[np.float64]) -> TRTM:
        """Fit TRTM covariance and correlation matrices on return matrix X of shape (T, N)."""
        z_act, medians, scales, outlyingness, retained_mask, active_mask, mu_s, _ = (
            self._screen_and_center(X)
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


class TRTMOr(_BaseTRTM):
    """Projection-Screened Regularized Tyler's M-Estimator with CWH plug-in shrinkage."""

    def fit(self, X: NDArray[np.float64]) -> TRTMOr:
        """Fit TRTM-Or on return matrix X of shape (T, N)."""
        z_act, medians, scales, outlyingness, retained_mask, active_mask, mu_s, _ = (
            self._screen_and_center(X)
        )
        alpha_cwh = cwh_plugin_alpha(z_act)
        self._finalize(
            z_act=z_act,
            medians=medians,
            scales=scales,
            outlyingness=outlyingness,
            retained_mask=retained_mask,
            active_mask=active_mask,
            mu_s=mu_s,
            alpha=alpha_cwh,
            cv_scores={alpha_cwh: float("nan")},
        )
        return self
