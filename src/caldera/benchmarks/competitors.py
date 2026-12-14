"""Reference high-dimensional covariance estimator baselines."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import cho_factor, solve_triangular

from caldera.config import (
    ACTIVE_EPS,
    DEFAULT_ALPHA_GRID,
    DEFAULT_GAMMA,
    DEFAULT_N_FOLDS,
    QUADRATIC_EPS,
    TYLER_MAX_ITER,
    TYLER_TOL,
)
from caldera.estimator import CVSpace, FoldMode, select_alpha_gmv_cv
from caldera.scale import standardize_qn
from caldera.screening import stahel_donoho_outlyingness
from caldera.spatial import spatial_median
from caldera.tyler import cwh_plugin_alpha, regularized_tyler, scatter_to_correlation


def _center_full_active(Z: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Center standardized sample Z at its multivariate L1 spatial median."""
    mu_s = spatial_median(Z)
    centered = Z - mu_s[None, :]
    norms = np.linalg.norm(centered, axis=1)
    act = norms > ACTIVE_EPS
    if int(np.sum(act)) < 2:
        return centered, mu_s
    return centered[act], mu_s


def _pava_nonincreasing(values: NDArray[np.float64]) -> NDArray[np.float64]:
    """Pool Adjacent Violators Algorithm enforcing non-increasing order (for descending eigs)."""
    # Convert to non-decreasing on -values
    neg = -values
    blocks: list[list[float]] = []
    for val in neg:
        blocks.append([float(val), 1.0])
        while len(blocks) >= 2:
            s1, c1 = blocks[-2]
            s2, c2 = blocks[-1]
            if s1 / c1 > s2 / c2:
                blocks[-2] = [s1 + s2, c1 + c2]
                blocks.pop()
            else:
                break
    out = np.empty(values.shape[0], dtype=np.float64)
    idx = 0
    for s, c in blocks:
        cnt = int(c)
        mean_val = -(s / c)
        out[idx : idx + cnt] = mean_val
        idx += cnt
    return out


class LWQn:
    """Ledoit-Wolf (2004) linear shrinkage on Qn-standardized Z with scale restoration."""

    def __init__(self) -> None:
        self.covariance_: NDArray[np.float64] | None = None
        self.correlation_: NDArray[np.float64] | None = None
        self.alpha_: float | None = None

    def fit(self, X: NDArray[np.float64]) -> LWQn:
        z_mat, _, scales = standardize_qn(X)
        n_obs, n_assets = z_mat.shape
        z_c = z_mat - np.mean(z_mat, axis=0, keepdims=True)
        samp = (z_c.T @ z_c) / float(n_obs)
        samp = 0.5 * (samp + samp.T)

        mu = float(np.trace(samp)) / float(n_assets)
        eye = np.eye(n_assets, dtype=np.float64)
        diff_target = samp - mu * eye
        d_sq = float(np.sum(diff_target * diff_target))

        if d_sq <= QUADRATIC_EPS:
            delta = 1.0
        else:
            row_sq = np.sum(z_c * z_c, axis=1)
            quad_s = np.sum((z_c @ samp) * z_c, axis=1)
            samp_frob_sq = float(np.sum(samp * samp))
            beta_sq = float(np.mean(row_sq * row_sq - 2.0 * quad_s + samp_frob_sq)) / float(n_obs)
            delta = float(np.clip(beta_sq / d_sq, 0.0, 1.0))

        shrunk = delta * mu * eye + (1.0 - delta) * samp
        corr = scatter_to_correlation(shrunk)
        cov = np.outer(scales, scales) * corr
        cov = 0.5 * (cov + cov.T)

        self.alpha_ = delta
        self.correlation_ = corr
        self.covariance_ = cov
        return self


class RTMCWH:
    """Untrimmed Regularized Tyler M-estimator with Chen-Wiesel-Hero (2011) plug-in."""

    def __init__(self, tol: float = TYLER_TOL, max_iter: int = TYLER_MAX_ITER) -> None:
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.covariance_: NDArray[np.float64] | None = None
        self.correlation_: NDArray[np.float64] | None = None
        self.alpha_: float | None = None

    def fit(self, X: NDArray[np.float64]) -> RTMCWH:
        z_mat, _, scales = standardize_qn(X)
        z_act, _ = _center_full_active(z_mat)
        alpha = cwh_plugin_alpha(z_act)
        m_hat, _, _ = regularized_tyler(z_act, alpha=alpha, tol=self.tol, max_iter=self.max_iter)
        corr = scatter_to_correlation(m_hat)
        cov = np.outer(scales, scales) * corr
        cov = 0.5 * (cov + cov.T)
        self.alpha_ = alpha
        self.correlation_ = corr
        self.covariance_ = cov
        return self


class GMVTyler:
    """Untrimmed Regularized Tyler M-estimator tuned by 3-fold GMV-CV (ablation of TRTM)."""

    def __init__(
        self,
        alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID,
        n_folds: int = DEFAULT_N_FOLDS,
        fold_mode: FoldMode = "strided",
        cv_space: CVSpace = "standardized",
        tol: float = TYLER_TOL,
        max_iter: int = TYLER_MAX_ITER,
    ) -> None:
        self.alpha_grid = tuple(float(a) for a in alpha_grid)
        self.n_folds = int(n_folds)
        self.fold_mode: FoldMode = fold_mode
        self.cv_space: CVSpace = cv_space
        self.tol = float(tol)
        self.max_iter = int(max_iter)
        self.covariance_: NDArray[np.float64] | None = None
        self.correlation_: NDArray[np.float64] | None = None
        self.alpha_: float | None = None

    def fit(self, X: NDArray[np.float64]) -> GMVTyler:
        z_mat, _, scales = standardize_qn(X)
        z_act, _ = _center_full_active(z_mat)
        alpha_cv, _ = select_alpha_gmv_cv(
            Z_act=z_act,
            scales=scales,
            alpha_grid=self.alpha_grid,
            n_folds=self.n_folds,
            fold_mode=self.fold_mode,
            cv_space=self.cv_space,
            tol=self.tol,
            max_iter=self.max_iter,
        )
        m_hat, _, _ = regularized_tyler(
            z_act, alpha=alpha_cv, tol=self.tol, max_iter=self.max_iter
        )
        corr = scatter_to_correlation(m_hat)
        cov = np.outer(scales, scales) * corr
        cov = 0.5 * (cov + cov.T)
        self.alpha_ = alpha_cv
        self.correlation_ = corr
        self.covariance_ = cov
        return self


class MRCDLight:
    """Lightweight Boudt et al. (2020) MRCD with deterministic starts and kappa <= 50 bound."""

    def __init__(
        self,
        gamma: float = DEFAULT_GAMMA,
        max_cond: float = 50.0,
        max_csteps: int = 12,
    ) -> None:
        self.gamma = float(gamma)
        self.max_cond = float(max_cond)
        self.max_csteps = int(max_csteps)
        self.covariance_: NDArray[np.float64] | None = None
        self.correlation_: NDArray[np.float64] | None = None
        self.rho_: float | None = None

    def _regularize_subset(
        self, z_sub: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], float, float]:
        h_obs, n_assets = z_sub.shape
        mean = np.mean(z_sub, axis=0)
        centered = z_sub - mean[None, :]
        s_h = (centered.T @ centered) / float(max(h_obs - 1, 1))
        s_h = 0.5 * (s_h + s_h.T)
        eigs, vecs = np.linalg.eigh(s_h)
        eigs = np.maximum(eigs, 0.0)
        l_max = float(eigs[-1])
        l_min = float(eigs[0])

        # Target T_target = I_N -> eigenvalues of (1 - rho) S_H + rho I_N are (1-rho)*eig + rho
        if l_max <= QUADRATIC_EPS:
            rho = 1.0
        else:
            # Solve ((1 - rho) * l_max + rho) / ((1 - rho) * l_min + rho) <= max_cond
            num = l_max - self.max_cond * l_min
            denom = (l_max - 1.0) - self.max_cond * (l_min - 1.0)
            if num <= 0.0:
                rho = 1e-4
            elif abs(denom) <= QUADRATIC_EPS:
                rho = 0.5
            else:
                rho = float(np.clip(num / denom, 1e-4, 1.0))

        reg_eigs = np.maximum((1.0 - rho) * eigs + rho, 1e-12)
        k_mat = (vecs * reg_eigs[None, :]) @ vecs.T
        k_mat = 0.5 * (k_mat + k_mat.T)
        logdet = float(np.sum(np.log(reg_eigs)))
        return k_mat, rho, logdet

    def fit(self, X: NDArray[np.float64]) -> MRCDLight:
        z_mat, _, scales = standardize_qn(X)
        n_obs, _ = z_mat.shape
        h = max(int(math.ceil(self.gamma * n_obs)), 3)
        h = min(h, n_obs)

        # Deterministic initializers avoiding C-step sensitivity
        sd_scores = stahel_donoho_outlyingness(z_mat, include_ones=True)
        norms = np.linalg.norm(z_mat, axis=1)
        ones_proj = np.abs(z_mat.mean(axis=1))
        spatial_dist = np.linalg.norm(z_mat - spatial_median(z_mat)[None, :], axis=1)

        starts = [
            np.argsort(sd_scores, kind="mergesort")[:h],
            np.argsort(norms, kind="mergesort")[:h],
            np.argsort(ones_proj, kind="mergesort")[:h],
            np.argsort(spatial_dist, kind="mergesort")[:h],
        ]

        best_logdet = float("inf")
        best_k: NDArray[np.float64] | None = None
        best_rho = 0.5

        for start_idx in starts:
            curr_idx = np.sort(start_idx)
            curr_k, curr_rho, curr_logdet = self._regularize_subset(z_mat[curr_idx])
            for _ in range(self.max_csteps):
                mean_c = np.mean(z_mat[curr_idx], axis=0)
                centered_all = z_mat - mean_c[None, :]
                chol_l, _ = cho_factor(curr_k, lower=True, check_finite=False)
                whitened = solve_triangular(chol_l, centered_all.T, lower=True, check_finite=False)
                md_sq = np.sum(whitened * whitened, axis=0)
                next_idx = np.sort(np.argsort(md_sq, kind="mergesort")[:h])
                if np.array_equal(next_idx, curr_idx):
                    break
                next_k, next_rho, next_logdet = self._regularize_subset(z_mat[next_idx])
                if next_logdet >= curr_logdet - 1e-9:
                    curr_idx, curr_k, curr_rho, curr_logdet = (
                        next_idx,
                        next_k,
                        next_rho,
                        next_logdet,
                    )
                    break
                curr_idx, curr_k, curr_rho, curr_logdet = next_idx, next_k, next_rho, next_logdet

            if curr_logdet < best_logdet:
                best_logdet = curr_logdet
                best_k = curr_k
                best_rho = curr_rho

        if best_k is None:
            raise RuntimeError("MRCDLight failed to select a valid subset.")
        corr = scatter_to_correlation(best_k)
        cov = np.outer(scales, scales) * best_k
        cov = 0.5 * (cov + cov.T)

        self.rho_ = best_rho
        self.correlation_ = corr
        self.covariance_ = cov
        return self


class RNLLight:
    """Lightweight Hediger et al. (2023) R-NL: analytical nonlinear shrinkage on spatial-sign."""

    def __init__(self) -> None:
        self.covariance_: NDArray[np.float64] | None = None
        self.correlation_: NDArray[np.float64] | None = None

    def fit(self, X: NDArray[np.float64]) -> RNLLight:
        z_mat, _, scales = standardize_qn(X)
        z_act, _ = _center_full_active(z_mat)
        n_obs, n_assets = z_act.shape

        norms = np.maximum(np.linalg.norm(z_act, axis=1), QUADRATIC_EPS)
        u_mat = z_act / norms[:, None]
        s_sign = (float(n_assets) / float(n_obs)) * (u_mat.T @ u_mat)
        s_sign = 0.5 * (s_sign + s_sign.T)

        # Eigenvalues ascending -> reverse to descending
        eigvals_asc, eigvecs_asc = np.linalg.eigh(s_sign)
        lam = np.maximum(eigvals_asc[::-1], 0.0)
        vecs = eigvecs_asc[:, ::-1]

        c_ratio = float(n_assets) / float(n_obs)
        # Non-zero spectrum (up to min(N, T - 1))
        rank_cap = min(n_assets, max(n_obs - 1, 1))
        lam_pos = np.maximum(lam[:rank_cap], 1e-10)
        p_pos = lam_pos.size
        bw = float(max(n_obs, 2)) ** (-1.0 / 3.0)

        # Epanechnikov kernel density and Hilbert transform on non-zero eigenvalues
        # Following Ledoit & Wolf (2020) analytical formula
        h_bw = bw * lam_pos
        diff = lam_pos[None, :] - lam_pos[:, None]  # (p_pos, p_pos)
        u_ratio = diff / h_bw[None, :]
        in_supp = np.abs(u_ratio) < 1.0
        f_terms = np.where(in_supp, 0.75 * (1.0 - u_ratio * u_ratio) / h_bw[None, :], 0.0)
        f_hat = np.mean(f_terms, axis=1)

        # Principal-value Hilbert transform of Epanechnikov kernel
        # H[K](u) = (-3/4*u + 3/8*(1 - u^2)*ln|(1+u)/(1-u)|) / pi
        safe_u = np.where(np.abs(np.abs(u_ratio) - 1.0) < 1e-9, u_ratio + 1e-9, u_ratio)
        log_term = np.log(np.abs((1.0 + safe_u) / (1.0 - safe_u)))
        hilb_k = (-1.5 * safe_u + 0.75 * (1.0 - safe_u * safe_u) * log_term) / math.pi
        # When |u| == 0, log_term == 0 -> hilb_k == 0
        hilb_terms = hilb_k / h_bw[None, :]
        h_f = np.mean(hilb_terms, axis=1)

        pi_f = math.pi * c_ratio * lam_pos * f_hat
        real_part = 1.0 - c_ratio - c_ratio * lam_pos * h_f
        denom = real_part * real_part + pi_f * pi_f
        d_pos = np.where(denom > 1e-12, lam_pos / denom, lam_pos)
        d_pos = np.maximum(d_pos, 1e-8)
        d_pos = _pava_nonincreasing(d_pos)

        if rank_cap < n_assets:
            # Ledoit-Wolf (2020) Eq. (4.12) isotonic extension for singular regimes
            d_all = np.empty(n_assets, dtype=np.float64)
            d_all[:p_pos] = d_pos
            d_all[p_pos:] = d_pos[-1]
            d_all = _pava_nonincreasing(d_all)
        else:
            d_all = d_pos

        # Preserve total trace = N
        d_all *= float(n_assets) / max(float(np.sum(d_all)), QUADRATIC_EPS)
        shrunk = (vecs * d_all[None, :]) @ vecs.T
        corr = scatter_to_correlation(shrunk)
        cov = np.outer(scales, scales) * corr
        cov = 0.5 * (cov + cov.T)

        self.correlation_ = corr
        self.covariance_ = cov
        return self


class EqualWeight:
    """1/N portfolio covariance placeholder returning scaled identity."""

    def __init__(self) -> None:
        self.covariance_: NDArray[np.float64] | None = None
        self.correlation_: NDArray[np.float64] | None = None

    def fit(self, X: NDArray[np.float64]) -> EqualWeight:
        n_assets = X.shape[1]
        eye = np.eye(n_assets, dtype=np.float64)
        self.correlation_ = eye
        self.covariance_ = eye.copy()
        return self
