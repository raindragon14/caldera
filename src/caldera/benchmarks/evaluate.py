"""Rolling out-of-sample GMV evaluator and Fama-French 49 CSV parser."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import matplotlib
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize

from caldera.estimator import solve_gmv_weights

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


class CovarianceEstimator(Protocol):
    """Protocol for scikit-learn-style covariance estimators."""

    covariance_: NDArray[np.float64] | None

    def fit(self, X: NDArray[np.float64]) -> CovarianceEstimator: ...


@dataclass(slots=True)
class RollingSummaryRow:
    """Aggregate out-of-sample portfolio performance metrics for one estimator."""

    estimator: str
    annualized_vol_pct: float
    daily_turnover_pct: float
    net_return_pct: float


@dataclass(slots=True)
class RollingBenchmarkResult:
    """Outputs of a rolling GMV benchmark evaluation."""

    dates: list[str]
    rolling_vol_pct: dict[str, list[float]]
    summary: list[RollingSummaryRow]


def gmv_weights(cov: NDArray[np.float64], long_only: bool = False) -> NDArray[np.float64]:
    """Compute unconstrained or long-only GMV portfolio weights summing to 1."""
    if not long_only:
        return solve_gmv_weights(cov)

    n_assets = cov.shape[0]
    w0 = np.full(n_assets, 1.0 / float(n_assets), dtype=np.float64)
    sym_cov = 0.5 * (cov + cov.T)
    scale = max(float(np.trace(sym_cov)) / float(n_assets), 1e-12)
    cov_scaled = sym_cov / scale

    def obj(w: NDArray[np.float64]) -> float:
        return float(w @ cov_scaled @ w)

    def jac(w: NDArray[np.float64]) -> NDArray[np.float64]:
        grad: NDArray[np.float64] = 2.0 * (cov_scaled @ w)
        return grad

    res = minimize(
        obj,
        w0,
        jac=jac,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n_assets,
        constraints={"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},
        options={"ftol": 1e-10, "maxiter": 200},
    )
    w_opt: NDArray[np.float64] = np.clip(res.x, 0.0, 1.0)
    total = float(np.sum(w_opt))
    if total <= 1e-12:
        return w0
    norm_w: NDArray[np.float64] = w_opt / total
    return norm_w


def run_rolling_gmv_benchmark(
    returns: NDArray[np.float64],
    dates: list[str],
    estimators: dict[str, CovarianceEstimator],
    window: int = 60,
    long_only: bool = False,
    tc_bps: float = 10.0,
    annualization: int = 365,
    roll_vol_window: int = 60,
    output_dir: Path | None = None,
) -> RollingBenchmarkResult:
    """Run rolling out-of-sample GMV evaluation with drift-adjusted 10 bps turnover."""
    n_obs, n_assets = returns.shape
    if n_obs <= window + 1:
        raise ValueError(f"Need more than window ({window}) observations, got {n_obs}.")

    tc_rate = tc_bps * 1e-4
    oos_dates = dates[window:]
    n_oos = n_obs - window

    net_returns: dict[str, NDArray[np.float64]] = {
        name: np.zeros(n_oos, dtype=np.float64) for name in estimators
    }
    turnovers: dict[str, NDArray[np.float64]] = {
        name: np.zeros(n_oos, dtype=np.float64) for name in estimators
    }
    prev_drifted: dict[str, NDArray[np.float64] | None] = {name: None for name in estimators}

    for step in range(n_oos):
        t_idx = window + step
        train_x = returns[t_idx - window : t_idx]
        next_simple = np.exp(returns[t_idx]) - 1.0

        for name, est in estimators.items():
            est.fit(train_x)
            cov = est.covariance_
            if cov is None:
                raise RuntimeError(f"Estimator {name} did not produce covariance_.")
            w = gmv_weights(cov, long_only=long_only)
            prev_w = prev_drifted[name]
            # One-way turnover = 0.5 * sum(|w_t - w_{t-1}^+|)
            to = 0.0 if prev_w is None else 0.5 * float(np.sum(np.abs(w - prev_w)))

            gross_r = float(w @ next_simple)
            net_r = gross_r - tc_rate * to
            net_returns[name][step] = net_r
            turnovers[name][step] = to

            # Drift weights across day t_idx
            denom = 1.0 + gross_r
            if abs(denom) > 1e-12:
                prev_drifted[name] = w * (1.0 + next_simple) / denom
            else:
                prev_drifted[name] = np.full(n_assets, 1.0 / float(n_assets), dtype=np.float64)

    ann_factor = math.sqrt(float(annualization))
    rolling_vol_pct: dict[str, list[float]] = {}
    summary: list[RollingSummaryRow] = []

    for name in estimators:
        r_arr = net_returns[name]
        to_arr = turnovers[name]
        vol_ann = float(np.std(r_arr, ddof=1) * ann_factor * 100.0)
        mean_to = float(np.mean(to_arr) * 100.0)
        ann_net = float(np.mean(r_arr) * float(annualization) * 100.0)
        summary.append(
            RollingSummaryRow(
                estimator=name,
                annualized_vol_pct=round(vol_ann, 2),
                daily_turnover_pct=round(mean_to, 2),
                net_return_pct=round(ann_net, 2),
            )
        )

        series_vals: list[float] = []
        for idx in range(n_oos):
            lo = max(0, idx - roll_vol_window + 1)
            sub = r_arr[lo : idx + 1]
            if sub.size < 2:
                series_vals.append(0.0)
            else:
                series_vals.append(round(float(np.std(sub, ddof=1) * ann_factor * 100.0), 2))
        rolling_vol_pct[name] = series_vals

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        csv_path = output_dir / "benchmark_summary.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["estimator", "annualized_vol_pct", "daily_turnover_pct", "net_ret_pct"]
            )
            for row in summary:
                writer.writerow([
                    row.estimator,
                    row.annualized_vol_pct,
                    row.daily_turnover_pct,
                    row.net_return_pct,
                ])

        fig, ax = plt.subplots(figsize=(10, 4.8), dpi=140)
        x_axis = np.arange(n_oos)
        for name, vals in rolling_vol_pct.items():
            lw = 2.2 if name.startswith("TRTM") else 1.2
            ax.plot(x_axis, vals, label=name, linewidth=lw)
        ax.set_title(f"Rolling {roll_vol_window}-Day Annualized GMV Volatility (Window={window})")
        ax.set_ylabel("Annualized Volatility (%)")
        ax.set_xlabel("Out-of-Sample Day")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", ncol=2, fontsize=8)
        fig.tight_layout()
        fig.savefig(output_dir / "rolling_volatility.png")
        plt.close(fig)

    return RollingBenchmarkResult(dates=oos_dates, rolling_vol_pct=rolling_vol_pct, summary=summary)


def load_fama_french_49(csv_path: Path) -> tuple[list[str], NDArray[np.float64]]:
    """Parse Ken French 49 Industry Portfolios daily CSV into (dates, decimal_returns)."""
    dates: list[str] = []
    rows: list[list[float]] = []

    with csv_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            parts = [p.strip() for p in stripped.split(",")]
            if len(parts) < 50:
                continue
            date_token = parts[0]
            if not date_token.isdigit() or len(date_token) not in (6, 8):
                continue
            try:
                vals = [float(v) for v in parts[1:50]]
            except ValueError:
                continue
            if any(v <= -99.0 for v in vals):
                continue
            dates.append(date_token)
            rows.append([v / 100.0 for v in vals])

    if not rows:
        raise ValueError(f"No valid 49-industry rows parsed from {csv_path}.")
    return dates, np.asarray(rows, dtype=np.float64)
