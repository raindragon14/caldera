"""Breakdown phase-transition & adaptive-gamma falsification experiment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from adaptive_gamma import AdaptiveGammaTRTM

from caldera import TRTM
from caldera.benchmarks.competitors import GMVTyler
from caldera.benchmarks.simulate import CrashType, generate_sparse_toeplitz
from caldera.estimator import solve_gmv_weights


def _gmv_ratio(cov: np.ndarray, sigma0: np.ndarray, opt_var: float) -> float:
    w = solve_gmv_weights(cov)
    return float((w @ sigma0 @ w) / opt_var)


def run_experiments(n_reps: int = 6) -> dict[str, Any]:
    """Run (epsilon, c, crash_type) phase transition and adaptive-gamma falsification."""
    n_assets = 50
    aspect_ratios = [0.5, 1.0, 1.5]
    epsilons = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    crash_types: list[CrashType] = ["synchronous", "two_cluster", "scattered"]

    phase_rows: list[dict[str, Any]] = []

    for c_type in crash_types:
        for c_val in aspect_ratios:
            n_obs = round(n_assets / c_val)
            for eps in epsilons:
                if c_type == "synchronous" and c_val == 0.5 and eps not in (0.0, 0.10, 0.20, 0.30):
                    continue
                if c_type != "synchronous" and (
                    c_val != 1.0 or eps not in (0.0, 0.10, 0.20, 0.30)
                ):
                    continue

                trtm_ratios: list[float] = []
                adapt_ratios: list[float] = []
                gmv_tyler_ratios: list[float] = []
                adapt_gammas: list[float] = []
                trtm_leak: list[float] = []
                adapt_leak: list[float] = []

                for rep in range(n_reps):
                    seed = 1000 + rep * 31 + int(eps * 100) + int(c_val * 10)
                    x_mat, sigma0, _, crash_mask = generate_sparse_toeplitz(
                        n_obs=n_obs,
                        n_assets=n_assets,
                        rho=0.5,
                        df=3.0,
                        crash_frac=eps,
                        crash_type=c_type,
                        crash_mag=5.0,
                        seed=seed,
                    )
                    w_opt = solve_gmv_weights(sigma0)
                    opt_var = float(w_opt @ sigma0 @ w_opt)

                    est_trtm = TRTM(gamma=0.75).fit(x_mat)
                    est_adapt = AdaptiveGammaTRTM().fit(x_mat)
                    est_untrim = GMVTyler().fit(x_mat)

                    assert est_trtm.covariance_ is not None
                    assert est_adapt.covariance_ is not None
                    assert est_untrim.covariance_ is not None
                    assert est_trtm.retained_mask_ is not None
                    assert est_adapt.retained_mask_ is not None
                    assert est_adapt.selected_gamma_ is not None

                    trtm_ratios.append(_gmv_ratio(est_trtm.covariance_, sigma0, opt_var))
                    adapt_ratios.append(_gmv_ratio(est_adapt.covariance_, sigma0, opt_var))
                    gmv_tyler_ratios.append(_gmv_ratio(est_untrim.covariance_, sigma0, opt_var))
                    adapt_gammas.append(est_adapt.selected_gamma_)

                    m_crash = int(np.sum(crash_mask))
                    if m_crash > 0:
                        trtm_leak.append(
                            float(np.sum(est_trtm.retained_mask_ & crash_mask)) / float(m_crash)
                        )
                        adapt_leak.append(
                            float(np.sum(est_adapt.retained_mask_ & crash_mask)) / float(m_crash)
                        )
                    else:
                        trtm_leak.append(0.0)
                        adapt_leak.append(0.0)

                row = {
                    "crash_type": c_type,
                    "c": c_val,
                    "T": n_obs,
                    "N": n_assets,
                    "epsilon": eps,
                    "trtm_gmv_ratio": round(float(np.mean(trtm_ratios)), 3),
                    "adaptive_gmv_ratio": round(float(np.mean(adapt_ratios)), 3),
                    "gmv_tyler_ratio": round(float(np.mean(gmv_tyler_ratios)), 3),
                    "adaptive_gamma_mean": round(float(np.mean(adapt_gammas)), 3),
                    "trtm_leak_frac": round(float(np.mean(trtm_leak)), 3),
                    "adaptive_leak_frac": round(float(np.mean(adapt_leak)), 3),
                }
                phase_rows.append(row)
                print(
                    f"[{c_type:11s} c={c_val:.1f} eps={eps:.2f}] "
                    f"TRTM={row['trtm_gmv_ratio']:.3f} (leak={row['trtm_leak_frac']:.2f}) | "
                    f"Adapt={row['adaptive_gmv_ratio']:.3f} (g={row['adaptive_gamma_mean']:.2f}, "
                    f"leak={row['adaptive_leak_frac']:.2f}) | "
                    f"Untrim={row['gmv_tyler_ratio']:.2f}",
                    flush=True,
                )

    return {"n_reps": n_reps, "N": n_assets, "rows": phase_rows}


if __name__ == "__main__":
    results = run_experiments(n_reps=6)
    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "breakdown_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved results to {out_path}")
