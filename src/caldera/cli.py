"""Command-line interface for caldera: fit, update-crypto, benchmark, serve."""

from __future__ import annotations

import argparse
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import uvicorn

from caldera import TRTM
from caldera.benchmarks.competitors import (
    RTMCWH,
    EqualWeight,
    GMVTyler,
    LWQn,
    MRCDLight,
    RNLLight,
)
from caldera.benchmarks.evaluate import (
    CovarianceEstimator,
    load_fama_french_49,
    run_rolling_gmv_benchmark,
)
from caldera.benchmarks.simulate import generate_dense_one_factor
from caldera.ingest.binance import build_web_snapshots, fetch_binance_top60_klines


def _cmd_fit(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if in_path.suffix.lower() == ".parquet":
        df = pl.read_parquet(in_path)
        cols = [c for c in df.columns if c != "date"]
        x_mat = df.select(cols).to_numpy().astype(np.float64)
    else:
        x_mat = np.loadtxt(in_path, delimiter=",", dtype=np.float64)

    est = TRTM(
        gamma=args.gamma,
        fold_mode=args.fold_mode,
        cv_space=args.cv_space,
    ).fit(x_mat)

    assert est.alpha_ is not None and est.condition_number_ is not None
    assert est.retained_mask_ is not None
    summary = {
        "shape": list(x_mat.shape),
        "alpha_cv": est.alpha_,
        "condition_number": round(est.condition_number_, 4),
        "retained_rows": int(np.sum(est.retained_mask_)),
        "trimmed_rows": int(np.sum(~est.retained_mask_)),
    }
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        assert est.covariance_ is not None
        np.save(out_path, est.covariance_)
        summary["saved_covariance"] = str(out_path)

    print(json.dumps(summary, indent=2))
    return 0


def _cmd_update_crypto(args: argparse.Namespace) -> int:
    out_parquet = Path(args.output)
    df = fetch_binance_top60_klines(output_parquet=out_parquet, days=args.days)
    snapshot_dir = Path(args.snapshot_dir)
    summary = build_web_snapshots(df, snapshot_dir=snapshot_dir, window=args.window)
    print(json.dumps({"parquet": str(out_parquet), "summary": summary}, indent=2))
    return 0


def _cmd_benchmark(args: argparse.Namespace) -> int:
    out_dir = Path(args.output)
    if args.universe == "ff49":
        if not args.input:
            raise ValueError("--input <ff49_csv> is required for --universe ff49.")
        dates, returns = load_fama_french_49(Path(args.input))
        annualization = 252
    elif args.universe == "crypto":
        if args.input:
            df = pl.read_parquet(Path(args.input))
            dates = [str(d) for d in df["date"].to_list()]
            cols = [c for c in df.columns if c != "date"]
            returns = df.select(cols).to_numpy().astype(np.float64)
        else:
            # Deterministic offline crypto-like dense-factor benchmark
            n_days = max(args.window + 100, 160)
            returns, _, _, _ = generate_dense_one_factor(
                n_obs=n_days,
                n_assets=60,
                rho=0.6,
                df=3.5,
                crash_frac=0.05,
                seed=42,
            )
            start = date(2026, 1, 1)
            dates = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
        annualization = 365
    else:
        raise ValueError(f"Unknown universe: {args.universe}")

    estimators: dict[str, CovarianceEstimator] = {
        "TRTM": TRTM(),
        "LW-Qn": LWQn(),
        "RTM-CWH": RTMCWH(),
        "GMV-Tyler": GMVTyler(),
        "MRCD": MRCDLight(),
        "R-NL": RNLLight(),
        "1/N": EqualWeight(),
    }
    res = run_rolling_gmv_benchmark(
        returns=returns,
        dates=dates,
        estimators=estimators,
        window=args.window,
        long_only=args.long_only,
        tc_bps=10.0,
        annualization=annualization,
        output_dir=out_dir,
    )
    print(
        json.dumps(
            [
                {
                    "estimator": r.estimator,
                    "annualized_vol_pct": r.annualized_vol_pct,
                    "daily_turnover_pct": r.daily_turnover_pct,
                    "net_return_pct": r.net_return_pct,
                }
                for r in res.summary
            ],
            indent=2,
        )
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir else None
    from caldera.web.app import create_app

    fastapi_app = create_app(data_dir=data_dir)
    uvicorn.run(fastapi_app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="caldera",
        description="Projection-Screened Regularized Tyler's M-Estimator (TRTM) CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_fit = sub.add_parser("fit", help="Fit TRTM on a CSV or Parquet return matrix.")
    p_fit.add_argument("--input", required=True, help="Path to CSV or Parquet file.")
    p_fit.add_argument("--output", default=None, help="Optional .npy path to save covariance.")
    p_fit.add_argument("--gamma", type=float, default=0.75)
    p_fit.add_argument("--fold-mode", choices=["strided", "contiguous"], default="strided")
    p_fit.add_argument("--cv-space", choices=["standardized", "covariance"], default="standardized")
    p_fit.set_defaults(func=_cmd_fit)

    p_upd = sub.add_parser(
        "update-crypto",
        help="Fetch Binance Spot Top-60 daily klines -> Parquet & web JSON snapshots.",
    )
    p_upd.add_argument("--output", required=True, help="Output Parquet path.")
    p_upd.add_argument("--days", type=int, default=240)
    p_upd.add_argument("--window", type=int, default=60)
    p_upd.add_argument(
        "--snapshot-dir",
        default="src/caldera/web/fixtures",
        help="Directory for pre-rendered JSON snapshots.",
    )
    p_upd.set_defaults(func=_cmd_update_crypto)

    p_bench = sub.add_parser("benchmark", help="Run rolling OOS GMV benchmark evaluation.")
    p_bench.add_argument("--universe", choices=["crypto", "ff49"], default="crypto")
    p_bench.add_argument("--input", default=None, help="Optional Parquet (crypto) or CSV (ff49).")
    p_bench.add_argument("--window", type=int, default=60)
    p_bench.add_argument("--long-only", action="store_true")
    p_bench.add_argument("--output", required=True, help="Output directory for CSV + PNG.")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_srv = sub.add_parser("serve", help="Start the read-only FastAPI risk monitor.")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8001)
    p_srv.add_argument("--data-dir", default=None, help="Directory with JSON snapshots.")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    code: int = args.func(args)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
