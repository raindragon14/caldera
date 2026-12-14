"""Public Binance Spot Top-60 daily klines updater and web snapshot builder."""

from __future__ import annotations

import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import duckdb
import httpx
import numpy as np
import polars as pl
from numpy.typing import NDArray

from caldera import TRTM, __version__
from caldera.benchmarks.competitors import (
    RTMCWH,
    EqualWeight,
    GMVTyler,
    LWQn,
    MRCDLight,
    RNLLight,
)
from caldera.benchmarks.evaluate import gmv_weights

DEFAULT_CRYPTO_SYMBOLS: tuple[str, ...] = (
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "DOGEUSDT",
    "SOLUSDT", "TRXUSDT", "LTCUSDT", "LINKUSDT", "DOTUSDT", "BCHUSDT",
    "XLMUSDT", "ETCUSDT", "ATOMUSDT", "VETUSDT", "FILUSDT", "THETAUSDT",
    "ALGOUSDT", "XTZUSDT", "AAVEUSDT", "UNIUSDT", "SNXUSDT", "MKRUSDT",
    "COMPUSDT", "YFIUSDT", "SUSHIUSDT", "CRVUSDT", "GRTUSDT", "1INCHUSDT",
    "BATUSDT", "ZRXUSDT", "ENJUSDT", "MANAUSDT", "SANDUSDT", "CHZUSDT",
    "ZILUSDT", "ICXUSDT", "ONTUSDT", "QTUMUSDT", "IOSTUSDT", "RVNUSDT",
    "ZECUSDT", "DASHUSDT", "NEOUSDT", "WAVESUSDT", "OMGUSDT", "KAVAUSDT",
    "BANDUSDT", "RLCUSDT", "STORJUSDT", "ANKRUSDT", "RSRUSDT", "CELRUSDT",
    "COTIUSDT", "CTSIUSDT", "SKLUSDT", "LRCUSDT", "KNCUSDT", "RENUSDT",
)

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"


def fetch_binance_top60_klines(
    output_parquet: Path,
    days: int = 240,
    symbols: tuple[str, ...] | list[str] | None = None,
    timeout_s: float = 15.0,
) -> pl.DataFrame:
    """Fetch public Binance Spot daily klines, compute log-returns, and save to Parquet."""
    sym_list = list(symbols) if symbols is not None else list(DEFAULT_CRYPTO_SYMBOLS)
    limit = min(max(days + 1, 62), 1000)

    series_by_symbol: dict[str, dict[str, float]] = {}
    with httpx.Client(timeout=timeout_s) as client:
        for sym in sym_list:
            resp = client.get(
                BINANCE_KLINES_URL,
                params={"symbol": sym, "interval": "1d", "limit": limit},
            )
            resp.raise_for_status()
            rows = resp.json()
            closes: dict[str, float] = {}
            for kline in rows:
                open_ms = int(kline[0])
                day_str = datetime.fromtimestamp(open_ms / 1000.0, tz=UTC).strftime("%Y-%m-%d")
                closes[day_str] = float(kline[4])
            series_by_symbol[sym] = closes

    common_dates = sorted(set.intersection(*(set(v.keys()) for v in series_by_symbol.values())))
    if len(common_dates) < 62:
        raise RuntimeError(
            f"Insufficient overlapping dates across {len(sym_list)} symbols: {len(common_dates)}."
        )

    close_mat = np.array(
        [[series_by_symbol[sym][d] for sym in sym_list] for d in common_dates],
        dtype=np.float64,
    )
    log_rets = np.diff(np.log(np.maximum(close_mat, 1e-12)), axis=0)
    ret_dates = common_dates[1:]

    data: dict[str, Any] = {"date": ret_dates}
    for idx, sym in enumerate(sym_list):
        data[sym] = log_rets[:, idx]
    df = pl.DataFrame(data)

    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_parquet)
    return df


def query_parquet_duckdb(parquet_path: Path, sql: str) -> list[dict[str, Any]]:
    """Query a Caldera Parquet dataset using DuckDB."""
    con = duckdb.connect(database=":memory:")
    try:
        rel = con.execute(
            sql.replace("{parquet}", f"'{parquet_path.as_posix()}'")
        )
        cols = [desc[0] for desc in rel.description]
        return [dict(zip(cols, row, strict=True)) for row in rel.fetchall()]
    finally:
        con.close()


def _extract_returns(
    source: Path | pl.DataFrame,
) -> tuple[list[str], list[str], NDArray[np.float64]]:
    df = pl.read_parquet(source) if isinstance(source, Path) else source
    dates = [str(d) for d in df["date"].to_list()]
    asset_cols = [c for c in df.columns if c != "date"]
    mat = df.select(asset_cols).to_numpy().astype(np.float64)
    return dates, asset_cols, mat


def build_web_snapshots(
    source: Path | pl.DataFrame,
    snapshot_dir: Path,
    window: int = 60,
    annualization: int = 365,
) -> dict[str, Any]:
    """Compute TRTM & baseline rolling snapshots and write summary/outlyingness/rolling JSON."""
    dates, asset_cols, returns = _extract_returns(source)
    n_obs, n_assets = returns.shape
    if n_obs <= window + 2:
        raise ValueError(f"Need > {window + 2} observations, got {n_obs}.")

    estimators: dict[str, Any] = {
        "TRTM": TRTM(),
        "LW-Qn": LWQn(),
        "RTM-CWH": RTMCWH(),
        "GMV-Tyler": GMVTyler(),
        "MRCD": MRCDLight(),
        "R-NL": RNLLight(),
        "1/N": EqualWeight(),
    }

    n_oos = n_obs - window
    oos_dates = dates[window:]
    ann_factor = math.sqrt(float(annualization))

    net_returns: dict[str, NDArray[np.float64]] = {
        name: np.zeros(n_oos, dtype=np.float64) for name in estimators
    }
    turnovers: dict[str, NDArray[np.float64]] = {
        name: np.zeros(n_oos, dtype=np.float64) for name in estimators
    }
    prev_w: dict[str, NDArray[np.float64] | None] = {name: None for name in estimators}
    causal_outlyingness: list[dict[str, Any]] = []

    latest_trtm: TRTM | None = None
    for step in range(n_oos):
        t_idx = window + step
        train_x = returns[t_idx - window : t_idx]
        next_simple = np.exp(returns[t_idx]) - 1.0

        for name, est in estimators.items():
            est.fit(train_x)
            cov = est.covariance_
            assert cov is not None
            w = gmv_weights(cov, long_only=False)
            pw = prev_w[name]
            to = 0.0 if pw is None else 0.5 * float(np.sum(np.abs(w - pw)))
            gross = float(w @ next_simple)
            net_returns[name][step] = gross - 10e-4 * to
            turnovers[name][step] = to
            denom = 1.0 + gross
            prev_w[name] = (
                w * (1.0 + next_simple) / denom
                if abs(denom) > 1e-12
                else np.full(n_assets, 1.0 / float(n_assets), dtype=np.float64)
            )
            if name == "TRTM":
                latest_trtm = est
                assert est.outlyingness_ is not None and est.retained_mask_ is not None
                causal_outlyingness.append(
                    {
                        "date": dates[t_idx - 1],
                        "outlyingness": round(float(est.outlyingness_[-1]), 3),
                        "trimmed": bool(not est.retained_mask_[-1]),
                    }
                )

    # Also fit latest full window ending at last observation
    latest_est = TRTM().fit(returns[-window:])
    assert (
        latest_est.outlyingness_ is not None
        and latest_est.retained_mask_ is not None
        and latest_est.alpha_ is not None
        and latest_est.condition_number_ is not None
    )

    # Replace tail window entries with exact latest TRTM window scores for consistent terminal view
    tail_dates = dates[-window:]
    tail_map = {
        tail_dates[i]: {
            "date": tail_dates[i],
            "outlyingness": round(float(latest_est.outlyingness_[i]), 3),
            "trimmed": bool(not latest_est.retained_mask_[i]),
        }
        for i in range(window)
    }
    by_date = {row["date"]: row for row in causal_outlyingness}
    by_date.update(tail_map)
    all_outlyingness = [by_date[d] for d in sorted(by_date.keys())]

    rolling_series: dict[str, list[float]] = {}
    est_table: list[dict[str, Any]] = []
    for name in estimators:
        r_arr = net_returns[name]
        to_arr = turnovers[name]
        ann_vol = float(np.std(r_arr, ddof=1) * ann_factor * 100.0)
        mean_to = float(np.mean(to_arr) * 100.0)
        net_ret = float(np.mean(r_arr) * float(annualization) * 100.0)

        roll_vals: list[float] = []
        for idx in range(n_oos):
            lo = max(0, idx - 59)
            sub = r_arr[lo : idx + 1]
            val = 0.0 if sub.size < 2 else float(np.std(sub, ddof=1) * ann_factor * 100.0)
            roll_vals.append(round(val, 2))
        rolling_series[name] = roll_vals
        est_table.append(
            {
                "estimator": name,
                "latest_60d_vol_pct": roll_vals[-1],
                "full_ann_vol_pct": round(ann_vol, 2),
                "daily_turnover_pct": round(mean_to, 2),
                "net_return_pct": round(net_ret, 2),
            }
        )

    latest_date = dates[-1]
    latest_utc = f"{latest_date}T00:00:00Z"
    screened_crashes = int(np.sum(~latest_est.retained_mask_))
    assert latest_trtm is not None

    summary_payload = {
        "version": __version__,
        "latest_snapshot_utc": latest_utc,
        "latest_date": latest_date,
        "window": window,
        "n_assets": len(asset_cols),
        "n_oos_days": n_oos,
        "trtm_60d_vol_pct": rolling_series["TRTM"][-1],
        "equal_weight_60d_vol_pct": rolling_series["1/N"][-1],
        "screened_crash_count": screened_crashes,
        "selected_alpha_cv": round(float(latest_est.alpha_), 4),
        "condition_number": round(float(latest_est.condition_number_), 2),
        "estimators": est_table,
    }
    outlyingness_payload = {
        "latest_snapshot_utc": latest_utc,
        "window": window,
        "gamma": latest_est.gamma,
        "retained_count": int(np.sum(latest_est.retained_mask_)),
        "trimmed_count": screened_crashes,
        "days": all_outlyingness,
    }
    rolling_payload = {
        "latest_snapshot_utc": latest_utc,
        "window": window,
        "dates": oos_dates,
        "series": rolling_series,
    }

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    (snapshot_dir / "summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (snapshot_dir / "outlyingness.json").write_text(
        json.dumps(outlyingness_payload, indent=2), encoding="utf-8"
    )
    (snapshot_dir / "rolling.json").write_text(
        json.dumps(rolling_payload, indent=2), encoding="utf-8"
    )
    return summary_payload


def generate_offline_fixtures(
    fixture_dir: Path,
    n_days: int = 160,
    n_assets: int = 60,
    seed: int = 2026,
) -> dict[str, Any]:
    """Generate deterministic offline crypto-like panel and compute real TRTM snapshots."""
    rng = np.random.default_rng(seed)
    idx = np.arange(n_assets)
    r_toep = 0.72 ** np.abs(idx[:, None] - idx[None, :]).astype(np.float64)
    r_fac = np.full((n_assets, n_assets), 0.35, dtype=np.float64)
    np.fill_diagonal(r_fac, 1.0)
    r_mix = 0.65 * r_toep + 0.35 * r_fac
    np.fill_diagonal(r_mix, 1.0)

    d0 = np.linspace(0.032, 0.048, n_assets, dtype=np.float64)
    sigma0 = np.outer(d0, d0) * r_mix
    chol = np.linalg.cholesky(sigma0)
    z = rng.standard_normal((n_days, n_assets)) @ chol.T
    chi2 = rng.chisquare(4.5, size=n_days)
    x_mat = z * np.sqrt(2.5 / chi2)[:, None] + 0.0018

    # Inject 3 realistic synchronous crash episodes including inside latest 60-day window
    crash_days = [72, 112, 146]
    for day_i in crash_days:
        if day_i < n_days:
            mag = 3.2 * (1.0 + rng.exponential(0.35))
            x_mat[day_i] = (-mag * np.ones(n_assets) + 0.25 * rng.standard_normal(n_assets)) * d0

    start = date(2026, 5, 1)
    dates = [(start + timedelta(days=i)).isoformat() for i in range(n_days)]
    symbols = list(DEFAULT_CRYPTO_SYMBOLS[:n_assets])
    data: dict[str, Any] = {"date": dates}
    for j, sym in enumerate(symbols):
        data[sym] = x_mat[:, j]
    df = pl.DataFrame(data)
    return build_web_snapshots(df, snapshot_dir=fixture_dir, window=60, annualization=365)
