# caldera

[![CI](https://github.com/raindragon14/caldera/actions/workflows/ci.yml/badge.svg)](https://github.com/raindragon14/caldera/actions/workflows/ci.yml)

**Projection-Screened Regularized Tyler's M-Estimator (TRTM)** for singular ($N/T \ge 1$), heavy-tailed return panels under synchronous crashes. Untrimmed Tyler estimators break once aligned crashes exceed $1/N$ of the window (`7.96–9.50` GMV variance ratio); TRTM strips crashes via deterministic Stahel–Donoho projection screening and cuts variance ratios to `1.06–1.33` across $c \in [0.5, 1.5]$ (`59.44%` latest 60-day volatility on the bundled crypto panel).

Live VPS Risk Monitor: **https://caldera.reihanpandanarang.my.id**

---

## Quickstart

```bash
uv sync --all-extras
```

```python
import numpy as np
from caldera import TRTM

X = np.random.default_rng(42).standard_t(3, size=(40, 60))  # Singular c = 1.5
est = TRTM(gamma=0.75, fold_mode="strided", cv_space="standardized").fit(X)
cov, corr, alpha = est.covariance_, est.correlation_, est.alpha_
```

```bash
uv run caldera fit --input returns.parquet --output cov.npy
uv run caldera update-crypto --output data/live/crypto_top60.parquet --snapshot-dir src/caldera/web/fixtures
uv run caldera benchmark --universe crypto --window 60 --output ./tmp_bench
uv run caldera serve --host 127.0.0.1 --port 8001
```

---

## Headline results

60-asset, 160-day dense-factor + Toeplitz crypto-like panel ([`src/caldera/web/fixtures/summary.json`](src/caldera/web/fixtures/summary.json), $T = 60$ window, 100 OOS days, 3 crash episodes, 10 bps turnover):

| Estimator | Latest 60d Vol (%) | Full OOS Vol (%) | Daily Turnover (%) | Net Return (%) |
|---|---:|---:|---:|---:|
| **TRTM** | **59.44** | **59.63** | 8.80 | -33.48 |
| `R-NL` | 59.58 | 60.10 | 2.14 | -26.20 |
| `1/N` | 60.43 | 61.26 | 1.24 | -30.73 |
| `MRCD` | 61.59 | 61.67 | 26.82 | -85.97 |
| `RTM-CWH` | 65.59 | 63.04 | 29.86 | -31.83 |

Full 7-estimator table, 13-cell Monte Carlo breakdown grid, and algorithm details: [`docs/PRODUCTION_NOTES.md`](docs/PRODUCTION_NOTES.md) and [`research/REPORT.md`](research/REPORT.md).

---

## Production guardrails

| Regime / Trigger | Observed Failure | Mitigation |
|---|---|---|
| Crash rate $\epsilon \ge 1 - \gamma$ (`>= 25%`) | Shocks enter $H^*$; GMV ratio jumps to `8.851` ($\epsilon=0.30$) | Alert via `/api/outlyingness`; test `AdaptiveGammaTRTM` |
| $\epsilon = 0.25, c = 1.0$ under $t_3$ tails | 1D $O_t(Z)$ overlap (`9.7%` leak in 1/6 reps) | Keep manual crash-cluster override |
| Dense 1-factor + $3\times$ vol spread | `cv_space="standardized"` over-shrinks ($\alpha = 0.90$) | Use `TRTM(cv_space="covariance")` |
| High daily turnover from $H^*$ churn | Unconstrained turnover rises (`8.8%` vs `1.24%` `1/N`) | Use `fold_mode="contiguous"` and `long_only=True` |
| Clean / well-conditioned ($c < 0.5$) | 25% trimming tax (`1.364` vs `1.277` untrimmed at $c=1.5$) | Use `GMVTyler` or `AdaptiveGammaTRTM` ($\gamma \to 0.90$) |
| Halted or stablecoin-pegged asset | `DegenerateColumnScaleError` ($Q_n \le 10^{-15}$) | Filter zero-scale columns upstream |

Detailed failure mechanisms and calibration numbers: [`docs/PRODUCTION_NOTES.md`](docs/PRODUCTION_NOTES.md).

---

## VPS deployment & offline verification

Read-only `GET` endpoints (`/api/health`, `/api/summary`, `/api/outlyingness?limit=90`, `/api/rolling`, `/`) bound to `127.0.0.1:8001` under `512m` RAM and non-root UID `1000` (see [`docker/Caddyfile.example`](docker/Caddyfile.example)):

```bash
docker build -f docker/Dockerfile .
docker compose -f docker/docker-compose.yml up -d
```

```bash
uv run ruff check src tests research && uv run mypy src && uv run pytest -v
```
