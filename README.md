# caldera: Projection Screening Keeps Singular Tyler Covariance Stable Under Synchronous Crashes

Untrimmed regularized Tyler estimators break down once aligned market-wide crashes exceed $1/N$ of the estimation window. On 50-asset Student-$t_3$ panels with $5\%\text{–}20\%$ crash rates, this pushes out-of-sample Global Minimum Variance (GMV) variance ratios from `1.11` to `7.96–9.50`. `caldera` implements the **Projection-Screened Regularized Tyler's M-Estimator (TRTM)**. It filters aligned crashes via deterministic Stahel–Donoho projection screening before Tyler estimation, returning GMV variance ratios to `1.06–1.33` across $c = N/T \in [0.5, 1.5]$. Once crash contamination reaches $1 - \gamma$ (`25%` at default $\gamma = 0.75$), the filter saturates and breaks predictably. Live VPS risk dashboard: **https://caldera.reihanpandanarang.my.id** (CORS-enabled for `https://reihanpandanarang.my.id`).

---

## Why untrimmed Tyler breaks at 1/N and how TRTM isolates crashes

Consider a daily 60-asset cryptocurrency portfolio ($N = 60$) rebalanced over a 60-day window ($T = 60$, singular boundary $c = 1.0$) during three market-wide liquidation days ($\epsilon = 5\% > 1/60 \approx 1.67\%$). Tyler's M-estimator normalizes each return vector by its radial Mahalanobis distance, so an aligned crash cluster along $-\mathbf{1}_N$ pulls the scatter matrix toward a rank-1 spike. In Chen–Wiesel–Hero (2011) plug-in shrinkage (`RTM-CWH`), aligned shocks also inflate $\operatorname{tr}(S_{\text{norm}}^2)$ and drive the plug-in weight $\hat{\alpha}_0$ below $2 / [T(\epsilon^2 - 1/N)]$ toward zero when regularization is needed most.

TRTM breaks this failure chain in three deterministic stages (`src/caldera/estimator.py`):

```
X (T x N)
  |-- Step 1 (scale.py) -----> Median & exact O(T log T) Qn scales -> Z = (X - m) D_pre^{-1}
  |-- Step 2 (screening.py) -> Stahel-Donoho O_t(Z) over sample rays + 1_N/sqrt(N) -> core H* (h = ceil(gamma*T))
  |-- Center (spatial.py) ---> Vardi-Zhang L1 spatial median mu_S on H* -> active vectors z_tilde
  '-- Step 3 (tyler.py) -----> Trace-normalized Cholesky Tyler (tr = N) + 3-fold GMV-CV -> D_pre R_hat D_pre
```

On our 60-asset window, Step 1 isolates marginal volatility scales via $Q_n$ (50% breakdown point). Step 2 then operates on scale-free rays $z_s / \|z_s\|_2$. It evaluates $O_t(Z)$ across every sample ray and $\mathbf{1}_N/\sqrt{N}$ in $O(T^2 N)$ operations without matrix inversion, so synchronous selloffs rank above the core and drop out of $H^*$. In Step 3, trace normalization ($\operatorname{tr}(\hat{M}) = N$) guarantees a unique positive-definite fixed point for every $\alpha \in (0, 1)$, including singular subsets where $h_{\text{act}} < N$ (for example, $c = 1.5$).

---

## Measured evidence across singular regimes and crash rates

### 1. Synchronous crash resistance on heavy-tailed panels

Across 6 replications per cell on 50-asset Student-$t_3$ sparse-Toeplitz panels ($\rho = 0.5$, heterogeneous marginal scales `0.02–0.06`, `research/results/breakdown_results.json`), untrimmed `GMV-Tyler` collapses at $\epsilon = 0.05$. By contrast, `TRTM` (`gamma=0.75`) keeps GMV variance ratios within `1.047–1.386` until $\epsilon$ reaches $0.25$:

| Aspect ratio $c = N/T$ | Crash rate $\epsilon$ | Untrimmed `GMV-Tyler` ratio | `TRTM` ($\gamma=0.75$) ratio | `TRTM` crash leakage | `AdaptiveGammaTRTM` ratio | `Adapt` crash leakage |
|---:|---:|---:|---:|---:|---:|---:|
| 0.5 ($T=100$) | 0.00 | 1.039 | 1.054 | 0.000 | **1.039** | 0.000 |
| 0.5 ($T=100$) | 0.10 | 8.937 | 1.047 | 0.000 | **1.037** | 0.000 |
| 0.5 ($T=100$) | 0.20 | 8.915 | 1.102 | 0.000 | **1.075** | 0.000 |
| 0.5 ($T=100$) | 0.30 | 9.058 | 9.108 | 0.178 | **1.207** | 0.000 |
| 1.0 ($T=50$) | 0.00 | 1.106 | 1.144 | 0.000 | **1.068** | 0.000 |
| 1.0 ($T=50$) | 0.05 | 7.956 | **1.062** | 0.000 | 1.064 | 0.000 |
| 1.0 ($T=50$) | 0.10 | 9.499 | 1.332 | 0.000 | **1.161** | 0.000 |
| 1.0 ($T=50$) | 0.20 | 8.667 | **1.108** | 0.000 | 1.114 | 0.000 |
| 1.0 ($T=50$) | 0.25 | 8.705 | **1.069** | 0.028 | 2.460 | 0.097 |
| 1.0 ($T=50$) | 0.30 | 8.841 | 8.851 | 0.211 | **1.132** | 0.000 |
| 1.5 ($T=33$) | 0.00 | 1.277 | 1.364 | 0.000 | **1.156** | 0.000 |
| 1.5 ($T=33$) | 0.25 | 8.497 | 1.386 | 0.021 | **1.138** | 0.000 |
| 1.5 ($T=33$) | 0.30 | 7.938 | 6.559 | 0.200 | **1.329** | 0.000 |

### 2. Offline 60-asset cryptocurrency-like rolling benchmark

We evaluate a bundled 60-asset, 160-day dense-factor + Toeplitz panel (`src/caldera/web/fixtures/summary.json`, $T = 60$ rolling window, 100 out-of-sample days, 3 injected crash episodes, 10 bps one-way transaction cost). `TRTM` trims 15 observations per window and records the lowest annualized volatility among all seven estimators: `59.44%` over the latest 60 days (versus `59.58%` for `R-NL` and `60.43%` for `1/N`) and `59.63%` over the full out-of-sample period (versus `59.74%` for `LW-Qn`):

| Estimator | Latest 60d Vol (%) | Full OOS Vol (%) | Daily Turnover (%) | Net Return (%) |
|---|---:|---:|---:|---:|
| **TRTM** | **59.44** | **59.63** | 8.80 | -33.48 |
| `R-NL` | 59.58 | 60.10 | 2.14 | -26.20 |
| `1/N` | 60.43 | 61.26 | 1.24 | -30.73 |
| `LW-Qn` | 61.33 | 59.74 | 18.49 | -4.77 |
| `GMV-Tyler` | 61.40 | 60.59 | 12.44 | -17.18 |
| `MRCD` | 61.59 | 61.67 | 26.82 | -85.97 |
| `RTM-CWH` | 65.59 | 63.04 | 29.86 | -31.83 |

---

## Where TRTM breaks or fails in production

Treat the following six regimes as operational guardrails before deploying `TRTM` in live allocation pipelines:

1. **Contamination exceeding $1 - \gamma$ (`>= 25%` of the window at default `gamma=0.75`).**
   When a 60-day window holds 15 or more crash days, aligned shocks enter $H^*$ and break Step 3. At $\epsilon = 0.30$ and $c = 1.0$, `TRTM` jumps from `1.108` to `8.851` (`21.1%` crash leakage). Monitor `/api/outlyingness` for clusters of high $O_t(Z)$ scores near the retained boundary, or test `AdaptiveGammaTRTM` (`research/adaptive_gamma.py`), which lowers `gamma` down to `0.55` when scores cross the 50%-core envelope.
2. **Borderline univariate outlyingness overlap at $\epsilon = 0.25, c = 1.0$.**
   Heavy Student-$t_3$ tails inflate clean $O_t(Z)$ projections while $25\%$ one-sided crashes widen MAD along $\mathbf{1}_N$. In one of six replications at $\epsilon = 0.25, c = 1.0$, mild crash rows overlapped clean tails. That overlap raised `AdaptiveGammaTRTM` leakage to `9.7%` and its GMV ratio to `2.460` (`research/REPORT.md`).
3. **Dense one-factor panels with wide cross-asset volatility spread under `cv_space="standardized"`.**
   When one factor dominates correlations ($\rho = 0.6$) and marginal volatilities span $3\times$ (`0.02` to `0.06`), standardized correlation weights satisfy $\hat{R}^{-1}\mathbf{1}_N \propto \mathbf{1}_N$ and miss volatility-ratio factor hedging. Cross-validation then over-shrinks toward $\alpha = 0.90$. Switch to `TRTM(cv_space="covariance")` when factor hedging dominates; this trades exact diagonal scale equivariance for global scale equivariance.
4. **Subset churn inflating unconstrained daily turnover.**
   Hard trimming `(1 - gamma) * T` observations each day changes the active subset $H^*$ even under stable regimes. That churn increases daily turnover in unconstrained portfolios. Set `fold_mode="contiguous"` and pass `long_only=True` in portfolio optimization (`caldera.benchmarks.evaluate.gmv_weights`) when transaction costs matter.
5. **Clean Gaussian or well-conditioned ($c < 0.5$) equity regimes.**
   Discarding 25% of observations when no crashes exist pays an estimation efficiency tax: on clean $t_3$ data at $c = 1.5$, fixed `TRTM(gamma=0.75)` scores `1.364` versus `1.277` for untrimmed `GMV-Tyler`.
6. **Zero-variance, halted, or stablecoin-pegged columns.**
   `standardize_qn` raises `DegenerateColumnScaleError` whenever any asset column has $Q_n \le 10^{-15}$ or non-finite values. Filter halted, delisted, or pegged pairs upstream before calling `.fit(X)`.

---

## Production quickstart: library, CLI, API, and VPS deployment

### Python API

```python
import numpy as np
from caldera import TRTM, TRTMOr

rng = np.random.default_rng(42)
X = rng.standard_t(3, size=(40, 60))  # Singular regime c = 1.5

est = TRTM(gamma=0.75, fold_mode="strided", cv_space="standardized").fit(X)
cov = est.covariance_
corr = est.correlation_
alpha = est.alpha_
```

### CLI & data pipeline

```bash
uv sync --all-extras

# Fit TRTM on CSV or Parquet returns
uv run caldera fit --input returns.parquet --output cov.npy

# Fetch public Binance Spot Top-60 daily klines -> Parquet & recompute web JSON snapshots
uv run caldera update-crypto --output data/live/crypto_top60.parquet --snapshot-dir src/caldera/web/fixtures

# Run rolling 60-day OOS GMV benchmark (crypto or ff49 CSV) -> CSV + PNG
uv run caldera benchmark --universe crypto --window 60 --output ./tmp_bench

# Start read-only FastAPI risk monitor
uv run caldera serve --host 127.0.0.1 --port 8001
```

### Read-only API & VPS container

- Endpoints are strictly `GET`-only (no upload or `POST` handlers) serving pre-computed JSON snapshots: `/api/health`, `/api/summary`, `/api/outlyingness?limit=90` (`limit <= 365`), `/api/rolling`, and `/`.
- Container profile (`docker/Dockerfile`, `docker/docker-compose.yml`) binds `127.0.0.1:8001` only, enforces `mem_limit: 512m`, `cpus: "0.5"`, `read_only: true`, and non-root UID `1000`, fronted by `docker/Caddyfile.example`.

```bash
docker build -f docker/Dockerfile .
docker compose -f docker/docker-compose.yml up -d
```

### Offline verification

```bash
uv run ruff check src tests research
uv run mypy src
uv run pytest -v
```

---

## Open questions

1. Can a multivariate directional gap criterion on projected signs isolate $\epsilon = 25\%$ crashes without hitting the 1D $O_t(Z)$ overlap observed in `research/REPORT.md`?
2. Does adding a soft turnover penalty directly inside the 3-fold GMV cross-validation objective preserve crash rejection while matching untrimmed `GMV-Tyler` rebalancing costs?
