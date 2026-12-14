# caldera

High-dimensional robust covariance estimation, reproducible empirical benchmarks, and a read-only VPS risk dashboard implementing the **Projection-Screened Regularized Tyler's M-Estimator (TRTM)**.

Live Demo: **https://caldera.reihanpandanarang.my.id** (CORS-enabled for `https://reihanpandanarang.my.id`)

---

## Why TRTM?

When asset dimension $N$ approaches or exceeds the estimation window $T$ ($c = N/T \ge 1$) under heavy-tailed returns and synchronous multi-asset crashes:

- **Untrimmed Regularized Tyler (`RTM-CWH`, `GMV-Tyler`)** breaks down once aligned crashes exceed $1/N$ of the sample; Chen–Wiesel–Hero (2011) plug-in shrinkage collapses toward zero under aligned jumps.
- **Minimum Regularized Covariance Determinant (`MRCD`)** resists crashes via subset trimming, but loses efficiency under heavy-tailed core returns (e.g., Student-$t_3$).
- **Analytical Nonlinear Shrinkage (`NLW`, `R-NL`)** destabilizes near the singular boundary $c = 1$ on densely correlated panels such as cryptocurrencies.

---

## Algorithm 1: Projection-Screened Regularized Tyler's M-Estimator

Given return matrix $X = (x_1, \dots, x_T)^\top \in \mathbb{R}^{T \times N}$ ($T \ge 4$, $N \ge 2$), retention fraction $\gamma \in (0.5, 1)$ (default `0.75`), shrinkage grid $\mathcal{A} = \{0.03, 0.06, 0.12, 0.24, 0.42, 0.65, 0.90\}$, and $K = 3$ folds:

1. **Standardization (Step 1):** Compute column medians $\hat{m}_j$ and Gaussian-consistent Rousseeuw–Croux $Q_n$ dispersions $\hat{\sigma}_{j, Q_n}$ (exact $O(T \log T)$ binary search for $T > 64$), forming $\hat{D}_{\text{pre}}$ and $z_t = \hat{D}_{\text{pre}}^{-1}(x_t - \hat{m})$.
2. **Projection Screening (Step 2):** Build deterministic unit directions $\mathcal{U}(Z) = \{\mathbf{1}_N/\sqrt{N}\} \cup \{z_s / \|z_s\|_2 : \|z_s\|_2 > 10^{-12}\}$, evaluate Stahel–Donoho outlyingness $O_t(Z)$, and retain the $h = \max(\lceil \gamma T \rceil, 3)$ rows with smallest $O_t(Z)$ in $H^*$.
3. **Spatial Centering:** Compute the multivariate $L_1$ spatial median $\hat{\mu}_{S, H^*}$ via the modified Weiszfeld algorithm and form active vectors $\tilde{z}_t = z_t - \hat{\mu}_{S, H^*}$ ($\|\tilde{z}_t\|_2 > 10^{-14}$).
4. **GMV Cross-Validation (Step 3):** Split $H^*_{\text{act}}$ into $K = 3$ deterministic strided (or contiguous) folds, solve trace-normalized regularized Tyler fixed points via Cholesky warm-started downward from $\alpha = 0.90 \to 0.03$, normalize each fold scatter to unit diagonal $\hat{R}_{-k}(\alpha)$, and select $\hat{\alpha}_{\text{CV}}$ minimizing out-of-sample standardized (or covariance-space) GMV variance.
5. **Refit & Scale Restoration:** Refit at $\hat{\alpha}_{\text{CV}}$ on $H^*_{\text{act}}$, normalize to unit-diagonal correlation $\hat{R}_{\text{TRTM}}$, and return $\hat{\Sigma}_{\text{TRTM}} = \hat{D}_{\text{pre}} \hat{R}_{\text{TRTM}} \hat{D}_{\text{pre}}$.

---

## Quickstart (Python Library)

```python
import numpy as np
from caldera import TRTM, TRTMOr

rng = np.random.default_rng(42)
X = rng.standard_t(3, size=(40, 60))  # Singular regime c = 1.5

model = TRTM(gamma=0.75, fold_mode="strided", cv_space="standardized").fit(X)
cov = model.covariance_
corr = model.correlation_
alpha = model.alpha_
```

---

## Benchmark Summary (Offline 60-Asset Crypto-Like Panel, $T=60$ Window, 10 bps Turnover)

Generated directly by `caldera` in [`src/caldera/web/fixtures/summary.json`](src/caldera/web/fixtures/summary.json):

| Estimator | Latest 60d Vol (%) | Full OOS Vol (%) | Daily Turnover (%) | Net Return (%) |
|---|---:|---:|---:|---:|
| **TRTM** | **59.44** | **59.63** | 8.80 | -33.48 |
| `R-NL` | 59.58 | 60.10 | 2.14 | -26.20 |
| `1/N` | 60.43 | 61.26 | 1.24 | -30.73 |
| `LW-Qn` | 61.33 | 59.74 | 18.49 | -4.77 |
| `GMV-Tyler` | 61.40 | 60.59 | 12.44 | -17.18 |
| `MRCD` | 61.59 | 61.67 | 26.82 | -85.97 |
| `RTM-CWH` | 65.59 | 63.04 | 29.86 | -31.83 |

See also the dedicated research investigation on breakdown phase transitions and scale-equivariant adaptive retention ($\gamma$) in [`research/REPORT.md`](research/REPORT.md).

---

## CLI Commands

```bash
# Install with uv
uv sync --all-extras

# Fit TRTM on a CSV or Parquet return matrix
uv run caldera fit --input returns.parquet --output cov.npy

# Fetch Binance Spot Top-60 daily klines -> Parquet & recompute web JSON snapshots
uv run caldera update-crypto --output data/live/crypto_top60.parquet --snapshot-dir src/caldera/web/fixtures

# Run rolling 60-day OOS GMV benchmark (crypto or ff49 CSV) -> CSV + PNG
uv run caldera benchmark --universe crypto --window 60 --output ./tmp_bench

# Start read-only FastAPI risk monitor
uv run caldera serve --host 127.0.0.1 --port 8001
```

---

## Docker & VPS Deployment

```bash
docker build -f docker/Dockerfile .
docker compose -f docker/docker-compose.yml up -d
```

- **Binding:** `127.0.0.1:8001` only (paired with [`docker/Caddyfile.example`](docker/Caddyfile.example) for `https://caldera.reihanpandanarang.my.id`).
- **Limits:** `mem_limit: 512m`, `cpus: 0.5`, non-root UID `1000`, read-only filesystem, strictly read-only `GET` endpoints (`/api/health`, `/api/summary`, `/api/outlyingness`, `/api/rolling`, `/`).

---

## Offline Verification

```bash
uv run ruff check src tests research
uv run mypy src
uv run pytest -v
```
