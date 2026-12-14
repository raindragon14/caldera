# Breakdown Phase Transition & Scale-Equivariant Adaptive Retention ($\gamma$)

## 1. Core Idea & Theoretical Edge

In `AJS_TRTM_manuscript.pdf` (Theorem 4), Projection-Screened Regularized Tyler's M-Estimator (`TRTM`) guarantees a finite-sample directional breakdown bound of $\epsilon^*_{\text{dir}}(\text{TRTM}) \ge \min(1 - \gamma, 0.5)$ ($25\%$ at default $\gamma = 0.75$). Section 5 of the manuscript highlights selecting $\gamma$ adaptively from tail-outlyingness diagnostics while preserving exact diagonal scale equivariance (Proposition 3) as an open problem.

**Hypothesis:** A rule depending solely on sorted Stahel–Donoho outlyingness scores $O_{(1)} \le \dots \le O_{(T)}$ preserves exact diagonal scale equivariance automatically, and can push empirical breakdown resistance to $\epsilon = 30\%$ while recovering clean-market efficiency ($\gamma \to 0.90$) when no crash cluster is present.

---

## 2. Iteration 1 (Falsified): `argmax` Relative Gap $O_{(k+1)} / O_{(k)}$

Our first rule scanned $k \in [\lceil 0.55 T \rceil, \lfloor 0.90 T \rfloor]$ for the largest relative jump $O_{(k+1)} / O_{(k)}$.

**Falsification evidence:** Under exponential crash magnitudes $E_t \sim \text{Exp}(0.5)$, the largest relative jump frequently occurs **inside** the heavy exponential crash tail rather than at the clean-to-crash boundary. At $N = 50, c = 1.0$, this caused `leak = 0.16–0.26` and GMV variance ratios of `3.36–4.86` at $\epsilon \in \{0.15, 0.20\}$ (where fixed $\gamma = 0.75$ stayed at `1.07–1.13`).

---

## 3. Iteration 2: First-Exit 50%-Core Envelope (`AdaptiveGammaTRTM`)

Because the lower 50% of sorted scores $O_{(1)}, \dots, O_{(\lfloor T/2 \rfloor)}$ remain crash-free for any $\epsilon < 0.50$, we construct a robust core baseline $(\text{med}_{50}, \text{MAD}_{50})$ strictly from that lower half. Scanning **upward** from $\lceil 0.55 T \rceil$ to $\lfloor 0.90 T \rfloor$, `select_adaptive_gamma` stops at the **first** row exceeding $\tau_z = 12.5$ core MADs and trims with a 2-row buffer (`research/adaptive_gamma.py`).

### Empirical Results ($N = 50$, Student-$t_3$, Sparse-Toeplitz $\rho = 0.5$, 6 Replications)

| Crash Type | $c = N/T$ | $\epsilon$ | `TRTM` ($\gamma=0.75$) Ratio | `AdaptiveGamma` Ratio | Mean $\hat{\gamma}$ | `TRTM` Leak | `Adapt` Leak | Untrimmed `GMV-Tyler` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Synchronous | 0.5 | 0.00 | 1.054 | **1.039** | 0.90 | 0.00 | 0.00 | 1.04 |
| Synchronous | 0.5 | 0.10 | 1.047 | **1.037** | 0.85 | 0.00 | 0.00 | 8.94 |
| Synchronous | 0.5 | 0.20 | 1.102 | **1.075** | 0.76 | 0.00 | 0.00 | 8.91 |
| Synchronous | 0.5 | 0.30 | 9.108 | **1.207** | 0.67 | 0.18 | **0.00** | 9.06 |
| Synchronous | 1.0 | 0.00 | 1.144 | **1.068** | 0.90 | 0.00 | 0.00 | 1.11 |
| Synchronous | 1.0 | 0.10 | 1.332 | **1.161** | 0.81 | 0.00 | 0.00 | 9.50 |
| Synchronous | 1.0 | 0.20 | 1.108 | 1.114 | 0.73 | 0.00 | 0.00 | 8.67 |
| Synchronous | 1.0 | 0.25 | **1.069** | 2.460 | 0.73 | 0.03 | 0.10 | 8.71 |
| Synchronous | 1.0 | 0.30 | 8.851 | **1.132** | 0.65 | 0.21 | **0.00** | 8.84 |
| Synchronous | 1.5 | 0.00 | 1.364 | **1.156** | 0.89 | 0.00 | 0.00 | 1.28 |
| Synchronous | 1.5 | 0.25 | 1.386 | **1.138** | 0.66 | 0.02 | **0.00** | 8.50 |
| Synchronous | 1.5 | 0.30 | 6.559 | **1.329** | 0.62 | 0.20 | **0.00** | 7.94 |
| Two-cluster | 1.0 | 0.30 | 1.289 | **1.083** | 0.64 | 0.22 | **0.00** | 1.23 |
| Scattered | 1.0 | 0.30 | 1.172 | **1.118** | 0.65 | 0.20 | **0.00** | 1.06 |

### Key Conclusions & Residual Failure Boundary

1. **Clean-Market Efficiency Gain:** Across all $\epsilon = 0.00$ cells, `AdaptiveGammaTRTM` retains $\hat{\gamma} \approx 0.89\text{–}0.90$ and lowers GMV variance ratio relative to fixed $\gamma = 0.75$ (`1.039` vs `1.054` at $c=0.5$, `1.068` vs `1.144` at $c=1.0$, `1.156` vs `1.364` at $c=1.5$).
2. **Breaking Past the 25% Ceiling:** At $\epsilon = 0.30$, fixed $\gamma = 0.75$ suffers structural breakdown (`6.559–9.108`), whereas First-Exit Core-Envelope trims down to $\hat{\gamma} \approx 0.62\text{–}0.67$ with `0.00` crash leakage and GMV ratios of `1.132–1.329`.
3. **Residual Failure Boundary ($\epsilon = 0.25, c = 1.0$):** Under high-dimensional Student-$t_3$ tails ($c = 1.0$), the upper tail of clean $O_t(Z)$ projections ($z \approx 13\text{–}24$) overlaps with the mildest exponential crashes when MAD along $\mathbf{1}_N$ widens at $\epsilon \ge 0.25$. This 1D overlap caused `0.10` leakage in one replication at $\epsilon = 0.25$ (`2.460`), marking the empirical limit of univariate $O_{(t)}$ thresholding without multivariate directional clustering.
