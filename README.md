# Portfolio Optimization with Convex & Non-Convex Models
 
Markowitz mean-variance portfolio optimization on 10 US tech stocks, solved with **CVXPY**. The project builds the original convex model, proves it is convex, breaks convexity with a realistic constraint, then restores it and compares the three cases.
 
**Stocks:** AAPL, AMD, AMZN, AVGO, GOOGL, META, MSFT, NVDA, ORCL, TSLA
 
---
 
## Table of Contents
 
1. [Team & Responsibilities](#1-team--responsibilities)
2. [Dataset & Preprocessing (Member 1)](#2-dataset--preprocessing-member-1)
3. [Financial Model Formulation (Member 2)](#3-financial-model-formulation-member-2)
4. [Original Convex Model in CVXPY (Member 3)](#4-original-convex-model-in-cvxpy-member-3)
5. [Convexity Proof (Member 4)](#5-convexity-proof-member-4)
6. [Non-Convex Model & Restoring Convexity (Member 5)](#6-non-convex-model--restoring-convexity-member-5)
7. [Visualization, Comparison & Presentation (Member 6)](#7-visualization-comparison--presentation-member-6)
8. [Repository Structure](#8-repository-structure)
9. [How to Run](#9-how-to-run)
10. [Limitations](#10-limitations)
---
 
## 1. Team & Responsibilities
 
| Member | Role | Deliverable |
|---|---|---|
| 1 | Dataset Collection & Preprocessing | Clean dataset ready for use |
| 2 | Financial Model Formulation | Complete mathematical model |
| 3 | Original Convex Model Using CVXPY | Model code and its results |
| 4 | Determine Convexity & Mathematical Proof | Mathematical convexity proof |
| 5 | Non-Convex Model & Restore Convexity | Modified model, restored model, and their results |
| 6 | Visualization, Comparison & Presentation | Plots, report, and final presentation |
 
*(Add member names next to each role.)*
 
---
 
## 2. Dataset & Preprocessing (Member 1)
 
**Source file:** `us_tech_giants_daily_history.txt` (daily OHLCV history).
 
| Item | Value |
|---|---|
| Raw rows | 126,329 |
| Raw columns | Date, Ticker, Open, High, Low, Close, Adj Close, Volume, Stock Splits, Dividends |
| Tickers in file | the 10 stocks above plus `^GSPC`, `^TNX`, `^VIX` |
| Raw date range | 1927-12-30 to 2026-11-19 |
 
**Cleaning steps** (all in `Financial_Data_Analysis.ipynb`):
 
1. Verified required columns exist: `Date, Ticker, Open, High, Low, Close, Adj Close, Volume`.
2. Converted `Date` to datetime and price/volume columns to numeric.
3. Checked and dropped missing values, duplicates on (`Date`, `Ticker`), infinite values, non-positive prices, and rows where `High < Low`. The raw file had none of these issues.
4. Kept the 10 target stocks and pivoted `Adj Close` into a wide table (dates × tickers).
5. Restricted to dates from **2015-01-02** and dropped any day with a missing price.
6. Computed daily returns with `pct_change()`.
7. Ran final validation asserts (no NaN/inf, 10 columns, sorted dates, returns aligned with prices).
**Outputs:**
 
| File | Shape | Description |
|---|---|---|
| `prices_adj_close.csv` | 2988 × 10 | Adjusted close prices, 2015-01-02 to 2026-11-18 |
| `daily_returns.csv` | 2987 × 10 | Daily simple returns |
 
---
 
## 3. Financial Model Formulation (Member 2)
 
**Decision variables:** $w \in \mathbb{R}^{10}$, where $w_i$ is the fraction of capital invested in stock $i$.
 
**Parameters** (annualized with 252 trading days):
 
- Expected returns: $\mu = 252 \cdot \mathbb{E}[R]$
- Covariance matrix: $\Sigma = 252 \cdot \text{Cov}(R)$
- Target return: $R_{target} = \frac{1}{10}\sum_i \mu_i \approx 35.28\%$ (the return of an equal-weight portfolio)
**Model:**
 
$$
\begin{aligned}
\min_{w \in \mathbb{R}^{10}} \quad & w^T \Sigma w \\
\text{s.t.} \quad & \mathbf{1}^T w = 1 \\
& \mu^T w \ge R_{target} \\
& w \ge 0
\end{aligned}
$$
 
Annualized statistics from the cleaned data:
 
| Ticker | Expected return | Volatility |
|---|---|---|
| AAPL | 26.72% | 28.64% |
| AMD | 62.46% | 60.30% |
| AMZN | 29.53% | 33.11% |
| AVGO | 40.40% | 39.76% |
| GOOGL | 24.33% | 29.26% |
| META | 24.75% | 38.00% |
| MSFT | 25.34% | 27.61% |
| NVDA | 59.99% | 48.10% |
| ORCL | 15.47% | 35.02% |
| TSLA | 43.75% | 56.98% |
 
---
 
## 4. Original Convex Model in CVXPY (Member 3)
 
```python
import cvxpy as cp
 
w = cp.Variable(n)
objective = cp.Minimize(cp.quad_form(w, Sigma))
constraints = [cp.sum(w) == 1, mu @ w >= target_return, w >= 0]
problem = cp.Problem(objective, constraints)
problem.solve()
```
 
Outputs to report: optimal weights `w.value`, portfolio return `mu @ w`, and risk `sqrt(w' Sigma w)`.
 
Approximate result (reconstructed from the 4-decimal $\mu$ and $\Sigma$ printed in the notebook; re-run the notebook for exact values):
 
| Variance | Volatility | Return | Stocks held |
|---|---|---|---|
| ~0.0731 | ~27.03% | ~35.27% | 9 (META ≈ 0) |
 
---
 
## 5. Convexity Proof (Member 4)
 
Full proof is in the separate deliverable *Mathematical Convexity Proof*. Summary:
 
- **Objective:** $f(w) = w^T\Sigma w$ is a quadratic form with Hessian $\nabla^2 f = 2\Sigma$.
- **$\Sigma \succeq 0$:** it is a scaled sum of outer products of centered returns, so $x^T\Sigma x = \frac{252}{T-1}\sum_t \big(x^T(R_t-\bar r)\big)^2 \ge 0$.
- **Variance is convex:** by the second-order condition, and directly from the definition since
  $\theta f(x) + (1-\theta) f(y) - f(\theta x + (1-\theta) y) = \theta(1-\theta)(x-y)^T\Sigma(x-y) \ge 0$.
- **Constraints are convex:** a hyperplane (budget), a halfspace (target return), and the nonnegative orthant (no short-selling). Their intersection is convex, bounded, and nonempty (the equal-weight portfolio is feasible).
- **Conclusion:** convex objective over a convex feasible set is a convex quadratic program, so every local minimum is global and CVXPY can solve it reliably.
---
 
## 6. Non-Convex Model & Restoring Convexity (Member 5)
 
**Modified model:** the original model plus
 
$$\|w\|_0 \le K = 4 \qquad\text{and}\qquad w_i = 0 \;\text{ or }\; w_i \ge \delta = 5\%$$
 
(at most 4 stocks, and any purchased stock must be at least 5% of the portfolio).
 
**Why it is non-convex:** the feasible set is a union of lower-dimensional pieces, one per allowed set of stocks, and each variable's domain $\{0\}\cup[\delta,1]$ has a gap. Two feasible 4-stock portfolios can have a midpoint with 5 stocks, which violates the constraint. The objective is still convex; the feasible set is not.
 
**Solving it:** CVXPY rejects the constraint (not DCP). With only 10 stocks the model is solved exactly by enumerating all stock subsets of size 1 to 4 (385 convex QPs). A greedy forward-selection heuristic returned a worse portfolio, which illustrates the local-optima risk.
 
**Restoring convexity:**
 
1. **Remove the constraint:** back to the original model; gives a lower bound on risk.
2. **Binary relaxation** ($z \in [0,1]$): returns the original solution, so it is too weak to be useful here.
3. **Reweighted $\ell_1$ + polish:** repeatedly solve a convex QP with penalty $\lambda\sum_i c_i w_i$, $c_i = 1/(w_i+\epsilon)$; keep the 4 largest weights; re-solve a convex QP on that support with $w_i \ge \delta$. Results depend on $\lambda$; $\lambda = 0.0005$ recovered the exact optimum.
**Results** (approximate, see Limitations):
 
| Model | Variance | Volatility | Return | Stocks |
|---|---|---|---|---|
| Original (convex) | 0.07308 | 27.03% | 35.27% | 9 |
| Modified (non-convex, exact) | 0.07688 | 27.73% | 35.27% | 4 |
| Restored (reweighted $\ell_1$ + polish) | 0.07688 | 27.73% | 35.27% | 4 |
 
Optimal 4-stock portfolio: AAPL 33.5%, MSFT 29.7%, NVDA 20.1%, AVGO 16.7%.
 
The cardinality/minimum-buy-in constraint costs about +5.2% variance (+2.6% volatility).
 
**Code:** `Member5_NonConvex_Model.ipynb` (append after Section 10 of the main notebook; it reuses `mu_annual`, `cov_annual`, `target_return`).
 
---
 
## 7. Visualization, Comparison & Presentation (Member 6)
 
Planned outputs:
 
- Stock price trends (normalized adjusted close, 2015 to 2026)
- Portfolio allocation charts (pie/bar) for the three cases
- Risk vs. return plot (individual stocks and the three portfolios)
- Side-by-side comparison of Original, Modified (non-convex) and Restored models
- Final report and presentation
*(Link the figures, report, and slides here once ready.)*
 
---
 
## 8. Repository Structure
 
*Adjust to match the actual repository.*
 
```
.
├── Financial_Data_Analysis.ipynb      # Members 1-3: data, formulation, original CVXPY model
├── Member5_NonConvex_Model.ipynb      # Member 5: non-convex model and restored convexity
├── us_tech_giants_daily_history.txt   # raw dataset
├── prices_adj_close.csv               # cleaned prices
├── daily_returns.csv                  # cleaned daily returns
├── docs/
│   ├── convexity_proof                # Member 4 deliverable
│   └── report / presentation          # Member 6 deliverables
└── README.md
```
 
---
 
## 9. How to Run
 
```bash
pip install cvxpy numpy pandas matplotlib seaborn plotly scipy scikit-learn statsmodels jupyter
jupyter notebook Financial_Data_Analysis.ipynb
```
 
1. Run `Financial_Data_Analysis.ipynb` top to bottom (needs `us_tech_giants_daily_history.txt` in the same folder). It produces `prices_adj_close.csv` and `daily_returns.csv`.
2. Run `Member5_NonConvex_Model.ipynb` cells after the variables `mu_annual`, `cov_annual`, and `target_return` exist.
---
 
## 10. Limitations
 
- Expected returns are historical sample means; they are noisy and not forecasts.
- Results depend on the 2015 to 2026 window and on the 10 chosen stocks (survivorship bias: all are current large winners).
- Daily simple returns are assumed to follow stable mean and covariance; no transaction costs, taxes, or rebalancing are modeled.
- Member 5 figures in this README were computed from the 4-decimal $\mu$ and $\Sigma$ printed in the notebook, so they are approximate until re-run on the full data.
- Reweighted $\ell_1$ is a heuristic and not guaranteed to find the global optimum of the non-convex model; exact enumeration is only practical for small $n$.
 
