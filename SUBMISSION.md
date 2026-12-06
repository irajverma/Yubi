# [Problem 1 – High-Precision Bond Pricing Engine]

- **Candidate Name:** Raj Verma
- **Institution & Roll Identifier:** VIT Bhopal | 23BAI10806
- **GitHub Repository Link:** https://github.com/irajverma/Yubi
- **Target Commit Hash:** `4db3c242d677113681a969aa97216bd2e80de266`

## 1. Problem Definition
Construct a deterministic, high-throughput bond pricing engine supporting real term-sheet conventions (coupon frequencies, stubs, EOM rules, day counts, business-day adjustments), clean/dirty/accrued pricing, yield-to-maturity solving (including zero/negative yields), risk metrics with yield elasticity of price, curve valuation, and Z-spread computation—with invariants proven via automated tests.

## 2. Solution Approach & Use Case
From the user's perspective, a portfolio CSV (`data/sample_bonds.csv`) and optional zero curve (`data/sample_curve.csv`) enter via CLI or `POST /price`:
1. Validate term sheets and settlement (`issue <= settlement < maturity`).
2. Generate unadjusted accrual periods and business-day-adjusted payment dates.
3. Compute day-count fractions, accrued interest, and discounted cash flows.
4. Price from yield (or solve YTM from clean price) and output duration, convexity, DV01, yield elasticity, and Z-spread.

**Trade-Offs:**
- **IEEE-754 `float64` + `math.fsum` vs. `Decimal`:** `float64` achieves ~15–16 digits (exceeding `1e-12` tolerance) while enabling exact parity with vectorized NumPy (`>2.7M` bonds/s), avoiding `Decimal`'s ~100x throughput penalty.
- **Closed-form batching vs. `(M, K)` cash-flow matrices:** Decomposing bonds into first stub, middle geometric series, and final flow reduces memory from `O(M*K)` to `O(M)` and executes in `O(1)` per bond.

## 3. User Interface Design (CLI / API)
- **CLI (`src/cli.py`):** `python -m src.cli price --file data/sample_bonds.csv --curve data/sample_curve.csv` outputs an aligned table (plus `--json` mode and manual `dict.get()` convention summary).
- **API (`src/api.py`):** FastAPI service with `GET /health`, `POST /price` (Pydantic-validated batch pricing/yield solving, returning HTTP 400 on invalid inputs), and a minimal HTML tester at `GET /`.

## 4. System Architecture & Technical Approach
- **Day-Count & Calendar (`src/daycount.py`, `src/calendar.py`):** `30/360` (ISDA Bond Basis), `30E/360`, `ACT/365F`, `ACT/360`, `ACT/ACT` (ISDA year-split), plus `Following`, `Modified Following`, and `Preceding`.
- **Schedule (`src/schedule.py`):** Backward-from-maturity (and forward for back stubs) generation preserving EOM anchors.
- **Pricing & Yield (`src/pricing.py`, `src/yield_solver.py`):** Street formula $P_{\text{dirty}}(y) = \sum_i CF_i (1 + y/f)^{-t_i}$, $P_{\text{clean}} = P_{\text{dirty}} - AI$. `solve_yield` brackets $y \in (-f, \infty)$ and runs safeguarded Newton-Raphson with bisection fallback to `tol = 1e-12`.
- **Risk & Curve (`src/risk.py`, `src/market_data.py`):** Macaulay/modified duration, convexity, DV01, yield elasticity $E_y = -y \cdot D_{\text{mod}}$, shock sensitivity tables, linear/log-linear DF interpolation, and Z-spread solver.
- **Batch Engine (`src/batch.py`):** NumPy `O(1)` geometric sums with 6-term Taylor fallback for `|y/f| < 1e-5`.

## 5. Invariants, Concurrency & Edge Conditions
70 `pytest` + `hypothesis` tests prove:
- Round-trip `|solve_yield(price(y)) - y| < 1e-10` across positive, zero, and negative yields (`y > -f`).
- Par bonds (`coupon == ytm`) on coupon dates equal `100.0`; zero-coupons match $F/(1+y/f)^n$.
- `dirty = clean + accrued`, `0 <= accrued <= coupon`, convexity `>= 0`, price strictly decreasing in yield, and finite-difference duration/convexity parity.
- Scalar vs. NumPy parity (`< 1e-11` price, `< 1e-7` convexity) and cross-run determinism.
- Stateless pure functions ensure thread/process safety across API workers; matured/pre-issue dates and invalid yields raise clear errors.

## 6. Empirical Benchmarks & Performance Metrics
Windows 11, AMD64 (12 cores), Python 3.12.9, NumPy 2.4.2, seed `42` (`bench/results.md`):
- **Scalar (`N = 1,000`, incl. schedule):** `price_bond` p50 `502.55 us`, p95 `3,602.61 us`, p99 `4,751.06 us`; `solve_yield` p50 `654.30 us`, p95 `4,777.89 us`, p99 `6,374.51 us`.
- **Vectorized NumPy:**
  - `1k` bonds: Price `0.49 ms` (`2.06M/s`), Risk `0.60 ms` (`1.68M/s`), Solve `7.26 ms` (`137.7k/s`).
  - `100k` bonds: Price `29.67 ms` (`3.37M/s`), Risk `46.10 ms` (`2.17M/s`), Solve `404.00 ms` (`247.5k/s`).
  - `1M` bonds: Price `357.45 ms` (`2.80M/s`), Risk `605.95 ms` (`1.65M/s`), Solve `4,822.64 ms` (`207.4k/s`).

## 7. Trade-Off Analysis & Scalability Limits
At `10x` scale (`10M+` bonds), `prepare_batch_arrays` (Python date loop) and NumPy temporary allocations dominate. **Fix:** cache schedule templates by `(issue, maturity, freq, bdc)`, vectorize date math via integer epochs/Cython, and shard `1M`-bond chunks across worker processes.

## 8. AI Assistance Audit Log
- **Tool:** Google Antigravity coding agent.
- **Real Bugs Caught & Fixed (`AUDIT_NOTES.md`):**
  1. *Taylor threshold cancellation (`src/batch.py`):* Triggering the 4-term `G_2` Taylor fallback at `|y/f| < 1e-4` caused a `6.44e-5` convexity error on 50-year monthly bonds at `y = 0.001` (`m*x ≈ 0.05`). Tightening to `|y/f| < 1e-5` cut error >1,000x (`5.5e-8`).
  2. *One-sided Newton stall (`src/batch.py`):* Requiring bracket width `hi - lo <= 1e-10` stalled on monotonic one-sided convex Newton convergence, forcing 80 full-array passes (`54.3s` for 1M solves). Adding step-size convergence + active-index compaction cut 1M solves to `4.82s` (11.3x faster).
