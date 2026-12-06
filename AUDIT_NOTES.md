# AI Assistance Audit Notes

This log records genuine bugs, subtle convention mismatches, or test failures encountered during development, along with root-cause diagnosis and fixes. Entries here feed Section 8 of `SUBMISSION.md`.

---

## Entry 1 — Vectorized Convexity Taylor Threshold on 50-Year Monthly Bonds (`src/batch.py`)

- **What was written**: In `_geom_sums` inside `src/batch.py`, the small-yield Taylor fallback for `G_0, G_1, G_2` originally triggered whenever `|y / f| < 1e-4`, truncating `G_2` at the `x^3` term.
- **Why it was wrong**: For a 50-year monthly bond (`m = 598` periods) at `y = 0.001` (`r = y / 12 = 8.33e-5 < 1e-4`), the dimensionless parameter `m * x ≈ 0.05` is not tiny, so the `O((m*x)^4)` truncation error produced a `6.44e-5` absolute discrepancy in convexity versus the scalar term-by-term sum.
- **How it was diagnosed**: Cross-checked 50-year monthly bonds across `y in {0.0, 1e-7, 1e-5, 5e-4, 1e-3}` against `compute_risk` in `src/risk.py` and observed the error spike exclusively in the `1e-5 < r < 1e-4` band.
- **Fix**: Tightened the Taylor regime threshold to `|y / f| < 1e-5` (where `m * x <= 0.006` even for 50-year monthly bonds) and added `test_long_monthly_near_zero_yield_parity` to `tests/test_batch.py`, reducing the `y = 0.001` convexity discrepancy by >1,000x to `5.5e-8`.

## Entry 2 — One-Sided Convex Newton Convergence Stalling Vectorized Yield Solver (`src/batch.py`)

- **What was written**: In `solve_yield_batch_arrays`, termination required `(hi - lo) <= tol * 100.0` (the bracket width) alongside `abs(diff) <= price_tol`, and every iteration processed the full `N`-element arrays without compacting converged indices.
- **Why it was wrong**: Because bond dirty price `P(y)` is strictly decreasing and strictly convex, Newton-Raphson iterates often approach the root monotonically from one side (`lo` tightens while `hi` remains stuck at its initial `0.5` upper bound). As a result, `hi - lo` never shrank below `tol * 100.0`, forcing all `max_iter = 80` full-array passes over 1,000,000 bonds (54.3 seconds instead of ~2 seconds).
- **How it was diagnosed**: Benchmark run `bench/benchmark.py` showed `1M` yield solves taking `54,324 ms` (~18k bonds/s) despite `1M` price evaluations taking only `413 ms`. Inspecting the stopping criterion revealed `hi - lo` did not contract during one-sided Newton convergence.
- **Fix**: Added step-size Newton convergence (`valid_newton & (|step| <= tol) & (|diff| <= price_tol * 100)`) and active-index compaction once `< 60%` of elements remain active.
