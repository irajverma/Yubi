# AI Assistance Audit Notes

This log records genuine bugs, subtle convention mismatches, or test failures encountered during development, along with root-cause diagnosis and fixes. Entries here feed Section 8 of `SUBMISSION.md`.

---

## Entry 1 — Vectorized Convexity Taylor Threshold on 50-Year Monthly Bonds (`src/batch.py`)

- **What was written**: In `_geom_sums` inside `src/batch.py`, the small-yield Taylor fallback for `G_0, G_1, G_2` originally triggered whenever `|y / f| < 1e-4`, truncating `G_2` at the `x^3` term.
- **Why it was wrong**: For a 50-year monthly bond (`m = 598` periods) at `y = 0.001` (`r = y / 12 = 8.33e-5 < 1e-4`), the dimensionless parameter `m * x ≈ 0.05` is not tiny, so the `O((m*x)^4)` truncation error produced a `6.44e-5` absolute discrepancy in convexity versus the scalar term-by-term sum.
- **How it was diagnosed**: Cross-checked 50-year monthly bonds across `y in {0.0, 1e-7, 1e-5, 5e-4, 1e-3}` against `compute_risk` in `src/risk.py` and observed the error spike exclusively in the `1e-5 < r < 1e-4` band.
- **Fix**: Tightened the Taylor regime threshold to `|y / f| < 1e-5` (where `m * x <= 0.006` even for 50-year monthly bonds) and added `test_long_monthly_near_zero_yield_parity` to `tests/test_batch.py`, reducing the `y = 0.001` convexity discrepancy by >1,000x to `5.5e-8`.
