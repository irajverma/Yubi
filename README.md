# High-Precision Bond Pricing Engine (`yubi-challenge-1`)

Deterministic, high-throughput fixed-income pricing, yield-solving, risk analytics, and curve valuation engine.

## Quick Start (One Command)

```bash
make run
```

`make run` builds the pinned `python:3.11.9-slim` Docker image (or falls back to the local Python environment if Docker is unavailable) and prices the 24-bond portfolio in `data/sample_bonds.csv` against `data/sample_curve.csv` in under 30 seconds.

Other targets:
```bash
make test    # Run unit, edge-case, and Hypothesis invariant tests (pytest)
make bench   # Run scalar latency & 1k/100k/1M NumPy throughput benchmarks
make serve   # Start FastAPI server on http://0.0.0.0:8000
```

## Architecture & Execution Flow

```
  CSV / JSON Input (term sheets, settlement, yield or clean price, zero curve)
         │
         ▼
  [1] src/daycount.py & src/calendar.py
      30/360 US, 30E/360, ACT/365F, ACT/360, ACT/ACT (ISDA)
      Weekend + holiday calendar (Following, Modified Following, Preceding)
         │
         ▼
  [2] src/schedule.py & src/instruments.py
      Backward/forward coupon schedule generation, short/long stubs, EOM rule
         │
         ├──► Scalar Reference Path (float64 + math.fsum)
         │      • src/pricing.py      : street-formula clean/dirty/accrued
         │      • src/yield_solver.py : bracketed Newton-Raphson + bisection (1e-12)
         │      • src/risk.py         : Macaulay/Modified duration, convexity, DV01,
         │                              yield elasticity (dP/P)/(dy/y), shock curves
         │      • src/market_data.py  : zero curve CSV, linear/log-linear DF, Z-spread
         │
         └──► Vectorized Batch Path (src/batch.py)
                O(1)-per-bond closed-form geometric sums + Taylor near-zero guard
                and compacted Newton-Raphson yield solver in NumPy float64
```

## Interfaces

- **CLI**:
  ```bash
  python -m src.cli price --file data/sample_bonds.csv --curve data/sample_curve.csv
  ```
- **API**:
  ```bash
  uvicorn src.api:app --host 0.0.0.0 --port 8000
  ```
  - `GET /` — Minimal HTML JSON tester
  - `GET /health` — Health check
  - `POST /price` — Batch bond pricing, yield solving, and risk metrics

## Precision & Conventions

- **Arithmetic**: IEEE-754 `float64` with `math.fsum` in the scalar path and vectorized `float64` in NumPy (`src/batch.py`), yielding bit-consistent parity (<1e-11) and `<1e-12` yield-solver precision.
- **Price Elasticity**: Interpreted as **yield elasticity of price**, $E_y = \frac{dP/P}{dy/y} = -y \cdot D_{\text{mod}}$, paired with explicit basis-point shock sensitivity tables (`yield_shock_sensitivity`) for $y = 0$ and large shocks.
