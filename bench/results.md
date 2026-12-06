# Benchmark Results

## Environment
- **OS**: `Windows-11-10.0.26300-SP0`
- **CPU**: `AMD64 Family 23 Model 104 Stepping 1, AuthenticAMD` (12 logical cores)
- **Python**: `3.12.9`
- **NumPy**: `2.4.2`
- **Random Seed**: `42`
- **Scalar Sample Size (N)**: `1000`

## Scalar Latency (including full date schedule generation)
| Operation | N | p50 (us) | p95 (us) | p99 (us) |
| --- | ---: | ---: | ---: | ---: |
| `price_bond` | 1,000 | 502.55 | 3,602.61 | 4,751.06 |
| `solve_yield` | 1,000 | 654.30 | 4,777.89 | 6,374.51 |

## Vectorized NumPy Throughput
| N Bonds | Price Only (ms) | Price Throughput (bonds/s) | Price+Risk (ms) | Risk Throughput (bonds/s) | Yield Solve (ms) | Solve Throughput (bonds/s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.49 | 2,059,308 | 0.60 | 1,677,571 | 7.26 | 137,720 |
| 100,000 | 29.67 | 3,370,499 | 46.10 | 2,169,207 | 404.00 | 247,523 |
| 1,000,000 | 357.45 | 2,797,611 | 605.95 | 1,650,290 | 4,822.64 | 207,355 |
