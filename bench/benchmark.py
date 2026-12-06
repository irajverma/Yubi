"""Deterministic latency and throughput benchmarks for scalar and vectorized bond pricing."""

from __future__ import annotations

from datetime import date, timedelta
import os
from pathlib import Path
import platform
import random
import time

import numpy as np

from src.batch import (
    price_batch_arrays,
    risk_batch_arrays,
    solve_yield_batch_arrays,
    synthetic_batch_inputs,
)
from src.daycount import DayCountConvention
from src.instruments import Bond
from src.pricing import price_bond
from src.yield_solver import solve_yield


SEED = 42
SCALAR_N = 1000
BATCH_SIZES = (1_000, 100_000, 1_000_000)


def _generate_scalar_cases(n: int, seed: int) -> list[tuple[Bond, date, float]]:
    rng = random.Random(seed)
    dcs = list(DayCountConvention)
    freqs = (1, 2, 4, 12)
    cases: list[tuple[Bond, date, float]] = []
    base_issue = date(2020, 1, 15)
    for idx in range(n):
        issue = base_issue + timedelta(days=rng.randint(0, 365))
        years = rng.randint(2, 30)
        maturity = date(issue.year + years, issue.month, min(issue.day, 28))
        settle = issue + timedelta(days=rng.randint(30, 360))
        bond = Bond(
            bond_id=f"SIM-{idx}",
            face=100.0,
            coupon_rate=round(rng.uniform(0.0, 0.10), 4),
            frequency=rng.choice(freqs),
            issue=issue,
            maturity=maturity,
            day_count=rng.choice(dcs),
        )
        ytm = round(rng.uniform(-0.015, 0.12), 5)
        cases.append((bond, settle, ytm))
    return cases


def _percentiles_us(latencies_ns: list[int]) -> tuple[float, float, float]:
    arr_us = np.array(latencies_ns, dtype=np.float64) / 1_000.0
    p50, p95, p99 = np.percentile(arr_us, [50.0, 95.0, 99.0])
    return float(p50), float(p95), float(p99)


def run_benchmarks() -> str:
    scalar_cases = _generate_scalar_cases(SCALAR_N, SEED)

    # Warmup
    for b, s, y in scalar_cases[:20]:
        px = price_bond(b, s, y)
        _ = solve_yield(b, s, px.clean_price)

    price_lat_ns: list[int] = []
    clean_prices: list[float] = []
    for b, s, y in scalar_cases:
        t0 = time.perf_counter_ns()
        px = price_bond(b, s, y)
        t1 = time.perf_counter_ns()
        price_lat_ns.append(t1 - t0)
        clean_prices.append(px.clean_price)

    solve_lat_ns: list[int] = []
    for (b, s, _), c_px in zip(scalar_cases, clean_prices):
        t0 = time.perf_counter_ns()
        _ = solve_yield(b, s, c_px, is_clean=True)
        t1 = time.perf_counter_ns()
        solve_lat_ns.append(t1 - t0)

    p_p50, p_p95, p_p99 = _percentiles_us(price_lat_ns)
    s_p50, s_p95, s_p99 = _percentiles_us(solve_lat_ns)

    # Vectorized warmup
    warm_in, warm_y = synthetic_batch_inputs(1_000, seed=SEED)
    warm_c, _, _ = price_batch_arrays(warm_in, warm_y)
    _ = risk_batch_arrays(warm_in, warm_y)
    _ = solve_yield_batch_arrays(warm_in, warm_c)

    batch_rows: list[tuple[int, float, float, float, float, float, float]] = []
    for n in BATCH_SIZES:
        inputs, ytm = synthetic_batch_inputs(n, seed=SEED)

        t0 = time.perf_counter()
        clean_arr, _, _ = price_batch_arrays(inputs, ytm)
        t_price = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = risk_batch_arrays(inputs, ytm)
        t_risk = time.perf_counter() - t0

        t0 = time.perf_counter()
        _ = solve_yield_batch_arrays(inputs, clean_arr)
        t_solve = time.perf_counter() - t0

        batch_rows.append(
            (
                n,
                t_price * 1000.0,
                n / t_price,
                t_risk * 1000.0,
                n / t_risk,
                t_solve * 1000.0,
                n / t_solve,
            )
        )

    lines = [
        "# Benchmark Results",
        "",
        "## Environment",
        f"- **OS**: `{platform.platform()}`",
        f"- **CPU**: `{platform.processor() or platform.machine()}` ({os.cpu_count()} logical cores)",
        f"- **Python**: `{platform.python_version()}`",
        f"- **NumPy**: `{np.__version__}`",
        f"- **Random Seed**: `{SEED}`",
        f"- **Scalar Sample Size (N)**: `{SCALAR_N}`",
        "",
        "## Scalar Latency (including full date schedule generation)",
        "| Operation | N | p50 (us) | p95 (us) | p99 (us) |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| `price_bond` | {SCALAR_N:,} | {p_p50:,.2f} | {p_p95:,.2f} | {p_p99:,.2f} |",
        f"| `solve_yield` | {SCALAR_N:,} | {s_p50:,.2f} | {s_p95:,.2f} | {s_p99:,.2f} |",
        "",
        "## Vectorized NumPy Throughput",
        "| N Bonds | Price Only (ms) | Price Throughput (bonds/s) | Price+Risk (ms) | Risk Throughput (bonds/s) | Yield Solve (ms) | Solve Throughput (bonds/s) |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for n, tp_ms, tp_rate, tr_ms, tr_rate, ts_ms, ts_rate in batch_rows:
        lines.append(
            f"| {n:,} | {tp_ms:,.2f} | {tp_rate:,.0f} | {tr_ms:,.2f} | {tr_rate:,.0f} | {ts_ms:,.2f} | {ts_rate:,.0f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    report = run_benchmarks()
    out_path = Path(__file__).resolve().parent / "results.md"
    out_path.write_text(report, encoding="utf-8")
    print(report)
    print(f"Saved benchmark report to {out_path}")


if __name__ == "__main__":
    main()
