"""Command-line interface for deterministic batch bond pricing and analytics."""

from __future__ import annotations

import argparse
import csv
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any

from src.instruments import Bond
from src.market_data import YieldCurve, price_bond_from_curve, solve_z_spread
from src.risk import compute_risk
from src.schedule import StubType


def load_bonds_csv(path: str | Path) -> list[tuple[Bond, date, float]]:
    """Load bond term sheets, settlement dates, and yields from CSV."""
    rows: list[tuple[Bond, date, float]] = []
    with Path(path).open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            bond = Bond(
                bond_id=row.get("bond_id", "").strip(),
                face=float(row["face"]),
                coupon_rate=float(row["coupon_rate"]),
                frequency=int(row["frequency"]),
                issue=date.fromisoformat(row["issue"].strip()),
                maturity=date.fromisoformat(row["maturity"].strip()),
                day_count=row["day_count"].strip(),
                business_day_convention=row["business_day_convention"].strip(),
                redemption=float(row.get("redemption", 100.0)),
                stub_type=StubType(row.get("stub_type", "SHORT_FRONT").strip()),
            )
            settlement = date.fromisoformat(row["settlement"].strip())
            ytm = float(row["ytm"])
            rows.append((bond, settlement, ytm))
    return rows


def price_csv_records(
    bonds_path: str | Path,
    curve_path: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Price all bonds in `bonds_path` and count conventions via manual dict `.get()`."""
    records = load_bonds_csv(bonds_path)
    curve = YieldCurve.from_csv(curve_path) if curve_path is not None else None

    results: list[dict[str, Any]] = []
    dc_counts: dict[str, int] = {}

    for idx, (bond, settlement, ytm) in enumerate(records):
        bid = bond.bond_id or f"BOND-{idx + 1}"
        dc_key = bond.day_count.value
        dc_counts[dc_key] = dc_counts.get(dc_key, 0) + 1

        risk = compute_risk(bond, settlement, ytm)
        item: dict[str, Any] = {
            "bond_id": bid,
            "face": bond.face,
            "day_count": dc_key,
            "freq": bond.frequency,
            "ytm": ytm,
            "clean_price": round(risk.clean_price, 6),
            "dirty_price": round(risk.dirty_price, 6),
            "accrued": round(risk.accrued_interest, 6),
            "mac_dur": round(risk.macaulay_duration, 4),
            "mod_dur": round(risk.modified_duration, 4),
            "convexity": round(risk.convexity, 4),
            "dv01": round(risk.dv01, 6),
            "elasticity": round(risk.yield_elasticity, 6),
        }
        if curve is not None:
            curve_px = price_bond_from_curve(bond, settlement, curve)
            z_spread = solve_z_spread(bond, settlement, risk.clean_price, curve)
            item["curve_clean"] = round(curve_px.clean_price, 6)
            item["z_spread_bps"] = round(z_spread * 1e4, 2)
        results.append(item)

    return results, dc_counts


def _format_table(rows: list[dict[str, Any]], has_curve: bool) -> str:
    headers = [
        "bond_id",
        "day_count",
        "freq",
        "ytm",
        "clean_price",
        "dirty_price",
        "accrued",
        "mod_dur",
        "convexity",
        "dv01",
        "elasticity",
    ]
    if has_curve:
        headers.extend(["curve_clean", "z_spread_bps"])

    str_rows = [[str(r[h]) for h in headers] for r in rows]
    widths = [max(len(h), max((len(sr[i]) for sr in str_rows), default=0)) for i, h in enumerate(headers)]

    def fmt_line(vals: list[str]) -> str:
        return " | ".join(v.ljust(widths[i]) if i < 2 else v.rjust(widths[i]) for i, v in enumerate(vals))

    sep = "-+-".join("-" * w for w in widths)
    lines = [fmt_line(headers), sep]
    for sr in str_rows:
        lines.append(fmt_line(sr))
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="High-precision deterministic bond pricing CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price bonds from a CSV file")
    p_price.add_argument("--file", required=True, help="Path to bonds CSV file")
    p_price.add_argument("--curve", required=False, default=None, help="Optional zero curve CSV")
    p_price.add_argument("--json", action="store_true", help="Output JSON instead of ASCII table")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "price":
        rows, dc_counts = price_csv_records(args.file, args.curve)
        if args.json:
            print(json.dumps({"results": rows, "day_count_summary": dc_counts}, indent=2))
        else:
            print(_format_table(rows, has_curve=(args.curve is not None)))
            print(f"\nPriced {len(rows)} bonds | Day-count breakdown: {dc_counts}")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
