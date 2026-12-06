"""End-to-end tests for sample datasets, CLI runner, and FastAPI endpoints."""

from pathlib import Path
import json

from fastapi.testclient import TestClient
import pytest

from src.api import app
from src.cli import main as cli_main, price_csv_records


ROOT = Path(__file__).resolve().parent.parent
SAMPLE_BONDS = ROOT / "data" / "sample_bonds.csv"
SAMPLE_CURVE = ROOT / "data" / "sample_curve.csv"


def test_sample_bonds_and_curve_cli(capsys: pytest.CaptureFixture[str]) -> None:
    rows, dc_counts = price_csv_records(SAMPLE_BONDS, SAMPLE_CURVE)
    assert len(rows) >= 20
    assert sum(dc_counts.values()) == len(rows)

    # Par bond check on UST-2Y-PAR
    par_row = next(r for r in rows if r["bond_id"] == "UST-2Y-PAR")
    assert par_row["clean_price"] == pytest.approx(100.0, abs=1e-6)
    assert par_row["accrued"] == pytest.approx(0.0, abs=1e-6)

    # CLI JSON output check
    rc = cli_main(["price", "--file", str(SAMPLE_BONDS), "--curve", str(SAMPLE_CURVE), "--json"])
    assert rc == 0
    out = capsys.readouterr().out
    parsed = json.loads(out)
    assert len(parsed["results"]) == len(rows)


def test_fastapi_endpoints() -> None:
    client = TestClient(app)

    assert client.get("/health").status_code == 200
    assert "Bond Pricing Engine" in client.get("/").text

    resp = client.post(
        "/price",
        json={
            "bonds": [
                {
                    "bond_id": "PAR-TEST",
                    "face": 100.0,
                    "coupon_rate": 0.05,
                    "frequency": 2,
                    "issue": "2024-01-15",
                    "maturity": "2029-01-15",
                    "settlement": "2024-01-15",
                    "day_count": "ACT/ACT",
                    "ytm": 0.05,
                },
                {
                    "bond_id": "SOLVE-YIELD-NEG",
                    "face": 100.0,
                    "coupon_rate": 0.01,
                    "frequency": 1,
                    "issue": "2024-01-15",
                    "maturity": "2027-01-15",
                    "settlement": "2024-01-15",
                    "day_count": "30/360",
                    "clean_price": 106.0,
                },
            ]
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["count"] == 2
    assert data["results"][0]["clean_price"] == pytest.approx(100.0, abs=1e-10)
    assert data["results"][1]["yield_to_maturity"] < 0.0

    # Invalid matured bond returns 400
    bad = client.post(
        "/price",
        json={
            "bonds": [
                {
                    "coupon_rate": 0.05,
                    "issue": "2020-01-15",
                    "maturity": "2025-01-15",
                    "settlement": "2025-01-15",
                    "ytm": 0.05,
                }
            ]
        },
    )
    assert bad.status_code == 400
