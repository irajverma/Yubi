"""Minimal FastAPI batch pricing service with simple HTML tester UI."""

from __future__ import annotations

from datetime import date
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from src.instruments import Bond
from src.risk import compute_risk
from src.schedule import StubType
from src.yield_solver import solve_yield


app = FastAPI(
    title="High-Precision Bond Pricing Engine",
    version="0.1.0",
    description="Deterministic fixed-income pricing, yield solver, and risk analytics API.",
)


class BondInput(BaseModel):
    """Input term sheet and market quote (supply either `ytm` or `clean_price`)."""

    bond_id: str = ""
    face: float = Field(default=100.0, gt=0.0)
    coupon_rate: float = Field(ge=0.0)
    frequency: int = Field(default=2)
    issue: date
    maturity: date
    settlement: date
    day_count: str = "ACT/ACT"
    business_day_convention: str = "Modified Following"
    redemption: float = Field(default=100.0, gt=0.0)
    stub_type: str = "SHORT_FRONT"
    ytm: Optional[float] = None
    clean_price: Optional[float] = None


class BatchPriceRequest(BaseModel):
    bonds: list[BondInput] = Field(min_length=1)


class BondOutput(BaseModel):
    bond_id: str
    clean_price: float
    dirty_price: float
    accrued_interest: float
    yield_to_maturity: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float
    yield_elasticity: float


class BatchPriceResponse(BaseModel):
    count: int
    results: list[BondOutput]
    day_count_summary: dict[str, int]


_HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Bond Pricing Engine</title>
  <style>
    body { font-family: system-ui, sans-serif; max-width: 860px; margin: 2rem auto; padding: 0 1rem; color: #1e293b; }
    textarea { width: 100%; height: 220px; font-family: monospace; font-size: 13px; padding: 0.75rem; }
    button { margin-top: 0.75rem; padding: 0.6rem 1.2rem; background: #0f172a; color: #fff; border: 0; border-radius: 6px; cursor: pointer; }
    pre { background: #f1f5f9; padding: 1rem; border-radius: 6px; overflow-x: auto; }
  </style>
</head>
<body>
  <h1>Deterministic Bond Pricing Engine</h1>
  <p>POST JSON to <code>/price</code> or test directly below:</p>
  <textarea id="payload">{
  "bonds": [
    {
      "bond_id": "UST-5Y-SAMPLE",
      "face": 100.0,
      "coupon_rate": 0.045,
      "frequency": 2,
      "issue": "2024-01-15",
      "maturity": "2029-01-15",
      "settlement": "2025-03-10",
      "day_count": "ACT/ACT",
      "business_day_convention": "Modified Following",
      "ytm": 0.0475
    }
  ]
}</textarea>
  <br />
  <button onclick="runPrice()">Run /price</button>
  <pre id="out">Click "Run /price" to see pricing &amp; risk output.</pre>
  <script>
    async function runPrice() {
      const res = await fetch('/price', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: document.getElementById('payload').value
      });
      document.getElementById('out').textContent = JSON.stringify(await res.json(), null, 2);
    }
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _HTML_PAGE


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/price", response_model=BatchPriceResponse)
def price_batch(req: BatchPriceRequest) -> BatchPriceResponse:
    outputs: list[BondOutput] = []
    dc_summary: dict[str, int] = {}

    for idx, item in enumerate(req.bonds):
        if item.ytm is None and item.clean_price is None:
            raise HTTPException(
                status_code=400,
                detail=f"Bond {idx}: provide either 'ytm' or 'clean_price'",
            )
        try:
            bond = Bond(
                bond_id=item.bond_id or f"BOND-{idx + 1}",
                face=item.face,
                coupon_rate=item.coupon_rate,
                frequency=item.frequency,
                issue=item.issue,
                maturity=item.maturity,
                day_count=item.day_count,
                business_day_convention=item.business_day_convention,
                redemption=item.redemption,
                stub_type=StubType(item.stub_type),
            )
            ytm = (
                float(item.ytm)
                if item.ytm is not None
                else solve_yield(bond, item.settlement, float(item.clean_price), is_clean=True)
            )
            risk = compute_risk(bond, item.settlement, ytm)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Bond {idx}: {exc}") from exc

        dc_key = bond.day_count.value
        dc_summary[dc_key] = dc_summary.get(dc_key, 0) + 1
        outputs.append(
            BondOutput(
                bond_id=bond.bond_id,
                clean_price=risk.clean_price,
                dirty_price=risk.dirty_price,
                accrued_interest=risk.accrued_interest,
                yield_to_maturity=risk.yield_to_maturity,
                macaulay_duration=risk.macaulay_duration,
                modified_duration=risk.modified_duration,
                convexity=risk.convexity,
                dv01=risk.dv01,
                yield_elasticity=risk.yield_elasticity,
            )
        )

    return BatchPriceResponse(
        count=len(outputs),
        results=outputs,
        day_count_summary=dc_summary,
    )
