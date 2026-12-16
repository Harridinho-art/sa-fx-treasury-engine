"""
api/main.py
FastAPI Enterprise Treasury Microservice.
Exposes live FX curves, CFC netting, VaR/CFaR, Layered Hedging, ORE XVA,
and SQLite Trade Blotter endpoints with auto-generated Swagger/OpenAPI docs (/docs).
"""

from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from core.exposures import CorporateProfile, compute_cfc_netting, generate_exporter_cashflows
from core.ifrs9_governance import evaluate_sarb_excon_compliance, run_ifrs9_dollar_offset_test
from core.layered_hedging import build_layered_hedge_schedule
from core.market_data import fetch_live_market_data
from core.ore_engine import run_ore_xva_analysis
from core.risk_metrics import compute_monte_carlo_cfar, compute_portfolio_var
from db.ledger import TreasuryLedger


app = FastAPI(
    title="SA Corporate FX Treasury & ORE XVA Engine",
    description="Enterprise FX Hedging, Layered Carry, QuantLib Pricing & ORE XVA API for South African Corporates.",
    version="1.0.0",
)

ledger = TreasuryLedger()


class HedgeRunRequest(BaseModel):
    profile_name: str = "Linear (Classic 4Q)"
    policy_stance: str = "Neutral"
    firm_min_cover: float = 0.90
    confidence: float = 0.95


@app.get("/api/v1/health")
def health_check() -> dict:
    return {"status": "ok", "service": "sa-fx-treasury-engine", "version": "1.0.0"}


@app.get("/api/v1/market/snapshot")
def get_market_snapshot() -> dict:
    mkt = fetch_live_market_data(period="1y")
    return {
        "as_of": str(mkt.as_of),
        "data_source": mkt.data_source,
        "spot_rates": mkt.spot_rates,
        "realized_vol_1y": mkt.realized_volatility(252),
        "usd_zar_forward_curve": mkt.forward_curve_table("USD/ZAR").to_dict(orient="records"),
    }


@app.post("/api/v1/treasury/run-full-suite")
def run_full_treasury_suite(req: HedgeRunRequest) -> dict:
    """Runs Netting -> VaR/CFaR -> Layered Hedging -> ORE XVA -> IFRS 9 & SARB ExCon."""
    mkt = fetch_live_market_data(period="5y")
    profile = CorporateProfile(policy_stance=req.policy_stance)
    raw_cf = generate_exporter_cashflows(start_date=mkt.as_of, horizon_months=12)
    monthly_net, ccy_map = compute_cfc_netting(raw_cf, mkt.spot_rates)

    schedule, carry = build_layered_hedge_schedule(
        monthly_net,
        mkt,
        profile_name=req.profile_name,
        policy_stance=req.policy_stance,
        firm_min_cover=req.firm_min_cover,
    )
    var_res = compute_portfolio_var(monthly_net, mkt, profile)
    cfar_res = compute_monte_carlo_cfar(
        monthly_net, mkt, profile, hedge_schedule=schedule, confidence=req.confidence, n_simulations=5_000
    )
    xva_res = run_ore_xva_analysis(schedule, mkt, n_paths=1_000)

    # Persist to SQLite Blotter
    ledger.sync_trade_book(xva_res.trade_book, xva_res.trade_level_allocation, actor="FastAPI /run-full-suite")

    max_util = float(xva_res.netting_set_xva["line_utilization_pct"].max())
    excon = evaluate_sarb_excon_compliance(schedule, max_util)
    ifrs9 = run_ifrs9_dollar_offset_test(initial_spot=mkt.spot_rates["USD/ZAR"])

    return {
        "company": profile.company_name,
        "spot_usd_zar": mkt.spot_rates["USD/ZAR"],
        "var_10d_99_zar": var_res.historical_var_zar,
        "cfar_unhedged_zar": cfar_res.unhedged_cfar_zar,
        "cfar_hedged_zar": cfar_res.hedged_cfar_zar,
        "cfar_reduction_pct": cfar_res.risk_reduction_pct,
        "net_forward_carry_zar": carry.net_portfolio_carry_zar,
        "ore_total_cva_zar": xva_res.total_cva_zar,
        "ore_total_fva_zar": xva_res.total_fva_zar,
        "ifrs9_effective": ifrs9.is_effective,
        "sarb_excon_controls": excon,
    }


@app.get("/api/v1/blotter/trades")
def get_blotter_trades() -> dict:
    df = ledger.get_blotter()
    return {"count": len(df), "trades": df.to_dict(orient="records")}