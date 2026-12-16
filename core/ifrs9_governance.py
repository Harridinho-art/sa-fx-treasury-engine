"""
core/ifrs9_governance.py
IFRS 9 Cash Flow Hedge Accounting & South African SARB FinSurv Compliance Engine.
  - Dynamic IFRS 9 Dollar-Offset Effectiveness Test (80%-125% corridor)
  - Reactive 2-Year P&L Table: Links disqualification & ineffectiveness directly to FY26 P&L
    and displays the Balance Sheet OCI Cash Flow Hedge Reserve
  - Live SARB FinSurv / CEMAD & Treasury Policy Guardrails (PASS / REVIEW / BREACH)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd


@dataclass
class IFRS9EffectivenessResult:
    """Results of an IFRS 9 Cash Flow Hedge Effectiveness & Dollar-Offset Test."""

    hedged_item_notional_fcy: float
    hedge_rate: float
    initial_spot: float
    reporting_spot: float
    underlying_fv_change_zar: float
    derivative_fv_change_zar: float
    dollar_offset_ratio_pct: float
    is_effective: bool
    effective_portion_oci_zar: float
    ineffective_portion_pnl_zar: float
    designation_memo: str


def run_ifrs9_dollar_offset_test(
    notional_usd: float = 10_000_000.0,
    hedge_rate: float = 17.92,
    initial_spot: float = 17.61,
    reporting_spot: float = 16.85,
    basis_mismatch_zar: float = 150_000.0,
) -> IFRS9EffectivenessResult:
    """
    Runs an IFRS 9 Cash Flow Hedge Dollar-Offset Test for an SA USD exporter.
      - Underlying export value changes by: Notional * (Year-End Spot - Initial Spot)
      - Offsetting FEC changes in the opposite direction (+ any timing/basis mismatch)
      - Must stay inside the 80% - 125% effectiveness corridor to qualify for Hedge Accounting
    """
    underlying_change = notional_usd * (reporting_spot - initial_spot)
    derivative_change = -underlying_change + basis_mismatch_zar

    if abs(underlying_change) < 1e-6:
        offset_ratio = 100.0 if abs(basis_mismatch_zar) < 1e-6 else 999.0
    else:
        offset_ratio = abs(derivative_change / underlying_change) * 100.0

    is_effective = 80.0 <= offset_ratio <= 125.0

    if is_effective:
        # Lower of cumulative gain/loss on hedge vs. hedged item is deferred in OCI
        effective_oci = float(np.sign(derivative_change) * min(abs(derivative_change), abs(underlying_change)))
        ineffective_pnl = float(derivative_change - effective_oci)
    else:
        # Disqualified: nothing can be deferred to OCI; full MTM crashes into FY26 P&L
        effective_oci = 0.0
        ineffective_pnl = float(derivative_change)

    status_txt = (
        "QUALIFIES - Effective portion deferred to Balance Sheet OCI"
        if is_effective
        else "DISQUALIFIED - Outside 80%-125% corridor; full MTM hits FY26 P&L"
    )
    memo = (
        f"IFRS 9 Test | Hedged Export: ${notional_usd:,.0f} | FEC Rate: R{hedge_rate:.4f} | "
        f"Dollar-Offset Ratio: {offset_ratio:.1f}% ({status_txt})."
    )

    return IFRS9EffectivenessResult(
        hedged_item_notional_fcy=notional_usd,
        hedge_rate=hedge_rate,
        initial_spot=initial_spot,
        reporting_spot=reporting_spot,
        underlying_fv_change_zar=round(float(underlying_change), 2),
        derivative_fv_change_zar=round(float(derivative_change), 2),
        dollar_offset_ratio_pct=round(float(offset_ratio), 2),
        is_effective=is_effective,
        effective_portion_oci_zar=round(effective_oci, 2),
        ineffective_portion_pnl_zar=round(ineffective_pnl, 2),
        designation_memo=memo,
    )


def simulate_pnl_with_vs_without_hedge_accounting(
    notional_usd: float = 10_000_000.0,
    production_cost_zar: float = 145_000_000.0,
    fec_rate: float = 17.92,
    ye_2026_spot: float = 18.80,
    delivery_2027_spot: float = 16.50,
    ifrs9_res: Optional[IFRS9EffectivenessResult] = None,
) -> pd.DataFrame:
    """
    Compares 2-Year Profit & Loss WITH IFRS 9 Hedge Accounting vs. WITHOUT Hedge Accounting.
      - FY26: Contract signed & hedged, but coal is NOT delivered yet (Revenue = R0)
      - FY27: Coal is delivered and paid (Revenue & Opex recognized)
      - Reacts live to IFRS 9 qualification: if disqualified, 'With Hedge Accounting'
        loses OCI protection and suffers the same FY26 P&L hit as 'Without Hedge Accounting'.
    """
    # Year-end FY26 derivative mark-to-market change
    if ifrs9_res is not None:
        deriv_mtm_26 = ifrs9_res.derivative_fv_change_zar
        qualified = ifrs9_res.is_effective
        oci_26 = ifrs9_res.effective_portion_oci_zar
        ineff_26 = ifrs9_res.ineffective_portion_pnl_zar
    else:
        deriv_mtm_26 = notional_usd * (fec_rate - ye_2026_spot)
        qualified = True
        oci_26 = deriv_mtm_26
        ineff_26 = 0.0

    # Total economic FEC cash settlement gain/loss at FY27 maturity
    total_fec_payoff = notional_usd * (fec_rate - delivery_2027_spot)

    # --- WITHOUT HEDGE ACCOUNTING (Always hits P&L immediately) ---
    no_ha_rev_27 = notional_usd * delivery_2027_spot
    no_ha_ebit_27 = no_ha_rev_27 - production_cost_zar
    no_ha_fin_26 = deriv_mtm_26
    no_ha_fin_27 = total_fec_payoff - deriv_mtm_26

    # --- WITH IFRS 9 HEDGE ACCOUNTING ---
    if qualified:
        # Qualified: Revenue locked at FEC rate; only ineffective mismatch touches FY26 P&L
        ha_rev_27 = notional_usd * fec_rate
        ha_ebit_27 = ha_rev_27 - production_cost_zar
        ha_fin_26 = ineff_26
        ha_fin_27 = -ineff_26  # Temporary year-end mismatch reverses at maturity
        ha_oci_26 = oci_26
        ha_oci_27 = -oci_26    # Recycled out of OCI into FY27 Revenue
    else:
        # Disqualified: Reverts to No Hedge Accounting (full MTM hits FY26 P&L!)
        ha_rev_27 = no_ha_rev_27
        ha_ebit_27 = no_ha_ebit_27
        ha_fin_26 = no_ha_fin_26
        ha_fin_27 = no_ha_fin_27
        ha_oci_26 = 0.0
        ha_oci_27 = 0.0

    rows = [
        {
            "Line Item (ZAR)": "Revenue (Booked on FY27 Delivery)",
            "Hedge Acct (FY26)": 0.0,
            "Hedge Acct (FY27)": round(ha_rev_27, 0),
            "Hedge Acct (Total)": round(ha_rev_27, 0),
            "No Hedge Acct (FY26)": 0.0,
            "No Hedge Acct (FY27)": round(no_ha_rev_27, 0),
            "No Hedge Acct (Total)": round(no_ha_rev_27, 0),
        },
        {
            "Line Item (ZAR)": "Mining Opex / Cost of Sales",
            "Hedge Acct (FY26)": 0.0,
            "Hedge Acct (FY27)": round(-production_cost_zar, 0),
            "Hedge Acct (Total)": round(-production_cost_zar, 0),
            "No Hedge Acct (FY26)": 0.0,
            "No Hedge Acct (FY27)": round(-production_cost_zar, 0),
            "No Hedge Acct (Total)": round(-production_cost_zar, 0),
        },
        {
            "Line Item (ZAR)": "Operating Profit (EBIT)",
            "Hedge Acct (FY26)": 0.0,
            "Hedge Acct (FY27)": round(ha_ebit_27, 0),
            "Hedge Acct (Total)": round(ha_ebit_27, 0),
            "No Hedge Acct (FY26)": 0.0,
            "No Hedge Acct (FY27)": round(no_ha_ebit_27, 0),
            "No Hedge Acct (Total)": round(no_ha_ebit_27, 0),
        },
        {
            "Line Item (ZAR)": "FX Financial Gain/Loss (P&L Impact)",
            "Hedge Acct (FY26)": round(ha_fin_26, 0),
            "Hedge Acct (FY27)": round(ha_fin_27, 0),
            "Hedge Acct (Total)": round(ha_fin_26 + ha_fin_27, 0),
            "No Hedge Acct (FY26)": round(no_ha_fin_26, 0),
            "No Hedge Acct (FY27)": round(no_ha_fin_27, 0),
            "No Hedge Acct (Total)": round(no_ha_fin_26 + no_ha_fin_27, 0),
        },
        {
            "Line Item (ZAR)": "Net Profit Before Tax",
            "Hedge Acct (FY26)": round(ha_fin_26, 0),
            "Hedge Acct (FY27)": round(ha_ebit_27 + ha_fin_27, 0),
            "Hedge Acct (Total)": round(ha_ebit_27 + ha_fin_26 + ha_fin_27, 0),
            "No Hedge Acct (FY26)": round(no_ha_fin_26, 0),
            "No Hedge Acct (FY27)": round(no_ha_ebit_27 + no_ha_fin_27, 0),
            "No Hedge Acct (Total)": round(no_ha_ebit_27 + no_ha_fin_26 + no_ha_fin_27, 0),
        },
        {
            "Line Item (ZAR)": "OCI Hedge Reserve (Balance Sheet Only)",
            "Hedge Acct (FY26)": round(ha_oci_26, 0),
            "Hedge Acct (FY27)": round(ha_oci_27, 0),
            "Hedge Acct (Total)": round(ha_oci_26 + ha_oci_27, 0),
            "No Hedge Acct (FY26)": 0.0,
            "No Hedge Acct (FY27)": 0.0,
            "No Hedge Acct (Total)": 0.0,
        },
    ]
    return pd.DataFrame(rows)


def evaluate_sarb_excon_compliance(
    hedge_schedule: pd.DataFrame,
    max_credit_util_pct: float,
    var_breach: bool = False,
    var_to_ebitda_pct: float = 0.0,
    ebitda_limit_pct: float = 5.0,
    ifrs9_res: Optional[IFRS9EffectivenessResult] = None,
    firm_share_pct: float = 50.0,
    blotter_count: int = 0,
) -> List[Dict[str, str]]:
    """
    Live, reactive South African SARB FinSurv (CEMAD) & Treasury Governance Guardrails.
    Every single check reacts to live portfolio inputs and can flip to PASS, REVIEW, or BREACH.
    """
    max_hr = float(hedge_schedule["effective_hedge_ratio_pct"].max()) if not hedge_schedule.empty else 0.0
    avg_hr = float(hedge_schedule["effective_hedge_ratio_pct"].mean()) if not hedge_schedule.empty else 0.0

    # 1. Board EBITDA Risk-Bearing Capacity
    ebitda_status = "❌ BREACH" if var_breach else "✅ PASS"

    # 2. IFRS 9 Hedge Accounting Qualification
    if ifrs9_res is None:
        ifrs_obs = "Not tested"
        ifrs_status = "⚠️ REVIEW"
    else:
        ifrs_obs = f"Dollar-Offset = {ifrs9_res.dollar_offset_ratio_pct:.1f}% (Corridor: 80%-125%)"
        ifrs_status = "✅ PASS" if ifrs9_res.is_effective else "❌ BREACH"

    # 3. SARB Over-Hedging & Coverage Check (CEMAD Sec B.2)
    if max_hr > 100.0:
        hr_status = "❌ BREACH"
    elif avg_hr < 25.0:
        hr_status = "⚠️ REVIEW"
    else:
        hr_status = "✅ PASS"

    # 4. Authorised Dealer Documentary Backing (Firm vs Forecast Ratio)
    if firm_share_pct >= 30.0:
        doc_status = "✅ PASS"
        doc_obs = f"{firm_share_pct:.1f}% backed by firm orders (AD compliant)"
    else:
        doc_status = "⚠️ REVIEW"
        doc_obs = f"Only {firm_share_pct:.1f}% firm orders (Board forecast sign-off needed)"

    # 5. Bank Counterparty PFE Credit Line Limit (ORE)
    if max_credit_util_pct > 85.0:
        pfe_status = "❌ BREACH"
    elif max_credit_util_pct > 65.0:
        pfe_status = "⚠️ REVIEW"
    else:
        pfe_status = "✅ PASS"

    # 6. Audit Trail & Trade Blotter Persistence (SQLite)
    if blotter_count > 0:
        blot_status = "✅ PASS"
        blot_obs = f"{blotter_count} OTC hedges logged in SQLite blotter"
    else:
        blot_status = "⚠️ REVIEW"
        blot_obs = "0 trades booked yet (Click 'Book Active Hedges' in ORE tab)"

    return [
        {
            "Control": "Board EBITDA Risk Limit",
            "Rule": f"Residual 10-day VaR <= {ebitda_limit_pct:.1f}% of projected EBITDA",
            "Observed": f"Residual VaR = {var_to_ebitda_pct:.1f}% of EBITDA",
            "Status": ebitda_status,
        },
        {
            "Control": "IFRS 9 Hedge Effectiveness",
            "Rule": "Dollar-Offset Ratio must stay within 80% - 125% corridor",
            "Observed": ifrs_obs,
            "Status": ifrs_status,
        },
        {
            "Control": "SARB Speculative Limit (CEMAD B.2)",
            "Rule": "No over-hedging (>100%) and adequate active cover (>=25% avg)",
            "Observed": f"Max = {max_hr:.1f}% | Avg = {avg_hr:.1f}%",
            "Status": hr_status,
        },
        {
            "Control": "SARB AD Documentary Backing",
            "Rule": "FECs backed by firm shipping docs or board-approved forecasts",
            "Observed": doc_obs,
            "Status": doc_status,
        },
        {
            "Control": "Bank PFE Credit Facility (ORE)",
            "Rule": "Peak 95% PFE per SA bank <= 85% of approved facility",
            "Observed": f"Peak Bank Line Utilization = {max_credit_util_pct:.1f}%",
            "Status": pfe_status,
        },
        {
            "Control": "Audit Trail & Trade Blotter",
            "Rule": "All active hedges logged with timestamp & IFRS 9 tag",
            "Observed": blot_obs,
            "Status": blot_status,
        },
    ]