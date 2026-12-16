"""
core/exposures.py
SA Corporate FX Cash Flow Ingestion, Validation, and Multi-Currency CFC Netting Engine.
Supports pre-loaded SA Commodity Exporter data (USD, EUR, GBP) OR user-uploaded CSV/Excel files.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict, Tuple

import numpy as np
import pandas as pd


SUPPORTED_CURRENCIES = ("USD", "EUR", "GBP")


@dataclass
class CorporateProfile:
    """Financial and treasury policy parameters for the corporate."""

    company_name: str = "Highveld Bulk Resources (Pty) Ltd"
    sector: str = "Thermal Coal & Bulk Minerals Exporter (SA)"
    functional_currency: str = "ZAR"
    annual_revenue_zar: float = 4_200_000_000.0
    projected_ebitda_zar: float = 1_150_000_000.0
    budget_rates: Dict[str, float] = None
    risk_bearing_capacity_pct: float = 0.05
    policy_stance: str = "Neutral"

    def __post_init__(self) -> None:
        if self.budget_rates is None:
            self.budget_rates = {
                "USD/ZAR": 17.85,
                "EUR/ZAR": 19.20,
                "GBP/ZAR": 23.00,
            }

    @property
    def max_acceptable_risk_zar(self) -> float:
        return self.projected_ebitda_zar * self.risk_bearing_capacity_pct


def generate_exporter_cashflows(
    start_date: date | None = None,
    horizon_months: int = 12,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generates a realistic 12-month multi-currency cash flow ledger (USD, EUR, GBP)
    with both inflows and outflows so CFC natural hedging works across currencies.
    """
    if start_date is None:
        start_date = date.today()

    rng = np.random.default_rng(seed)
    rows = []

    for m in range(1, horizon_months + 1):
        value_date = (pd.Timestamp(start_date) + pd.DateOffset(months=m)).date()
        seasonal = 1.0 + 0.08 * np.sin(2 * np.pi * m / 12.0)

        # 1. USD Export Proceeds (Firm near-term, Forecast far-term)
        total_usd_export = round(18_500_000 * seasonal * rng.uniform(0.95, 1.05), -4)
        firm_share = 0.85 if m <= 3 else (0.55 if m <= 6 else (0.25 if m <= 9 else 0.10))
        firm_usd = round(total_usd_export * firm_share, -4)
        forecast_usd = round(total_usd_export - firm_usd, -4)

        rows.append({
            "value_date": value_date,
            "entity": "SA Mining Ops",
            "category": "Coal Export Proceeds",
            "currency": "USD",
            "certainty": "Firm Commitment",
            "amount_fcy": firm_usd,
        })
        rows.append({
            "value_date": value_date,
            "entity": "SA Mining Ops",
            "category": "Coal Export Proceeds",
            "currency": "USD",
            "certainty": "Forecast",
            "amount_fcy": forecast_usd,
        })

        # 2. USD Imported Spares (Natural CFC offset against USD exports)
        rows.append({
            "value_date": value_date,
            "entity": "Procurement & Fleet",
            "category": "Imported Spares & Fuel",
            "currency": "USD",
            "certainty": "Firm Commitment" if m <= 4 else "Forecast",
            "amount_fcy": -round(rng.uniform(2_200_000, 3_000_000), -4),
        })

        # 3. EUR European Sales + Quarterly EUR CapEx (Creates EUR CFC offset)
        if m in (2, 5, 8, 11):
            rows.append({
                "value_date": value_date,
                "entity": "EU Offtake Desk",
                "category": "Specialty Mineral Export",
                "currency": "EUR",
                "certainty": "Firm Commitment" if m <= 5 else "Forecast",
                "amount_fcy": round(rng.uniform(1_200_000, 1_800_000), -4),
            })
        if m in (2, 3, 6, 9, 12):
            rows.append({
                "value_date": value_date,
                "entity": "Capital Projects",
                "category": "OEM Yellow-Metal CapEx",
                "currency": "EUR",
                "certainty": "Firm Commitment" if m <= 6 else "Forecast",
                "amount_fcy": -round(rng.uniform(1_600_000, 2_500_000), -4),
            })

        # 4. GBP UK Engineering / Consulting & UK Export Settlements
        if m in (3, 6, 9, 12):
            rows.append({
                "value_date": value_date,
                "entity": "UK Offtake Desk",
                "category": "UK Bulk Sales",
                "currency": "GBP",
                "certainty": "Firm Commitment" if m <= 6 else "Forecast",
                "amount_fcy": round(rng.uniform(900_000, 1_400_000), -4),
            })
            rows.append({
                "value_date": value_date,
                "entity": "Technical Services",
                "category": "UK Engineering Advisory",
                "currency": "GBP",
                "certainty": "Firm Commitment",
                "amount_fcy": -round(rng.uniform(300_000, 500_000), -4),
            })

    return normalize_cashflow_dataframe(pd.DataFrame(rows), as_of=start_date)


def normalize_cashflow_dataframe(
    raw_df: pd.DataFrame,
    as_of: date | None = None,
) -> pd.DataFrame:
    """
    Cleans and validates ANY uploaded or user-edited cash flow table.
    Accepts flexible column names (e.g., Date/value_date, Currency/ccy, Amount/amount_fcy).
    """
    if as_of is None:
        as_of = date.today()

    if raw_df is None or raw_df.empty:
        return pd.DataFrame(
            columns=["period", "month_num", "value_date", "entity", "category", "currency", "direction", "certainty", "amount_fcy"]
        )

    df = raw_df.copy()
    # Normalize column names to lowercase with underscores
    col_map = {c: str(c).strip().lower().replace(" ", "_") for c in df.columns}
    df = df.rename(columns=col_map)

    # Map common user upload aliases
    alias_rules = {
        "value_date": ["value_date", "date", "settlement_date", "maturity", "maturity_date", "due_date"],
        "currency": ["currency", "ccy", "curr"],
        "amount_fcy": ["amount_fcy", "amount", "notional", "cashflow", "cash_flow", "value"],
        "entity": ["entity", "subsidiary", "business_unit", "unit", "department"],
        "category": ["category", "description", "type", "item"],
        "certainty": ["certainty", "status", "commitment", "confidence"],
        "direction": ["direction", "side", "flow"],
    }

    for target, candidates in alias_rules.items():
        if target not in df.columns:
            for cand in candidates:
                if cand in df.columns:
                    df[target] = df[cand]
                    break

    missing = [req for req in ("value_date", "currency", "amount_fcy") if req not in df.columns]
    if missing:
        raise ValueError(
            f"Uploaded file is missing required column(s): {', '.join(missing)}. "
            "Required columns: value_date, currency (USD/EUR/GBP), amount_fcy."
        )

    # Fill optional descriptive columns cleanly
    if "entity" not in df.columns:
        df["entity"] = "Corporate Treasury"
    if "category" not in df.columns:
        df["category"] = "Commercial FX Flow"
    if "certainty" not in df.columns:
        df["certainty"] = "Firm Commitment"

    # Parse dates, currencies, and numeric amounts safely
    df["value_date"] = pd.to_datetime(df["value_date"], errors="coerce").dt.date
    df["currency"] = df["currency"].astype(str).str.strip().str.upper()
    df["amount_fcy"] = pd.to_numeric(df["amount_fcy"], errors="coerce")

    # Drop completely empty/invalid rows
    df = df.dropna(subset=["value_date", "currency", "amount_fcy"]).copy()
    df = df[df["currency"].isin(SUPPORTED_CURRENCIES)].copy()
    df = df[df["amount_fcy"] != 0].copy()

    # If user provided a Direction column with positive numbers for outflows, flip sign automatically
    if "direction" in df.columns:
        out_mask = df["direction"].astype(str).str.strip().str.lower().isin(["outflow", "import", "pay", "payable", "sell_zar"])
        df.loc[out_mask & (df["amount_fcy"] > 0), "amount_fcy"] *= -1.0

    # Normalize certainty labels
    df["certainty"] = np.where(
        df["certainty"].astype(str).str.lower().str.contains("firm|contract|invoice|commit"),
        "Firm Commitment",
        "Forecast",
    )
    df["direction"] = np.where(df["amount_fcy"] >= 0, "Inflow", "Outflow")

    # Derive period (YYYY-MM) and relative month_num (1..24) from value_date
    df["period"] = df["value_date"].apply(lambda d: d.strftime("%Y-%m"))
    df["month_num"] = df["value_date"].apply(
        lambda d: max(1, (d.year - as_of.year) * 12 + (d.month - as_of.month))
    )

    cols = [
        "period",
        "month_num",
        "value_date",
        "entity",
        "category",
        "currency",
        "direction",
        "certainty",
        "amount_fcy",
    ]
    return df[cols].sort_values(["value_date", "currency"]).reset_index(drop=True)


def compute_cfc_netting(
    cashflows: pd.DataFrame,
    spot_rates: Dict[str, float],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Applies CFC account natural netting across EVERY currency present in the ledger.
    Returns:
      1. Monthly Netted Exposure Schedule (all currencies)
      2. Consolidated Currency Map Summary
    """
    if cashflows.empty:
        return pd.DataFrame(), pd.DataFrame()

    df = cashflows.copy()
    grouped = []

    for (period, ccy), grp in df.groupby(["period", "currency"], sort=True):
        gross_inflow = float(grp.loc[grp["amount_fcy"] > 0, "amount_fcy"].sum())
        gross_outflow = float(grp.loc[grp["amount_fcy"] < 0, "amount_fcy"].sum())
        natural_hedge_fcy = min(gross_inflow, abs(gross_outflow))
        net_exposure_fcy = gross_inflow + gross_outflow

        firm_net = float(grp.loc[grp["certainty"] == "Firm Commitment", "amount_fcy"].sum())
        forecast_net = float(grp.loc[grp["certainty"] == "Forecast", "amount_fcy"].sum())

        value_date = grp["value_date"].max()
        month_num = int(grp["month_num"].max())
        pair = f"{ccy}/ZAR"
        spot = float(spot_rates.get(pair, 1.0))

        grouped.append({
            "period": period,
            "month_num": month_num,
            "value_date": value_date,
            "currency": ccy,
            "pair": pair,
            "gross_inflow_fcy": round(gross_inflow, 2),
            "gross_outflow_fcy": round(gross_outflow, 2),
            "cfc_natural_hedge_fcy": round(natural_hedge_fcy, 2),
            "net_exposure_fcy": round(net_exposure_fcy, 2),
            "firm_net_fcy": round(firm_net, 2),
            "forecast_net_fcy": round(forecast_net, 2),
            "spot_rate": round(spot, 4),
            "net_exposure_zar": round(net_exposure_fcy * spot, 2),
            "cfc_savings_zar": round(natural_hedge_fcy * spot, 2),
        })

    monthly_net = pd.DataFrame(grouped).sort_values(["currency", "period"]).reset_index(drop=True)

    currency_map = (
        monthly_net.groupby("currency", as_index=False)
        .agg(
            gross_inflow_fcy=("gross_inflow_fcy", "sum"),
            gross_outflow_fcy=("gross_outflow_fcy", "sum"),
            cfc_natural_hedge_fcy=("cfc_natural_hedge_fcy", "sum"),
            net_exposure_fcy=("net_exposure_fcy", "sum"),
            firm_net_fcy=("firm_net_fcy", "sum"),
            forecast_net_fcy=("forecast_net_fcy", "sum"),
            net_exposure_zar=("net_exposure_zar", "sum"),
            cfc_savings_zar=("cfc_savings_zar", "sum"),
        )
    )
    gross_volume = currency_map["gross_inflow_fcy"] + currency_map["gross_outflow_fcy"].abs()
    currency_map["natural_hedge_ratio_pct"] = np.where(
        gross_volume > 0,
        (2.0 * currency_map["cfc_natural_hedge_fcy"]) / gross_volume * 100.0,
        0.0,
    ).round(1)

    return monthly_net, currency_map