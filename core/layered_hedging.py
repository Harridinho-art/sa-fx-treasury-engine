"""
core/layered_hedging.py
Flexible SA Layered Hedging & Forward Points Carry Engine.
Accepts either preset profiles OR fully custom Q1-Q4 ratios, FEC/Option splits,
and bank spreads across any currency (USD, EUR, GBP).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from core.market_data import MarketSnapshot


LAYERING_PROFILES: Dict[str, Tuple[float, float, float, float]] = {
    "Linear (100 / 75 / 50 / 25)": (1.00, 0.75, 0.50, 0.25),
    "Aggressive (100 / 85 / 65 / 40)": (1.00, 0.85, 0.65, 0.40),
    "Defensive (80 / 55 / 30 / 15)": (0.80, 0.55, 0.30, 0.15),
    "Custom Ratios": (1.00, 0.75, 0.50, 0.25),
}

POLICY_INSTRUMENT_SPLITS: Dict[str, Dict[str, float]] = {
    "Passive": {"forward_share": 0.72, "option_share": 0.28},
    "Neutral": {"forward_share": 0.50, "option_share": 0.50},
    "Active": {"forward_share": 0.25, "option_share": 0.75},
}


@dataclass
class CarrySummary:
    total_hedged_zar: float
    total_unhedged_zar: float
    overall_hedge_ratio_pct: float
    net_portfolio_carry_zar: float
    total_bank_spread_cost_zar: float
    carry_by_currency: Dict[str, float]


def build_layered_hedge_schedule(
    monthly_net: pd.DataFrame,
    mkt: MarketSnapshot,
    profile_name: str = "Linear (100 / 75 / 50 / 25)",
    policy_stance: str = "Neutral",
    firm_min_cover: float = 0.90,
    custom_q_ratios: Optional[Tuple[float, float, float, float]] = None,
    custom_fec_share: Optional[float] = None,
    bank_markup_pips: float = 25.0,
) -> Tuple[pd.DataFrame, CarrySummary]:
    """
    Builds a live, multi-currency layered hedge execution schedule priced via QuantLib.
    """
    if monthly_net.empty:
        empty_summary = CarrySummary(0.0, 0.0, 0.0, 0.0, 0.0, {})
        return pd.DataFrame(), empty_summary

    q_ratios = custom_q_ratios if custom_q_ratios is not None else LAYERING_PROFILES.get(
        profile_name, (1.00, 0.75, 0.50, 0.25)
    )

    if custom_fec_share is not None:
        fwd_share = float(np.clip(custom_fec_share, 0.0, 1.0))
        opt_share = 1.0 - fwd_share
    else:
        split = POLICY_INSTRUMENT_SPLITS.get(policy_stance, POLICY_INSTRUMENT_SPLITS["Neutral"])
        fwd_share = split["forward_share"]
        opt_share = split["option_share"]

    spread_dec = bank_markup_pips / 10_000.0
    rows = []

    for _, row in monthly_net.iterrows():
        m = int(row["month_num"])
        q_idx = min(max((m - 1) // 3, 0), 3)
        forecast_layer_ratio = q_ratios[q_idx]

        net_fcy = float(row["net_exposure_fcy"])
        firm_fcy = float(row["firm_net_fcy"])
        forecast_fcy = float(row["forecast_net_fcy"])

        if abs(net_fcy) > 0:
            firm_cover_ratio = max(forecast_layer_ratio, firm_min_cover)
            raw_hedged = firm_fcy * firm_cover_ratio + forecast_fcy * forecast_layer_ratio
            if net_fcy > 0:
                hedged_fcy = float(np.clip(raw_hedged, 0.0, net_fcy))
            else:
                hedged_fcy = float(np.clip(raw_hedged, net_fcy, 0.0))
            effective_hr = abs(hedged_fcy / net_fcy)
        else:
            hedged_fcy = 0.0
            effective_hr = 0.0

        unhedged_fcy = net_fcy - hedged_fcy
        forward_fcy = hedged_fcy * fwd_share
        option_fcy = hedged_fcy * opt_share

        # QuantLib CIP forward pricing in the background
        fwd_info = mkt.forward_rate(row["pair"], row["value_date"])
        spot = fwd_info["spot"]
        interbank_fwd = fwd_info["forward"]

        # Apply bank sales spread (exporter gets bid = lower; importer pays offer = higher)
        client_fwd = interbank_fwd - spread_dec if net_fcy >= 0 else interbank_fwd + spread_dec
        fwd_pts_all_in = client_fwd - spot
        carry_zar = hedged_fcy * fwd_pts_all_in
        spread_cost_zar = abs(hedged_fcy) * spread_dec

        rows.append({
            "period": row["period"],
            "month_num": m,
            "quarter": f"Q{q_idx + 1}",
            "value_date": row["value_date"],
            "currency": row["currency"],
            "pair": row["pair"],
            "net_exposure_fcy": round(net_fcy, 2),
            "forecast_layer_pct": round(forecast_layer_ratio * 100.0, 1),
            "effective_hedge_ratio_pct": round(effective_hr * 100.0, 1),
            "hedged_fcy": round(hedged_fcy, 2),
            "unhedged_fcy": round(unhedged_fcy, 2),
            "fec_notional_fcy": round(forward_fcy, 2),
            "option_notional_fcy": round(option_fcy, 2),
            "spot_rate": spot,
            "forward_rate": round(client_fwd, 4),
            "forward_points_cents": round(fwd_pts_all_in * 100.0, 2),
            "forward_carry_zar": round(carry_zar, 2),
            "bank_spread_cost_zar": round(spread_cost_zar, 2),
        })

    schedule = pd.DataFrame(rows)

    total_hedged_zar = float((schedule["hedged_fcy"].abs() * schedule["spot_rate"]).sum())
    total_unhedged_zar = float((schedule["unhedged_fcy"].abs() * schedule["spot_rate"]).sum())
    total_abs_zar = total_hedged_zar + total_unhedged_zar
    overall_hr = (total_hedged_zar / total_abs_zar * 100.0) if total_abs_zar > 0 else 0.0

    carry_by_ccy = (
        schedule.groupby("currency")["forward_carry_zar"].sum().round(2).to_dict()
    )

    summary = CarrySummary(
        total_hedged_zar=round(total_hedged_zar, 2),
        total_unhedged_zar=round(total_unhedged_zar, 2),
        overall_hedge_ratio_pct=round(overall_hr, 1),
        net_portfolio_carry_zar=round(float(schedule["forward_carry_zar"].sum()), 2),
        total_bank_spread_cost_zar=round(float(schedule["bank_spread_cost_zar"].sum()), 2),
        carry_by_currency=carry_by_ccy,
    )
    return schedule, summary