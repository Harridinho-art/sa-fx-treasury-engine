"""
app/state.py
Shared Streamlit Session Context, Caching, and Global Treasury Policy Sidebar.
Uses @st.cache_resource for MarketSnapshot because QuantLib C++ handles are non-picklable.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure the project root is always on Python's import path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.exposures import CorporateProfile, compute_cfc_netting, generate_exporter_cashflows
from core.layered_hedging import LAYERING_PROFILES, POLICY_INSTRUMENT_SPLITS, build_layered_hedge_schedule
from core.market_data import MarketSnapshot, fetch_live_market_data


@st.cache_resource(ttl=900, show_spinner="Fetching live FX market data & bootstrapping QuantLib ZARONIA curves...")
def load_base_market() -> MarketSnapshot:
    """Fetches live yfinance FX spot/history once every 15 minutes."""
    return fetch_live_market_data(period="5y")


def build_stressed_market(
    base_mkt: MarketSnapshot,
    spot_shock_pct: float = 0.0,
    zaronia_shift_bps: int = 0,
) -> MarketSnapshot:
    """Applies interactive spot/rate stress shocks and rebuilds QuantLib curves."""
    if spot_shock_pct == 0.0 and zaronia_shift_bps == 0:
        return base_mkt

    mult = 1.0 + (spot_shock_pct / 100.0)
    shocked_spots = {pair: round(rate * mult, 4) for pair, rate in base_mkt.spot_rates.items()}

    shocked_curves = {ccy: dict(tenors) for ccy, tenors in base_mkt.curves.items()}
    shift_dec = zaronia_shift_bps / 10_000.0
    shocked_curves["ZAR"] = {
        tenor: max(0.005, round(rate + shift_dec, 6))
        for tenor, rate in shocked_curves["ZAR"].items()
    }

    return MarketSnapshot(
        as_of=base_mkt.as_of,
        spot_rates=shocked_spots,
        curves=shocked_curves,
        implied_vols=dict(base_mkt.implied_vols),
        history=base_mkt.history,
        data_source=f"{base_mkt.data_source} (Stressed)",
    )


def render_global_sidebar() -> dict:
    """
    Renders the persistent Treasury Policy & Stress-Test sidebar and computes
    the shared exposure and layered hedging context for all cockpit pages.
    """
    with st.sidebar:
        st.markdown("### Highveld Bulk Resources")
        st.caption("SA Commodity Exporter • Treasury Cockpit")

        if st.button("Refresh Live FX Feed", icon=":material/refresh:", width="stretch"):
            load_base_market.clear()
            st.rerun()

        st.divider()
        st.markdown("#### 1. Hedging Policy Controls")

        layer_profile = st.selectbox(
            "Layered Hedging Programme",
            options=list(LAYERING_PROFILES.keys()),
            index=0,
            help="Quarterly hedge coverage ladder applied to forecasted exposures.",
        )

        policy_stance = st.selectbox(
            "Policy Stance (Instrument Mix)",
            options=list(POLICY_INSTRUMENT_SPLITS.keys()),
            index=1,
            help="Passive (FEC-heavy), Neutral (50/50 FEC & Options), Active (Option-heavy).",
        )

        firm_min_cover = st.slider(
            "Firm Commitment Min Cover (%)",
            min_value=50,
            max_value=100,
            value=90,
            step=5,
        ) / 100.0

        ebitda_limit_pct = st.slider(
            "Board Risk Capacity (% of EBITDA)",
            min_value=2.0,
            max_value=15.0,
            value=5.0,
            step=0.5,
        ) / 100.0

        st.divider()
        st.markdown("#### 2. Live Market Stress Test")
        spot_shock_pct = st.slider(
            "ZAR Spot Shock (%)",
            min_value=-15.0,
            max_value=15.0,
            value=0.0,
            step=1.0,
            help="Negative = ZAR strengthens (hurts exporter); Positive = ZAR weakens.",
        )

        zaronia_shift_bps = st.slider(
            "SARB ZARONIA Curve Shift (bps)",
            min_value=-200,
            max_value=200,
            value=0,
            step=25,
            help="Parallel shift on South African ZARONIA zero curve.",
        )

    base_mkt = load_base_market()
    mkt = build_stressed_market(base_mkt, spot_shock_pct=spot_shock_pct, zaronia_shift_bps=zaronia_shift_bps)

    profile = CorporateProfile(
        risk_bearing_capacity_pct=ebitda_limit_pct,
        policy_stance=policy_stance,
    )
    raw_cf = generate_exporter_cashflows(start_date=mkt.as_of, horizon_months=12)
    monthly_net, ccy_map = compute_cfc_netting(raw_cf, mkt.spot_rates)
    schedule, carry = build_layered_hedge_schedule(
        monthly_net,
        mkt,
        profile_name=layer_profile,
        policy_stance=policy_stance,
        firm_min_cover=firm_min_cover,
    )

    with st.sidebar:
        st.divider()
        st.caption(
            f"**Data Feed:** `{mkt.data_source}`  \n"
            f"**USD/ZAR:** `R{mkt.spot_rates['USD/ZAR']:.4f}`  \n"
            f"**ZARONIA O/N:** `{mkt.curves['ZAR'][0]*100:.2f}%`"
        )

    ctx = {
        "mkt": mkt,
        "profile": profile,
        "raw_cf": raw_cf,
        "monthly_net": monthly_net,
        "ccy_map": ccy_map,
        "schedule": schedule,
        "carry": carry,
        "layer_profile": layer_profile,
        "policy_stance": policy_stance,
        "firm_min_cover": firm_min_cover,
        "spot_shock_pct": spot_shock_pct,
        "zaronia_shift_bps": zaronia_shift_bps,
    }
    st.session_state["ctx"] = ctx
    return ctx