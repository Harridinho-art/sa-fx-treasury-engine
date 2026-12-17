"""
app/Home.py
Single-Page Dark Corporate FX Hedging & ORE Risk Workbench.
Includes plain-English column tooltips (? icons on headers), live reactive SARB/IFRS 9
guardrails, smart multi-sheet CSV/Excel ingestion with non-fabricating workbook context
(N/A when absent), QuantLib pricing, and ORE XVA.
"""

from __future__ import annotations

import io
import sys
import zipfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from core.exposures import (
    CorporateProfile,
    compute_cfc_netting,
    generate_exporter_cashflows,
    normalize_cashflow_dataframe,
)
from core.ifrs9_governance import (
    evaluate_sarb_excon_compliance,
    run_ifrs9_dollar_offset_test,
    simulate_pnl_with_vs_without_hedge_accounting,
)
from core.instruments import (
    price_fec,
    price_participating_forward,
    price_vanilla_option,
    price_zero_cost_collar,
    simulate_tarf,
)
from core.layered_hedging import LAYERING_PROFILES, build_layered_hedge_schedule
from core.market_data import MarketSnapshot, fetch_live_market_data
from core.ore_engine import run_ore_xva_analysis
from core.risk_metrics import compute_portfolio_var
from core.smart_ingestion import (
    _clean_numeric,
    _infer_pair_from_text,
    empty_workbook_context,
    render_smart_ingestion_panel,
)
from db.ledger import TreasuryLedger


st.set_page_config(
    page_title="SA FX Hedging & ORE Workbench",
    page_icon=":material/currency_exchange:",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
        div[data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1F2937;
            border-radius: 8px;
            padding: 12px 14px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(ttl=900, show_spinner="Loading live FX market rates & QuantLib curves...")
def load_base_market() -> MarketSnapshot:
    return fetch_live_market_data(period="5y")


def apply_market_scenario(
    base_mkt: MarketSnapshot,
    spot_shock_pct: float,
    zaronia_shift_bps: int,
    vol_shift_pct: float,
) -> MarketSnapshot:
    if spot_shock_pct == 0.0 and zaronia_shift_bps == 0 and vol_shift_pct == 0.0:
        return base_mkt

    mult = 1.0 + (spot_shock_pct / 100.0)
    spots = {p: round(r * mult, 4) for p, r in base_mkt.spot_rates.items()}

    curves = {c: dict(v) for c, v in base_mkt.curves.items()}
    shift = zaronia_shift_bps / 10_000.0
    curves["ZAR"] = {t: max(0.005, round(r + shift, 6)) for t, r in curves["ZAR"].items()}

    vols = {
        p: max(0.02, round(v + (vol_shift_pct / 100.0), 4))
        for p, v in base_mkt.implied_vols.items()
    }

    return MarketSnapshot(
        as_of=base_mkt.as_of,
        spot_rates=spots,
        curves=curves,
        implied_vols=vols,
        history=base_mkt.history,
        data_source=f"{base_mkt.data_source} (Scenario Active)",
    )


def zip_directory_bytes(folder_path: str) -> bytes:
    buf = io.BytesIO()
    base = Path(folder_path)
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        if base.exists():
            for file in base.rglob("*"):
                if file.is_file():
                    zf.write(file, arcname=file.relative_to(base))
    return buf.getvalue()


def _fmt_fcy_short(val: float | None, ccy: str) -> str:
    if val is None:
        return "N/A"
    sym = {"USD": "$", "EUR": "€", "GBP": "£"}.get(ccy, f"{ccy} ")
    av = abs(val)
    if av >= 1e9:
        return f"{sym}{val / 1e9:,.2f}bn"
    if av >= 1e6:
        return f"{sym}{val / 1e6:,.1f}M"
    return f"{sym}{val:,.0f}"


def _fmt_zar_short(val: float | None) -> str:
    if val is None:
        return "N/A"
    av = abs(val)
    if av >= 1e9:
        return f"R{val / 1e9:,.2f}bn"
    if av >= 1e6:
        return f"R{val / 1e6:,.1f}M"
    return f"R{val:,.0f}"


# =============================================================================
# INITIALIZE MARKET, SESSION CASH FLOWS & WORKBOOK CONTEXT
# =============================================================================
base_mkt = load_base_market()
ledger_db = TreasuryLedger()

if "raw_cashflows" not in st.session_state:
    st.session_state["raw_cashflows"] = generate_exporter_cashflows(
        start_date=base_mkt.as_of, horizon_months=12
    )
    st.session_state["data_label"] = "Pre-Loaded Demo: Highveld Bulk Resources (SA Commodity Exporter)"

if "workbook_context" not in st.session_state:
    st.session_state["workbook_context"] = empty_workbook_context()

wb_ctx = st.session_state["workbook_context"]
is_uploaded = bool(wb_ctx.get("is_uploaded", False))

# =============================================================================
# SIDEBAR: FULL SCENARIO & HEDGING CONTROLS
# =============================================================================
with st.sidebar:
    st.markdown("## FX Hedging Controls")
    st.caption("Every change below recalculates the full workbench immediately.")

    if st.button("Refresh Live yfinance Rates", icon=":material/refresh:", width="stretch"):
        load_base_market.clear()
        st.rerun()

    st.divider()
    st.markdown("#### 1. Market What-If Scenario")
    spot_shock_pct = st.slider(
        "Spot Rate Shock (%)",
        min_value=-25.0,
        max_value=25.0,
        value=0.0,
        step=0.5,
        help="Negative = Rand strengthens (hurts exporters). Positive = Rand weakens.",
    )
    zaronia_shift_bps = st.slider(
        "SA ZARONIA Rate Shift (bps)",
        min_value=-300,
        max_value=300,
        value=0,
        step=25,
        help="Moves South African interest rates in QuantLib, changing forward points & carry.",
    )
    vol_shift_pct = st.slider(
        "FX Volatility Shift (%)",
        min_value=-8.0,
        max_value=15.0,
        value=0.0,
        step=0.5,
        help="Directly shifts option/collar prices in QuantLib and bank credit exposure in ORE.",
    )

    st.divider()
    st.markdown("#### 2. Layered Hedging Rules")
    preset = st.selectbox("Quick Preset", options=list(LAYERING_PROFILES.keys()), index=0)
    def_q1, def_q2, def_q3, def_q4 = LAYERING_PROFILES[preset]

    c_q1, c_q2 = st.columns(2)
    q1_hr = c_q1.number_input("Q1 Cover %", 0, 100, int(def_q1 * 100), 5) / 100.0
    q2_hr = c_q2.number_input("Q2 Cover %", 0, 100, int(def_q2 * 100), 5) / 100.0
    c_q3, c_q4 = st.columns(2)
    q3_hr = c_q3.number_input("Q3 Cover %", 0, 100, int(def_q3 * 100), 5) / 100.0
    q4_hr = c_q4.number_input("Q4 Cover %", 0, 100, int(def_q4 * 100), 5) / 100.0

    firm_min_cover = st.slider("Firm Orders Min Cover (%)", 0, 100, 90, 5) / 100.0
    fec_share = st.slider(
        "FEC vs. Option Mix (% in FECs)",
        min_value=0,
        max_value=100,
        value=60,
        step=5,
        help="Remaining % goes into protective FX Options / Collars.",
    ) / 100.0
    bank_markup_pips = st.number_input(
        "Bank Execution Spread (pips)",
        min_value=0.0,
        max_value=200.0,
        value=25.0,
        step=5.0,
        help="Hidden bank margin built into the FX rate (100 pips = 1 cent in ZAR).",
    )

    st.divider()
    st.markdown("#### 3. Company Risk Anchor")

mkt = apply_market_scenario(base_mkt, spot_shock_pct, zaronia_shift_bps, vol_shift_pct)

wb_ebitda_zar = wb_ctx.get("projected_ebitda_zar")
wb_ebitda_fcy = wb_ctx.get("projected_ebitda_fcy")
wb_ccy = wb_ctx.get("currency", "USD")
wb_pair = f"{wb_ccy}/ZAR" if wb_ccy in {"USD", "EUR", "GBP"} else "USD/ZAR"
wb_spot_active = mkt.spot_rates.get(wb_pair, mkt.spot_rates["USD/ZAR"])

if wb_ebitda_zar is None and wb_ebitda_fcy is not None:
    wb_ebitda_zar = wb_ebitda_fcy * wb_spot_active

with st.sidebar:
    ebitda_available = True
    if is_uploaded and wb_ebitda_zar is None:
        override_ebitda = st.checkbox(
            "Enter EBITDA manually (not found in workbook)",
            value=False,
            help="Off by default so uploaded models are not scored against Highveld's R1,150M demo EBITDA.",
        )
        if override_ebitda:
            ebitda_zar_m = st.number_input("Projected EBITDA (R Millions)", 50.0, 500_000.0, 10_000.0, 500.0)
        else:
            ebitda_available = False
            ebitda_zar_m = 1150.0
            st.caption("EBITDA Risk Limit: **N/A** (not present in uploaded workbook)")
    else:
        default_ebitda_m = (wb_ebitda_zar / 1e6) if (is_uploaded and wb_ebitda_zar is not None) else 1150.0
        ebitda_zar_m = st.number_input(
            "Projected EBITDA (R Millions)",
            50.0,
            1_000_000.0,
            float(round(default_ebitda_m, 1)),
            50.0,
        )
    ebitda_limit_pct = st.slider("Max FX Risk Limit (% of EBITDA)", 1.0, 20.0, 5.0, 0.5) / 100.0

profile = CorporateProfile(
    projected_ebitda_zar=ebitda_zar_m * 1e6,
    risk_bearing_capacity_pct=ebitda_limit_pct,
)

# =============================================================================
# HEADER
# =============================================================================
st.title("SA Corporate FX Hedging & ORE Risk Workbench")
st.caption(
    f"Feed: `{mkt.data_source}` • As of `{mkt.as_of}` • "
    f"Active Dataset: **{st.session_state['data_label']}** • "
    f"Tip: Hover over any column header `?` icon for plain-English explanations."
)

# =============================================================================
# SECTION 1: LIVE FX MARKET & VOLATILITY SPOT CHART
# =============================================================================
st.markdown("### 1. Live FX Market & Historical Volatility")

ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([2, 2, 1.5])
with ctrl_col1:
    default_pair_choice = wb_ccy + "/ZAR" if (is_uploaded and wb_ccy in {"USD", "EUR", "GBP"}) else "USD/ZAR"
    selected_pair = st.segmented_control(
        "Currency Pair",
        options=["USD/ZAR", "EUR/ZAR", "GBP/ZAR"],
        default=default_pair_choice,
    ) or default_pair_choice
with ctrl_col2:
    tf_map = {"3M": 63, "6M": 126, "1Y": 252, "2Y": 504, "5Y": 1260}
    tf_choice = st.segmented_control(
        "Lookback Window",
        options=list(tf_map.keys()),
        default="1Y",
    ) or "1Y"
with ctrl_col3:
    wb_budget_for_pair = wb_ctx.get("budget_fx_rates", {}).get(selected_pair)
    if wb_budget_for_pair is not None:
        default_budget = float(wb_budget_for_pair)
    elif is_uploaded:
        default_budget = round(base_mkt.spot_rates[selected_pair], 2)
    else:
        default_budget = float(profile.budget_rates.get(selected_pair, mkt.spot_rates[selected_pair]))

    budget_key = f"budget_{st.session_state['data_label']}_{selected_pair}"
    user_budget_rate = st.number_input(
        f"Your {selected_pair} Budget Rate",
        min_value=1.0,
        max_value=100.0,
        value=float(default_budget),
        step=0.05,
        format="%.2f",
        key=budget_key,
    )

if is_uploaded:
    if wb_budget_for_pair is not None:
        st.caption(f"Budget rate pulled from uploaded workbook (`{wb_ctx['source_name']}`): **R{wb_budget_for_pair:.4f}**")
    else:
        st.caption(f"Workbook `{selected_pair}` budget rate: **N/A** (defaulting to current live spot; adjust above anytime).")

m1, m2, m3, m4 = st.columns(4)
live_spot = mkt.spot_rates[selected_pair]
realized_vol = mkt.realized_volatility(tf_map[tf_choice]).get(selected_pair, 0.14) * 100.0
fwd_12m = mkt.forward_rate(selected_pair, (pd.Timestamp(mkt.as_of) + pd.DateOffset(months=12)).date())

m1.metric(f"{selected_pair} Active Spot", f"R{live_spot:.4f}", delta=f"Shock: {spot_shock_pct:+.1f}%")
m2.metric(f"{selected_pair} 12M Forward", f"R{fwd_12m['forward']:.4f}", delta=f"{fwd_12m['forward_points']*100:+.1f}c carry")
m3.metric(f"{tf_choice} Realized Volatility", f"{realized_vol:.2f}%", delta=f"Implied: {mkt.implied_vols[selected_pair]*100:.1f}%")
m4.metric("ZARONIA Overnight", f"{mkt.curves['ZAR'][0]*100:.2f}%", delta=f"Shift: {zaronia_shift_bps:+d} bps")

if not mkt.history.empty and selected_pair in mkt.history.columns:
    hist_s = mkt.history[selected_pair].tail(tf_map[tf_choice])
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_s.index,
            y=hist_s.values,
            mode="lines",
            name=f"{selected_pair} Historical Spot",
            line=dict(color="#00D4AA", width=2.2),
            fill="tozeroy",
            fillcolor="rgba(0, 212, 170, 0.09)",
        )
    )
    fig.add_hline(
        y=user_budget_rate,
        line_dash="dash",
        line_color="#F59E0B",
        annotation_text=f"Budget Rate: R{user_budget_rate:.2f}",
        annotation_font_color="#F59E0B",
    )
    if spot_shock_pct != 0.0:
        fig.add_hline(
            y=live_spot,
            line_dash="dot",
            line_color="#EF4444",
            annotation_text=f"Stressed Spot: R{live_spot:.2f}",
            annotation_font_color="#EF4444",
        )
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin=dict(l=10, r=10, t=15, b=10),
        yaxis_title="ZAR per 1 FCY",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(gridcolor="#1F2937"),
        yaxis=dict(gridcolor="#1F2937"),
        showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")

if wb_ctx.get("fx_scenarios_df") is not None:
    st.markdown(f"**Uploaded Workbook FX & Commodity Scenarios (`{wb_ctx['source_name']}`)**")
    scen_df = wb_ctx["fx_scenarios_df"].copy()
    fx_col = next((c for c in scen_df.columns if _infer_pair_from_text(c)), None)
    if fx_col:
        pair_tag = _infer_pair_from_text(fx_col)
        ref_spot = mkt.spot_rates.get(pair_tag, live_spot)
        scen_df["Implied Shock vs Active Spot"] = scen_df[fx_col].apply(
            lambda v: f"{((_clean_numeric(v) - ref_spot) / ref_spot * 100):+.1f}%"
            if (_clean_numeric(v) is not None and ref_spot > 0) else "N/A"
        )
    st.dataframe(scen_df, width="stretch", hide_index=True)

if wb_ctx.get("market_benchmarks_df") is not None:
    with st.expander(f"Commodity & Market Benchmarks (from `{wb_ctx['source_name']}`)", expanded=False):
        st.dataframe(wb_ctx["market_benchmarks_df"], width="stretch", hide_index=True)

st.divider()

# =============================================================================
# SECTION 2: REAL DATA INGESTION & LIVE EDITABLE CASH FLOW LEDGER
# =============================================================================
st.markdown("### 2. Cash Flow Data Ingestion & Live Editor")
st.caption(
    "Upload any corporate FX cash flow CSV/Excel file (standard ledgers or multi-sheet liquidity models), "
    "or edit/add/delete rows directly below. Positive = Inflow (Export), Negative = Outflow (Import)."
)

up_col1, up_col2, up_col3 = st.columns([2.5, 1.2, 1.2])
with up_col1:
    uploaded = st.file_uploader(
        "Upload FX Cash Flows (CSV or Excel)",
        type=["csv", "xlsx"],
        label_visibility="collapsed",
    )
with up_col2:
    template_csv = st.session_state["raw_cashflows"][
        ["value_date", "entity", "category", "currency", "certainty", "amount_fcy"]
    ].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download CSV Template",
        data=template_csv,
        file_name="fx_cashflows_template.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
with up_col3:
    if st.button("Reset to SA Exporter Demo", icon=":material/restart_alt:", width="stretch"):
        st.session_state["raw_cashflows"] = generate_exporter_cashflows(
            start_date=base_mkt.as_of, horizon_months=12
        )
        st.session_state["data_label"] = "Pre-Loaded Demo: Highveld Bulk Resources (SA Commodity Exporter)"
        st.session_state["workbook_context"] = empty_workbook_context()
        st.session_state.pop("cashflow_editor", None)
        st.session_state.pop("_smart_auto_loaded_sig", None)
        st.rerun()

if st.session_state.get("_upload_success_msg"):
    st.success(st.session_state.pop("_upload_success_msg"))

if uploaded is not None:
    def _normalize_smart_upload(df: pd.DataFrame) -> pd.DataFrame:
        df_in = df.copy()
        if "description" in df_in.columns and "category" not in df_in.columns:
            df_in = df_in.rename(columns={"description": "category"})
        return normalize_cashflow_dataframe(df_in, as_of=mkt.as_of)

    ingested_df, ingested_label, ingested_ctx = render_smart_ingestion_panel(
        uploaded,
        _normalize_smart_upload,
    )
    if ingested_df is not None:
        if ingested_df.empty:
            st.error("No valid USD, EUR, or GBP rows remained after normalization. Check your currency and date selections.")
        else:
            st.session_state["raw_cashflows"] = ingested_df
            st.session_state["data_label"] = f"{ingested_label} ({len(ingested_df)} rows)"
            st.session_state["workbook_context"] = ingested_ctx or empty_workbook_context()
            st.session_state["_upload_success_msg"] = (
                f"Applied **{len(ingested_df)}** FX cash flows & relevant workbook context from **{ingested_label}**."
            )
            st.session_state.pop("cashflow_editor", None)
            st.rerun()

if is_uploaded:
    has_budget = bool(wb_ctx.get("budget_fx_rates"))
    has_scen = wb_ctx.get("fx_scenarios_df") is not None
    has_bm = wb_ctx.get("market_benchmarks_df") is not None
    has_liq = any(wb_ctx.get(k) is not None for k in ["opening_cash_fcy", "closing_cash_fcy", "undrawn_rcf_fcy", "rmi_fcy", "total_available_liquidity_fcy"])
    has_debt = wb_ctx.get("debt_profile_df") is not None
    has_ebitda = (wb_ctx.get("projected_ebitda_zar") is not None) or (wb_ctx.get("projected_ebitda_fcy") is not None)

    cov_rows = [
        {"Section": "1. Market & Scenarios", "Workbook Data": ", ".join(p for p, ok in [("Budget FX", has_budget), ("Scenarios", has_scen), ("Benchmarks", has_bm)] if ok) or "N/A", "Status": "Populated" if (has_budget or has_scen or has_bm) else "N/A (uses live yfinance)"},
        {"Section": "2. Active Cash Flows", "Workbook Data": f"{len(st.session_state['raw_cashflows'])} rows ({', '.join(wb_ctx.get('entities', []))})", "Status": "Populated"},
        {"Section": "3. CFC / Liquidity / Debt", "Workbook Data": ", ".join(p for p, ok in [("Cash/RCF/RMI", has_liq), ("Debt Profile", has_debt), ("EBITDA", has_ebitda)] if ok) or "CFC from Cash Flows only", "Status": "Populated" if (has_liq or has_debt or has_ebitda) else "Partial (Liquidity/EBITDA: N/A)"},
        {"Section": "4. Layered Hedging", "Workbook Data": f"Driven by uploaded flows ({wb_ctx.get('currency', 'MULTI')})", "Status": "Populated"},
        {"Section": "5A. Deal Scenario Tester", "Workbook Data": "N/A (standalone sandbox)", "Status": "Standalone"},
        {"Section": "5B. ORE Credit / XVA", "Workbook Data": "Driven by Section 4 hedge book", "Status": "Populated"},
        {"Section": "5C. IFRS 9 / SARB", "Workbook Data": "EBITDA Limit: " + ("Populated" if ebitda_available else "N/A"), "Status": "Partial" if not ebitda_available else "Populated"},
    ]
    with st.expander(f"Workbook Data Coverage Map — `{wb_ctx['source_name']}` (Populated vs N/A)", expanded=True):
        st.dataframe(pd.DataFrame(cov_rows), width="stretch", hide_index=True)

edit_view = st.session_state["raw_cashflows"][
    ["value_date", "entity", "category", "currency", "certainty", "amount_fcy"]
].copy()

edited_df = st.data_editor(
    edit_view,
    num_rows="dynamic",
    width="stretch",
    height=250,
    column_config={
        "value_date": st.column_config.DateColumn("Settlement Date", required=True, help="Date the foreign currency cash is received or paid."),
        "entity": st.column_config.TextColumn("Entity / Unit", help="Business division or subsidiary owning the cash flow."),
        "category": st.column_config.TextColumn("Description", help="Commercial source (e.g., Coal Export Proceeds, Imported Spares)."),
        "currency": st.column_config.SelectboxColumn("CCY", options=["USD", "EUR", "GBP"], required=True, help="Foreign currency (USD, EUR, or GBP)."),
        "certainty": st.column_config.SelectboxColumn("Certainty", options=["Firm Commitment", "Forecast"], required=True, help="Firm = signed invoice/contract; Forecast = expected future shipment."),
        "amount_fcy": st.column_config.NumberColumn("Amount (+Inflow / -Outflow)", format="%.0f", required=True, help="Positive for export inflows, negative for import outflows."),
    },
    key="cashflow_editor",
)

try:
    active_cashflows = normalize_cashflow_dataframe(edited_df, as_of=mkt.as_of)
except Exception as exc:
    st.error(f"Check your edited rows: {exc}")
    st.stop()

if active_cashflows.empty:
    st.warning("Add at least one valid USD, EUR, or GBP cash flow row above to run the engine.")
    st.stop()

# Live calculations from active cashflows
monthly_net, ccy_map = compute_cfc_netting(active_cashflows, mkt.spot_rates)
schedule, carry = build_layered_hedge_schedule(
    monthly_net,
    mkt,
    firm_min_cover=firm_min_cover,
    custom_q_ratios=(q1_hr, q2_hr, q3_hr, q4_hr),
    custom_fec_share=fec_share,
    bank_markup_pips=bank_markup_pips,
)

var_unhedged = compute_portfolio_var(monthly_net, mkt, profile, confidence=0.99, horizon_days=10)
open_residual_df = schedule[["pair", "unhedged_fcy", "spot_rate"]].copy()
open_residual_df["net_exposure_zar"] = open_residual_df["unhedged_fcy"] * open_residual_df["spot_rate"]
var_hedged = compute_portfolio_var(open_residual_df, mkt, profile, confidence=0.99, horizon_days=10)

total_abs_fcy = float(active_cashflows["amount_fcy"].abs().sum())
firm_abs_fcy = float(active_cashflows.loc[active_cashflows["certainty"] == "Firm Commitment", "amount_fcy"].abs().sum())
firm_share_pct = (firm_abs_fcy / total_abs_fcy * 100.0) if total_abs_fcy > 0 else 0.0

st.divider()

# =============================================================================
# SECTION 3: CONSOLIDATED CURRENCY MAP, CFC NETTING & UPLOADED LIQUIDITY BUFFERS
# =============================================================================
st.markdown("### 3. Consolidated Currency Map & Multi-Currency CFC Netting")

total_net_zar = float(ccy_map["net_exposure_zar"].sum())
total_cfc_zar = float(ccy_map["cfc_savings_zar"].sum())
k1, k2, k3, k4 = st.columns(4)
k1.metric("Net Open Portfolio (ZAR)", _fmt_zar_short(total_net_zar), delta=f"{len(ccy_map)} active currencies")
k2.metric("CFC Natural Hedge Offset", _fmt_zar_short(total_cfc_zar), delta="Zero bank spread paid")
k3.metric(
    "10-Day VaR: Before → After Hedge",
    _fmt_zar_short(var_hedged.parametric_var_zar),
    delta=f"Down from {_fmt_zar_short(var_unhedged.parametric_var_zar)}",
)
if ebitda_available:
    k4.metric(
        "Residual Risk vs. EBITDA Limit",
        f"{var_hedged.var_to_ebitda_pct:.1f}%",
        delta="WITHIN LIMIT" if not var_hedged.breaches_capacity else f"OVER {ebitda_limit_pct*100:.1f}% LIMIT",
        delta_color="normal" if not var_hedged.breaches_capacity else "inverse",
    )
else:
    k4.metric(
        "Residual Risk vs. EBITDA Limit",
        "N/A",
        delta="EBITDA not in workbook",
        delta_color="off",
    )

st.markdown("**Consolidated Currency Map (All Active Currencies)**")
st.dataframe(
    ccy_map,
    width="stretch",
    hide_index=True,
    column_config={
        "currency": st.column_config.TextColumn("CCY", help="Foreign currency code."),
        "gross_inflow_fcy": st.column_config.NumberColumn("Gross Inflow (FCY)", format="%,.0f", help="Total incoming foreign currency from exports/sales."),
        "gross_outflow_fcy": st.column_config.NumberColumn("Gross Outflow (FCY)", format="%,.0f", help="Total outgoing foreign currency for imports/CapEx."),
        "cfc_natural_hedge_fcy": st.column_config.NumberColumn("CFC Netted (FCY)", format="%,.0f", help="Amount matched inside a Customer Foreign Currency (CFC) account without converting through a bank."),
        "net_exposure_fcy": st.column_config.NumberColumn("Net Open (FCY)", format="%,.0f", help="Remaining exposure after natural CFC netting that actually needs hedging."),
        "firm_net_fcy": st.column_config.NumberColumn("Firm Net (FCY)", format="%,.0f", help="Portion of net exposure backed by signed contracts/invoices."),
        "forecast_net_fcy": st.column_config.NumberColumn("Forecast Net (FCY)", format="%,.0f", help="Portion of net exposure based on budgeted future shipments."),
        "net_exposure_zar": st.column_config.NumberColumn("Net Exposure (ZAR)", format="R%,.0f", help="Rand value of the net open exposure at the active spot rate."),
        "cfc_savings_zar": st.column_config.NumberColumn("CFC Savings (ZAR)", format="R%,.0f", help="Rand value naturally hedged via CFC accounts, avoiding unnecessary bank FX spreads."),
        "natural_hedge_ratio_pct": st.column_config.NumberColumn("Natural Hedge %", format="%.1f%%", help="Percentage of total FX volume naturally cancelled out before hedging."),
    },
)

ccy_filter = st.segmented_control(
    "Filter Monthly CFC Netting by Currency",
    options=["All"] + sorted(monthly_net["currency"].unique().tolist()),
    default="All",
) or "All"

net_view = monthly_net if ccy_filter == "All" else monthly_net[monthly_net["currency"] == ccy_filter]
st.dataframe(
    net_view[["period", "currency", "gross_inflow_fcy", "gross_outflow_fcy", "cfc_natural_hedge_fcy", "net_exposure_fcy", "spot_rate", "net_exposure_zar", "cfc_savings_zar"]],
    width="stretch",
    hide_index=True,
    height=240,
    column_config={
        "period": st.column_config.TextColumn("Period", help="Settlement month (YYYY-MM)."),
        "currency": st.column_config.TextColumn("CCY"),
        "gross_inflow_fcy": st.column_config.NumberColumn("Inflows (FCY)", format="%,.0f"),
        "gross_outflow_fcy": st.column_config.NumberColumn("Outflows (FCY)", format="%,.0f"),
        "cfc_natural_hedge_fcy": st.column_config.NumberColumn("CFC Offset (FCY)", format="%,.0f", help="Monthly inflow/outflow cancelled inside the CFC account."),
        "net_exposure_fcy": st.column_config.NumberColumn("Net Exposure (FCY)", format="%,.0f", help="Net cash flow left to hedge this month."),
        "spot_rate": st.column_config.NumberColumn("Active Spot", format="R%.4f", help="Live yfinance spot rate (plus any stress shock you applied)."),
        "net_exposure_zar": st.column_config.NumberColumn("Net Value (ZAR)", format="R%,.0f"),
        "cfc_savings_zar": st.column_config.NumberColumn("CFC Savings (ZAR)", format="R%,.0f"),
    },
)

# Uploaded Liquidity Buffers, Debt Maturity & Live FX Spot Shock Revaluation
if is_uploaded:
    st.markdown(f"**Liquidity Headroom & Balance Sheet Context (`{', '.join(wb_ctx.get('entities', []))}` — Revalued Live at {wb_pair} R{wb_spot_active:.4f})**")
    open_c = wb_ctx.get("opening_cash_fcy")
    close_c = wb_ctx.get("closing_cash_fcy")
    rcf_c = wb_ctx.get("undrawn_rcf_fcy")
    rmi_c = wb_ctx.get("rmi_fcy")
    tot_liq_c = wb_ctx.get("total_available_liquidity_fcy")

    l1, l2, l3, l4 = st.columns(4)
    l1.metric(
        "Opening Cash",
        _fmt_fcy_short(open_c, wb_ccy),
        delta=_fmt_zar_short(open_c * wb_spot_active) if open_c is not None else "N/A",
        delta_color="off",
    )
    l2.metric(
        "Closing Cash",
        _fmt_fcy_short(close_c, wb_ccy),
        delta=_fmt_zar_short(close_c * wb_spot_active) if close_c is not None else "N/A",
        delta_color="off",
    )
    l3.metric(
        "Undrawn RCF",
        _fmt_fcy_short(rcf_c, wb_ccy),
        delta=_fmt_zar_short(rcf_c * wb_spot_active) if rcf_c is not None else "Not in workbook",
        delta_color="off",
    )
    l4.metric(
        "Total Liquidity / RMI",
        _fmt_fcy_short(tot_liq_c, wb_ccy),
        delta=f"RMI: {_fmt_fcy_short(rmi_c, wb_ccy)}" if rmi_c is not None else "RMI: N/A",
        delta_color="off",
    )

    liq_tl = wb_ctx.get("liquidity_timeline")
    if liq_tl is not None and not liq_tl.empty:
        agg_tl = liq_tl.groupby(["value_date", "period_label"], as_index=False).sum(numeric_only=True).sort_values("value_date")
        fig_liq = go.Figure()
        if "closing_cash" in agg_tl.columns:
            fig_liq.add_trace(go.Bar(x=agg_tl["period_label"], y=(agg_tl["closing_cash"] * wb_spot_active) / 1e9, name="Closing Cash (ZAR bn)", marker_color="#00D4AA"))
        if "undrawn_rcf" in agg_tl.columns:
            fig_liq.add_trace(go.Bar(x=agg_tl["period_label"], y=(agg_tl["undrawn_rcf"] * wb_spot_active) / 1e9, name="Undrawn RCF (ZAR bn)", marker_color="#3B82F6"))
        if "rmi" in agg_tl.columns:
            fig_liq.add_trace(go.Bar(x=agg_tl["period_label"], y=(agg_tl["rmi"] * wb_spot_active) / 1e9, name="RMI (ZAR bn)", marker_color="#F59E0B"))
        fig_liq.update_layout(
            barmode="stack",
            template="plotly_dark",
            height=260,
            margin=dict(l=10, r=10, t=20, b=10),
            yaxis_title="ZAR Billions (at Active Spot)",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis=dict(gridcolor="#1F2937"),
            yaxis=dict(gridcolor="#1F2937"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig_liq, width="stretch")

    debt_df = wb_ctx.get("debt_profile_df")
    if debt_df is not None and not debt_df.empty:
        debt_view = debt_df.copy()
        debt_view["ZAR Equivalent (Active Spot)"] = debt_view["Amount (FCY)"] * wb_spot_active
        with st.expander(f"Debt Maturity Profile (revalued live at {wb_pair} R{wb_spot_active:.4f})", expanded=True):
            st.dataframe(
                debt_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "Maturity Bucket": st.column_config.TextColumn("Maturity Bucket"),
                    "Amount (FCY)": st.column_config.NumberColumn(f"Principal ({wb_ccy})", format="%,.0f"),
                    "ZAR Equivalent (Active Spot)": st.column_config.NumberColumn("ZAR Equivalent (Active Spot)", format="R%,.0f"),
                },
            )

    if wb_ctx.get("macro_assumptions_df") is not None:
        with st.expander("Extracted Workbook Assumptions"):
            st.dataframe(wb_ctx["macro_assumptions_df"], width="stretch", hide_index=True)

    if wb_ctx.get("commentary_notes"):
        with st.expander("Workbook Stress Commentary & Notes (full sheet text)"):
            for note in wb_ctx["commentary_notes"]:
                st.markdown(f"- {note}")

st.divider()

# =============================================================================
# SECTION 4: LAYERED EXECUTION SCHEDULE & CSV EXPORT
# =============================================================================
st.markdown("### 4. Layered Hedging Execution Schedule (QuantLib-Priced)")
ccy_note = (
    f" • Uniform import currency: **{wb_ccy}** (edit individual rows in Section 2 for multi-currency)"
    if (is_uploaded and wb_ctx.get("uniform_currency")) else ""
)
st.caption(
    f"Active Ladder: **Q1 {q1_hr*100:.0f}% | Q2 {q2_hr*100:.0f}% | Q3 {q3_hr*100:.0f}% | Q4 {q4_hr*100:.0f}%** • "
    f"Mix: **{fec_share*100:.0f}% FEC / {(1-fec_share)*100:.0f}% Option** • Spread: **{bank_markup_pips:.0f} pips**{ccy_note}"
)

s1, s2, s3, s4 = st.columns(4)
s1.metric("Overall Hedge Ratio", f"{carry.overall_hedge_ratio_pct:.1f}%", delta=f"{_fmt_zar_short(carry.total_hedged_zar)} covered")
s2.metric("Unhedged Residual", _fmt_zar_short(carry.total_unhedged_zar), delta="Floating at spot")
s3.metric("Net Forward Points Carry", f"R{carry.net_portfolio_carry_zar / 1e6:+,.2f}M", delta="ZARONIA vs Foreign rate diff")
s4.metric("Ex-Ante Bank Spread Cost", f"R{carry.total_bank_spread_cost_zar / 1e6:,.2f}M", delta=f"At {bank_markup_pips:.0f} pips")

sched_ccy = st.segmented_control(
    "Filter Execution Schedule by Currency",
    options=["All"] + sorted(schedule["currency"].unique().tolist()),
    default="All",
    key="sched_ccy_filter",
) or "All"

sched_view = schedule if sched_ccy == "All" else schedule[schedule["currency"] == sched_ccy]
st.dataframe(
    sched_view,
    width="stretch",
    hide_index=True,
    height=320,
    column_config={
        "period": st.column_config.TextColumn("Period"),
        "month_num": st.column_config.NumberColumn("Month #", format="%d"),
        "quarter": st.column_config.TextColumn("Quarter", help="Determines which Q1-Q4 hedge cover % applies."),
        "value_date": st.column_config.DateColumn("Value Date", help="Exact maturity date priced by QuantLib."),
        "currency": st.column_config.TextColumn("CCY"),
        "pair": st.column_config.TextColumn("Pair"),
        "net_exposure_fcy": st.column_config.NumberColumn("Net Exposure", format="%,.0f", help="Net currency amount after CFC netting."),
        "forecast_layer_pct": st.column_config.NumberColumn("Layer Target %", format="%.0f%%", help="Your Q1-Q4 cover target applied to forecasted amounts."),
        "effective_hedge_ratio_pct": st.column_config.NumberColumn("Final Cover %", format="%.1f%%", help="Blended % hedged after applying your Firm Orders Min Cover."),
        "hedged_fcy": st.column_config.NumberColumn("Hedged Amt", format="%,.0f", help="Total foreign currency locked in via FECs + Options."),
        "unhedged_fcy": st.column_config.NumberColumn("Open Spot Amt", format="%,.0f", help="Unhedged balance left floating at future spot."),
        "fec_notional_fcy": st.column_config.NumberColumn("FEC Amt", format="%,.0f", help="Portion executed via Forward Exchange Contracts (fixed rate)."),
        "option_notional_fcy": st.column_config.NumberColumn("Option Amt", format="%,.0f", help="Portion executed via FX Options / Collars (downside floor + upside)."),
        "spot_rate": st.column_config.NumberColumn("Spot Rate", format="R%.4f"),
        "forward_rate": st.column_config.NumberColumn("All-In Fwd Rate", format="R%.4f", help="QuantLib forward rate after deducting your bank's execution spread."),
        "forward_points_cents": st.column_config.NumberColumn("Fwd Points", format="%+.1fc", help="Difference between Forward and Spot in ZAR cents (driven by ZARONIA minus foreign rate)."),
        "forward_carry_zar": st.column_config.NumberColumn("Carry Impact (ZAR)", format="R%+,.0f", help="Extra Rand earned (positive for exporters) or paid (negative for importers) from forward points."),
        "bank_spread_cost_zar": st.column_config.NumberColumn("Bank Spread (ZAR)", format="R%,.0f", help="Estimated hidden Rand margin paid to the bank on this trade."),
    },
)

st.download_button(
    "Export Execution Schedule (CSV)",
    data=schedule.to_csv(index=False).encode("utf-8"),
    file_name=f"layered_execution_schedule_{mkt.as_of}.csv",
    mime="text/csv",
    icon=":material/download:",
    width="stretch",
)

st.divider()

# =============================================================================
# SECTION 5: DEAL SCENARIO TESTER, ORE COUNTERPARTY XVA & IFRS 9 GUARDRAILS
# =============================================================================
st.markdown("### 5. Deal Scenario Tester, ORE Credit/XVA & Governance")
tab_pricer, tab_ore, tab_gov = st.tabs([
    "Interactive Deal Pricer & Spot Matrix (QuantLib)",
    "ORE Counterparty Credit Lines, CVA & XML Export",
    "IFRS 9 Hedge Accounting & SARB ExCon Guardrails",
])

# --- TAB A: QUANTLIB INTERACTIVE DEAL PRICER (STANDALONE SANDBOX) ---
with tab_pricer:
    st.caption(
        "**Standalone Deal Sandbox** (independent of uploaded workbook) — test any single shipment or invoice "
        "across FEC, Vanilla Option, Zero-Cost Collar, Participating Forward, and TARF."
    )
    p1, p2, p3, p4, p5 = st.columns(5)
    deal_pair = p1.selectbox("Pair", ["USD/ZAR", "EUR/ZAR", "GBP/ZAR"], index=0)
    deal_dir = p2.selectbox("Role", ["Exporter (Sell FCY)", "Importer (Buy FCY)"], index=0)
    deal_notional = p3.number_input("Notional (FCY)", 100_000.0, 200_000_000.0, 10_000_000.0, 500_000.0, format="%.0f")
    deal_months = p4.slider("Tenor (Months)", 1, 24, 6)
    is_exp = deal_dir.startswith("Exporter")
    dir_key = "exporter" if is_exp else "importer"

    deal_mat = (pd.Timestamp(mkt.as_of) + pd.DateOffset(months=deal_months)).date()
    deal_spot = mkt.spot_rates[deal_pair]
    default_strike = round(deal_spot * (0.98 if is_exp else 1.02), 2)
    deal_strike = p5.number_input("Protection Strike (ZAR)", 1.0, 100.0, float(default_strike), 0.05, format="%.2f")

    fec_q = price_fec(mkt, deal_pair, deal_notional, deal_mat, dir_key, bank_markup_pips)
    opt_q = price_vanilla_option(mkt, deal_pair, deal_notional, deal_mat, deal_strike, dir_key)
    col_q = price_zero_cost_collar(mkt, deal_pair, deal_notional, deal_mat, deal_strike, dir_key)
    pf_q = price_participating_forward(mkt, deal_pair, deal_notional, deal_mat, deal_strike, dir_key)
    tarf_q = simulate_tarf(mkt, deal_pair, monthly_notional_fcy=deal_notional / 2.0, n_fixings=min(deal_months, 12), direction=dir_key)

    specs_df = pd.DataFrame([
        {
            "Instrument": "Forward Exchange Contract (FEC)",
            "Upfront Cash": "R0",
            "Worst-Case Rate": f"R{fec_q.client_all_in_rate:.4f}",
            "Upside Potential": "None (100% Fixed)",
            "Key Note": f"Ex-ante bank spread: R{fec_q.ex_ante_cost_zar:,.0f}",
        },
        {
            "Instrument": f"Vanilla FX {opt_q.option_type} Option",
            "Upfront Cash": f"R{opt_q.premium_total_zar:,.0f} ({opt_q.premium_pct_of_notional:.2f}%)",
            "Worst-Case Rate": f"R{opt_q.worst_case_rate:.4f}",
            "Upside Potential": "100% Unlimited",
            "Key Note": f"Delta: {opt_q.delta:.3f} | Break-even vs FEC: R{opt_q.breakeven_vs_forward:.4f}",
        },
        {
            "Instrument": "Zero-Cost Collar (Risk Reversal)",
            "Upfront Cash": "R0",
            "Worst-Case Rate": f"R{col_q.protection_strike:.4f}",
            "Upside Potential": f"Capped at R{col_q.participation_strike:.4f}",
            "Key Note": f"{col_q.upside_band_cents:.1f}c participation band | Net Delta: {col_q.net_delta:.3f}",
        },
        {
            "Instrument": "Zero-Cost Participating Forward",
            "Upfront Cash": "R0",
            "Worst-Case Rate": f"R{pf_q.protection_strike:.4f}",
            "Upside Potential": f"{pf_q.participation_pct:.1f}% Unlimited",
            "Key Note": f"Obligated on {pf_q.obligated_ratio_pct:.1f}% if spot moves favourably",
        },
        {
            "Instrument": "Target Redemption Forward (TARF 2x)",
            "Upfront Cash": "R0",
            "Worst-Case Rate": f"R{tarf_q.tail_worst_5pct_rate:.4f} (5% Tail)",
            "Upside Potential": f"Enhanced Strike R{tarf_q.enhanced_strike:.4f}",
            "Key Note": f"Early Knock-Out Risk: {tarf_q.prob_early_knockout_pct:.1f}% (2x leverage if adverse)",
        },
    ])
    st.dataframe(
        specs_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Instrument": st.column_config.TextColumn("Instrument", help="FX derivative structure priced via QuantLib."),
            "Upfront Cash": st.column_config.TextColumn("Upfront Cash", help="Cash premium paid on Day 1 to enter the hedge."),
            "Worst-Case Rate": st.column_config.TextColumn("Worst-Case Rate", help="Guaranteed floor (exporter) or ceiling (importer) after accounting for premium."),
            "Upside Potential": st.column_config.TextColumn("Upside Potential", help="How much you can benefit if the exchange rate moves in your favour."),
            "Key Note": st.column_config.TextColumn("Key Note", help="Hidden spread, break-even level, or knock-out warning."),
        },
    )

    st.markdown("**Exact Rand Cash Outcome Matrix Across Possible Maturity Spot Rates**")
    custom_test_spot = st.number_input(
        f"Test Any Custom {deal_pair} Maturity Rate (ZAR)",
        min_value=1.0,
        max_value=100.0,
        value=round(deal_spot * 0.92, 2),
        step=0.10,
        format="%.2f",
    )
    test_spots = sorted(
        set([
            round(deal_spot * 0.85, 2),
            round(deal_spot * 0.95, 2),
            round(deal_spot, 2),
            round(deal_spot * 1.05, 2),
            round(deal_spot * 1.15, 2),
            round(custom_test_spot, 2),
        ])
    )
    alpha = pf_q.obligated_ratio_pct / 100.0
    part = pf_q.participation_pct / 100.0
    matrix_rows = []
    for s in test_spots:
        if is_exp:
            opt_r = max(opt_q.strike, s) - opt_q.premium_per_fcy
            col_r = min(max(s, col_q.protection_strike), col_q.participation_strike)
            pf_r = pf_q.protection_strike if s <= pf_q.protection_strike else alpha * pf_q.protection_strike + part * s
        else:
            opt_r = min(opt_q.strike, s) + opt_q.premium_per_fcy
            col_r = max(min(s, col_q.protection_strike), col_q.participation_strike)
            pf_r = pf_q.protection_strike if s >= pf_q.protection_strike else alpha * pf_q.protection_strike + part * s

        tag = " ← YOUR TEST" if abs(s - custom_test_spot) < 1e-4 else ""
        matrix_rows.append({
            "spot_label": f"R{s:.2f}{tag}",
            "unhedged": deal_notional * s,
            "fec": deal_notional * fec_q.client_all_in_rate,
            "opt": deal_notional * opt_r,
            "collar": deal_notional * col_r,
            "pf": deal_notional * pf_r,
            "fec_vs_spot": (deal_notional * fec_q.client_all_in_rate - deal_notional * s) * (1 if is_exp else -1),
        })
    st.dataframe(
        pd.DataFrame(matrix_rows),
        width="stretch",
        hide_index=True,
        column_config={
            "spot_label": st.column_config.TextColumn("Maturity Spot", help="Possible exchange rate on the settlement date."),
            "unhedged": st.column_config.NumberColumn("Unhedged (ZAR)", format="R%,.0f", help="Raw Rand cash if you did not hedge at all."),
            "fec": st.column_config.NumberColumn("FEC All-In (ZAR)", format="R%,.0f", help="Fixed Rand cash locked in by a Forward Exchange Contract."),
            "opt": st.column_config.NumberColumn("Option Net (ZAR)", format="R%,.0f", help="Final Rand cash after subtracting the upfront option premium."),
            "collar": st.column_config.NumberColumn("Zero-Cost Collar (ZAR)", format="R%,.0f", help="Protected at your floor, capped at your ceiling, R0 upfront."),
            "pf": st.column_config.NumberColumn("Participating Fwd (ZAR)", format="R%,.0f", help="Protected at your floor with partial unlimited upside, R0 upfront."),
            "fec_vs_spot": st.column_config.NumberColumn("FEC Gain vs Spot", format="R%+,.0f", help="Positive = FEC beat the unhedged spot rate; Negative = opportunity cost."),
        },
    )

# --- TAB B: ORE COUNTERPARTY CREDIT LINES, CVA & XML EXPORT ---
with tab_ore:
    st.caption(
        f"Runs the ORE simulation engine on the live layered hedge book for **{st.session_state['data_label']}** "
        "across Standard Bank, RMB (CSA), and Nedbank. Exports genuine ORE XML files and syncs trades to SQLite."
    )
    o_col1, o_col2 = st.columns([1.2, 1.8])
    n_ore_paths = o_col1.select_slider("ORE Simulation Paths", options=[500, 1000, 2000, 5000], value=1000)

    xva_res = run_ore_xva_analysis(schedule, mkt, n_paths=n_ore_paths)

    with o_col2:
        b1, b2 = st.columns(2)
        if b1.button("Book Active Hedges to SQLite Blotter", icon=":material/save:", width="stretch"):
            n_saved = ledger_db.sync_trade_book(
                xva_res.trade_book, xva_res.trade_level_allocation, actor="Single-Page Workbench"
            )
            st.success(f"Booked {n_saved} OTC trades to `db/treasury_ledger.db`.")
        b2.download_button(
            "Download ORE XML Suite (ZIP)",
            data=zip_directory_bytes(xva_res.ore_xml_dir),
            file_name=f"ore_xml_bundle_{mkt.as_of}.zip",
            mime="application/zip",
            icon=":material/folder_zip:",
            width="stretch",
        )

    x1, x2, x3, x4 = st.columns(4)
    x1.metric("Active OTC Trades", f"{len(xva_res.trade_book)}")
    x2.metric("Portfolio CVA (Bank Risk)", f"R{xva_res.total_cva_zar:,.0f}")
    x3.metric("Portfolio FVA (Funding)", f"R{xva_res.total_fva_zar:,.0f}")
    x4.metric("Peak 95% PFE Exposure", _fmt_zar_short(xva_res.peak_portfolio_pfe95_zar))

    st.markdown("**Counterparty Bank Credit Line Utilization & XVA (ORE Netting Sets)**")
    st.dataframe(
        xva_res.netting_set_xva,
        width="stretch",
        hide_index=True,
        column_config={
            "netting_set_id": st.column_config.TextColumn("Netting Set", help="Legal ISDA agreement grouping trades with one bank."),
            "bank_name": st.column_config.TextColumn("SA Bank Counterparty"),
            "trades_count": st.column_config.NumberColumn("Trades", format="%d"),
            "csa_active": st.column_config.TextColumn("Collateral (CSA)", help="Whether cash collateral is exchanged when exposure passes a threshold."),
            "t0_npv_zar": st.column_config.NumberColumn("Today NPV (ZAR)", format="R%,.0f", help="Current mark-to-market value of all trades with this bank."),
            "peak_epe_zar": st.column_config.NumberColumn("Peak EPE (ZAR)", format="R%,.0f", help="Expected Positive Exposure: average amount the bank owes you in the future."),
            "peak_pfe_95_zar": st.column_config.NumberColumn("Peak 95% PFE", format="R%,.0f", help="Potential Future Exposure: worst-case (95%) future credit exposure against your bank line."),
            "credit_line_zar": st.column_config.NumberColumn("Bank Line Limit", format="R%,.0f", help="Approved FX derivative credit limit granted by this bank."),
            "line_utilization_pct": st.column_config.NumberColumn("Line Used %", format="%.1f%%", help="Peak 95% PFE divided by your approved bank credit line."),
            "cva_zar": st.column_config.NumberColumn("CVA (ZAR)", format="R%,.0f", help="Credit Valuation Adjustment: expected Rand loss if this bank defaults."),
            "dva_zar": st.column_config.NumberColumn("DVA (ZAR)", format="R%,.0f", help="Debit Valuation Adjustment: adjustment for your own company's default risk."),
            "fva_zar": st.column_config.NumberColumn("FVA (ZAR)", format="R%,.0f", help="Funding Valuation Adjustment: cost/benefit of funding uncollateralized derivatives."),
        },
    )

    with st.expander("View Pykhtin-Rosen Trade-Level CVA Allocation & Persistent SQLite Blotter"):
        st.dataframe(
            xva_res.trade_level_allocation,
            width="stretch",
            hide_index=True,
            column_config={
                "trade_id": st.column_config.TextColumn("Trade ID"),
                "trade_type": st.column_config.TextColumn("Type"),
                "bank_name": st.column_config.TextColumn("Bank"),
                "pair": st.column_config.TextColumn("Pair"),
                "maturity_date": st.column_config.DateColumn("Maturity"),
                "notional_fcy": st.column_config.NumberColumn("Notional (FCY)", format="%,.0f"),
                "t0_npv_zar": st.column_config.NumberColumn("Today NPV", format="R%,.0f"),
                "allocated_cva_zar": st.column_config.NumberColumn("Allocated CVA", format="R%,.2f", help="Exact slice of netting-set CVA allocated back to this single trade (Pykhtin-Rosen)."),
            },
        )
        blotter_df = ledger_db.get_blotter()
        if not blotter_df.empty:
            st.markdown(f"**SQLite Trade Blotter (`{len(blotter_df)}` persisted records)**")
            st.dataframe(blotter_df, width="stretch", hide_index=True)

# --- TAB C: IFRS 9 HEDGE ACCOUNTING & SARB EXCON COMPLIANCE ---
with tab_gov:
    st.markdown("**1. IFRS 9 Cash Flow Hedge Effectiveness & 2-Year P&L Impact Tester**")
    st.caption(
        "Shipment-level IFRS 9 sandbox anchored to the live USD/ZAR spot rate (80%–125% Dollar-Offset rule). "
        "Hover over the `?` icons in the table headers below for plain-English explanations."
    )

    g1, g2, g3, g4 = st.columns(4)
    ifrs_notional = g1.number_input("Hedged Shipment ($)", 1_000_000.0, 100_000_000.0, 10_000_000.0, 1_000_000.0, format="%.0f")
    ifrs_rep_spot = g2.number_input(
        "FY26 Year-End Spot (ZAR)",
        10.0,
        30.0,
        round(mkt.spot_rates["USD/ZAR"] * 0.94, 2),
        0.10,
        help="Exchange rate on 31 Dec FY26 (before delivery). Drives year-end mark-to-market.",
    )
    ifrs_deliv_spot = g3.number_input(
        "FY27 Delivery Spot (ZAR)",
        10.0,
        30.0,
        round(mkt.spot_rates["USD/ZAR"] * 0.90, 2),
        0.10,
        help="Exchange rate when goods are actually shipped and invoiced in FY27.",
    )
    ifrs_basis = g4.number_input(
        "Timing / Basis Mismatch (ZAR)",
        -10_000_000.0,
        10_000_000.0,
        150_000.0,
        100_000.0,
        format="%.0f",
        help="Value difference caused by date/basis mismatch between the hedge and the shipment. Push this high to trigger an IFRS 9 disqualification!",
    )

    fec_test_rate = round(mkt.spot_rates["USD/ZAR"] + 0.35, 2)
    ifrs_res = run_ifrs9_dollar_offset_test(
        notional_usd=ifrs_notional,
        hedge_rate=fec_test_rate,
        initial_spot=mkt.spot_rates["USD/ZAR"],
        reporting_spot=ifrs_rep_spot,
        basis_mismatch_zar=ifrs_basis,
    )

    if ifrs_res.is_effective:
        st.success(ifrs_res.designation_memo, icon=":material/check_circle:")
    else:
        st.error(ifrs_res.designation_memo, icon=":material/cancel:")

    pnl_df = simulate_pnl_with_vs_without_hedge_accounting(
        notional_usd=ifrs_notional,
        production_cost_zar=ifrs_notional * mkt.spot_rates["USD/ZAR"] * 0.80,
        fec_rate=fec_test_rate,
        ye_2026_spot=ifrs_rep_spot,
        delivery_2027_spot=ifrs_deliv_spot,
        ifrs9_res=ifrs_res,
    )

    st.dataframe(
        pnl_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Line Item (ZAR)": st.column_config.TextColumn("Line Item (ZAR)", width="medium", help="Income Statement lines plus the Balance Sheet OCI Hedge Reserve."),
            "Hedge Acct (FY26)": st.column_config.NumberColumn(
                "Hedge Acct (FY26)",
                format="R%,.0f",
                help="FY26 P&L WITH IFRS 9 Hedge Accounting. Stays R0 when 100% effective (gains/losses sit safely in Balance Sheet OCI). Shows a hit immediately if ineffective or DISQUALIFIED!",
            ),
            "Hedge Acct (FY27)": st.column_config.NumberColumn(
                "Hedge Acct (FY27)",
                format="R%,.0f",
                help="FY27 P&L WITH Hedge Accounting when goods ship. OCI recycles into Revenue so Operating Profit (EBIT) stays clean at your locked FEC rate.",
            ),
            "Hedge Acct (Total)": st.column_config.NumberColumn(
                "Hedge Acct (Total)",
                format="R%,.0f",
                help="Combined 2-year total WITH Hedge Accounting.",
            ),
            "No Hedge Acct (FY26)": st.column_config.NumberColumn(
                "No Hedge Acct (FY26)",
                format="R%,.0f",
                help="FY26 P&L WITHOUT Hedge Accounting. The bank hedge's mark-to-market gain/loss crashes directly into FY26 profit before shipment!",
            ),
            "No Hedge Acct (FY27)": st.column_config.NumberColumn(
                "No Hedge Acct (FY27)",
                format="R%,.0f",
                help="FY27 P&L WITHOUT Hedge Accounting. Revenue is booked at volatile delivery spot, distorting Operating Profit (EBIT).",
            ),
            "No Hedge Acct (Total)": st.column_config.NumberColumn(
                "No Hedge Acct (Total)",
                format="R%,.0f",
                help="Combined 2-year total WITHOUT Hedge Accounting (same final cash, messier Operating Profit).",
            ),
        },
    )

    st.divider()
    st.markdown("**2. Live SARB FinSurv (CEMAD) & Treasury Governance Guardrails**")
    st.caption("Updates live from the active portfolio. Where an uploaded workbook lacks EBITDA, the Board EBITDA check displays N/A rather than evaluating against demo data.")

    max_util = float(xva_res.netting_set_xva["line_utilization_pct"].max())
    blotter_count = len(ledger_db.get_blotter())
    excon_df = pd.DataFrame(
        evaluate_sarb_excon_compliance(
            hedge_schedule=schedule,
            max_credit_util_pct=max_util,
            var_breach=var_hedged.breaches_capacity if ebitda_available else False,
            var_to_ebitda_pct=var_hedged.var_to_ebitda_pct if ebitda_available else 0.0,
            ebitda_limit_pct=ebitda_limit_pct * 100.0,
            ifrs9_res=ifrs_res,
            firm_share_pct=firm_share_pct,
            blotter_count=blotter_count,
        )
    )
    if not ebitda_available:
        ebitda_mask = excon_df["Control"].astype(str).str.contains("EBITDA", case=False, na=False)
        excon_df.loc[ebitda_mask, "Observed"] = "N/A (EBITDA not in workbook)"
        excon_df.loc[ebitda_mask, "Status"] = "N/A"

    st.dataframe(
        excon_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Control": st.column_config.TextColumn("Control", width="medium", help="SARB regulatory rule or internal board policy guardrail."),
            "Rule": st.column_config.TextColumn("Rule", width="large", help="Exact threshold required to pass."),
            "Observed": st.column_config.TextColumn("Observed", width="medium", help="Live value calculated right now from your active portfolio & scenarios."),
            "Status": st.column_config.TextColumn("Status", width="small", help="Live verdict: PASS, REVIEW, BREACH, or N/A when input data is not supplied."),
        },
    )
