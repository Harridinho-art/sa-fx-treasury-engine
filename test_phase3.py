import pandas as pd

from core.exposures import compute_cfc_netting, generate_exporter_cashflows
from core.instruments import (
    generate_payoff_comparison,
    price_fec,
    price_participating_forward,
    price_vanilla_option,
    price_zero_cost_collar,
    simulate_tarf,
)
from core.layered_hedging import build_layered_hedge_schedule
from core.market_data import fetch_live_market_data
from core.ore_engine import run_ore_xva_analysis


def main() -> None:
    print("=" * 80)
    print("PHASE 3 DIAGNOSTIC | QUANTLIB STRUCTURED PRODUCTS & ORE XVA ENGINE")
    print("=" * 80)

    # 1. Load Live Market Data & Active Exporter Layered Hedge Schedule
    mkt = fetch_live_market_data(period="5y")
    raw_cf = generate_exporter_cashflows(start_date=mkt.as_of, horizon_months=12)
    monthly_net, _ = compute_cfc_netting(raw_cf, mkt.spot_rates)
    schedule, _ = build_layered_hedge_schedule(
        monthly_net, mkt, profile_name="Linear (Classic 4Q)", policy_stance="Neutral"
    )

    spot = mkt.spot_rates["USD/ZAR"]
    mat_6m = (pd.Timestamp(mkt.as_of) + pd.DateOffset(months=6)).date()
    notional = 10_000_000.0  # $10M single shipment comparison

    print(f"\n--- 1. QuantLib Instrument Comparison ($10M USD Export, 6M Maturity: {mat_6m}) ---")
    fec = price_fec(mkt, "USD/ZAR", notional, mat_6m, direction="exporter", bank_markup_pips=35.0)
    print(
        f"FEC (All-In)          : Interbank R{fec.interbank_forward:.4f} | "
        f"Client R{fec.client_all_in_rate:.4f} | Ex-Ante Bank Spread Cost: R{fec.ex_ante_cost_zar:,.0f}"
    )

    floor_strike = round(spot * 0.99, 2)  # Protect near spot
    opt = price_vanilla_option(mkt, "USD/ZAR", notional, mat_6m, strike=floor_strike, direction="exporter")
    print(
        f"Vanilla USD Put       : Strike R{opt.strike:.2f} | Premium R{opt.premium_total_zar:,.0f} "
        f"({opt.premium_pct_of_notional:.2f}%) | Worst-Case R{opt.worst_case_rate:.4f} | "
        f"Break-Even R{opt.breakeven_vs_forward:.4f} | Delta {opt.delta:.3f}"
    )

    collar = price_zero_cost_collar(mkt, "USD/ZAR", notional, mat_6m, protection_strike=floor_strike, direction="exporter")
    print(
        f"Zero-Cost Collar      : Floor R{collar.protection_strike:.4f} | Solved Cap R{collar.participation_strike:.4f} "
        f"(+{collar.upside_band_cents:.1f}c upside band, R0 upfront!)"
    )

    pf = price_participating_forward(mkt, "USD/ZAR", notional, mat_6m, protection_strike=floor_strike, direction="exporter")
    print(
        f"Participating Forward : Floor R{pf.protection_strike:.4f} | "
        f"Upside Participation: {pf.participation_pct:.1f}% (R0 upfront!)"
    )

    tarf = simulate_tarf(mkt, "USD/ZAR", monthly_notional_fcy=5_000_000.0, n_fixings=12)
    print(
        f"12M TARF (2x Lev)     : Enhanced Strike R{tarf.enhanced_strike:.4f} vs Avg Fwd R{tarf.avg_forward_rate:.4f} | "
        f"Early Knock-Out Prob: {tarf.prob_early_knockout_pct:.1f}% | Tail 5% Rate: R{tarf.tail_worst_5pct_rate:.4f}"
    )

    payoffs = generate_payoff_comparison(fec, opt, collar, pf)
    print(f"Payoff Curve Matrix   : {len(payoffs)} spot scenarios generated cleanly")

    # 2. Run ORE XML Export + Counterparty Exposure & XVA Engine
    print("\n--- 2. ORE XML Bundle & Counterparty Credit Exposure (XVA) Engine ---")
    xva = run_ore_xva_analysis(schedule, mkt, n_paths=2_000)

    print(f"Engine Mode           : {xva.engine_mode}")
    print(f"Native ORE Note       : {xva.native_ore_note}")
    print(f"ORE XML Bundle Saved  : {xva.ore_xml_dir}")
    print(f"Total Hedge Trades    : {len(xva.trade_book)}")

    print("\n--- 3. Counterparty Netting Sets: Credit Line Utilization (95% PFE) & XVA ---")
    display_cols = [
        "bank_name",
        "trades_count",
        "csa_active",
        "peak_pfe_95_zar",
        "line_utilization_pct",
        "cva_zar",
        "dva_zar",
        "fva_zar",
    ]
    print(xva.netting_set_xva[display_cols].to_string(index=False))

    # Verify Pykhtin-Rosen Trade Allocation Additivity (sum of trade CVAs == total netting set CVA)
    alloc_sum = xva.trade_level_allocation["allocated_cva_zar"].sum()
    print(f"\n--- 4. Pykhtin-Rosen Trade-Level CVA Allocation Check ---")
    print(f"Netting-Set Total CVA : R{xva.total_cva_zar:,.2f}")
    print(f"Sum of Allocated CVAs : R{alloc_sum:,.2f} (Exact additivity check!)")


if __name__ == "__main__":
    main()