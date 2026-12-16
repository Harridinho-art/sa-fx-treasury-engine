from core.exposures import CorporateProfile, compute_cfc_netting, generate_exporter_cashflows
from core.layered_hedging import backtest_layered_vs_spot, build_layered_hedge_schedule
from core.market_data import fetch_live_market_data
from core.risk_metrics import compute_monte_carlo_cfar, compute_portfolio_var


def main() -> None:
    print("=" * 78)
    print("PHASE 2 DIAGNOSTIC | VAR, MONTE CARLO CFaR & LAYERED HEDGING STUDIO")
    print("=" * 78)

    # 1. Load Phase 1 Market Data & SA Commodity Exporter Netted Exposures
    mkt = fetch_live_market_data(period="5y")
    profile = CorporateProfile()
    raw_cf = generate_exporter_cashflows(start_date=mkt.as_of, horizon_months=12)
    monthly_net, _ = compute_cfc_netting(raw_cf, mkt.spot_rates)

    print(f"Market Data Source : {mkt.data_source} | USD/ZAR Spot: R{mkt.spot_rates['USD/ZAR']:.4f}")

    # 2. Portfolio 10-Day VaR (99% Confidence)
    var_res = compute_portfolio_var(monthly_net, mkt, profile, confidence=0.99, horizon_days=10)
    print("\n--- 1. 10-Day Value-at-Risk (99% Confidence) vs. EBITDA Capacity ---")
    print(f"Historical VaR (10d, 99%)      : R{var_res.historical_var_zar:,.0f}")
    print(f"Parametric VaR (10d, 99%)      : R{var_res.parametric_var_zar:,.0f}")
    print(f"Diversification Benefit        : R{var_res.diversification_benefit_zar:,.0f}")
    print(f"VaR / Projected EBITDA         : {var_res.var_to_ebitda_pct:.2f}% (Limit: {profile.risk_bearing_capacity_pct*100:.1f}%)")
    print(f"Policy Limit Status            : {'BREACH - HEDGE REQUIRED' if var_res.breaches_capacity else 'WITHIN LIMIT'}")

    # 3. Build TreasuryONE Layered Hedge Schedule & SA Forward Points Carry
    schedule, carry = build_layered_hedge_schedule(
        monthly_net,
        mkt,
        profile_name="Linear (Classic 4Q)",
        policy_stance="Neutral",
        firm_min_cover=0.90,
    )
    print("\n--- 2. SA Layered Hedge Schedule (First 6 Months USD) ---")
    usd_sched = schedule[schedule["currency"] == "USD"][
        ["period", "quarter", "effective_hedge_ratio_pct", "hedged_fcy", "spot_rate", "forward_rate", "forward_carry_zar"]
    ].head(6)
    print(usd_sched.to_string(index=False))

    print("\n--- 3. SA Forward Points Carry Impact (ZARONIA vs SOFR/ESTR) ---")
    print(f"Total USD Hedged               : ${carry.total_usd_hedged:,.0f}")
    print(f"USD Exporter Carry Tailwind    : +R{carry.usd_carry_tailwind_zar:,.0f} (+{carry.weighted_avg_usd_points_cents:.1f} cents avg)")
    print(f"EUR CapEx Import Carry Cost    : R{carry.eur_carry_cost_zar:,.0f}")
    print(f"Net Portfolio Carry Benefit    : +R{carry.net_portfolio_carry_zar:,.0f}")

    # 4. 10,000-Path Monte Carlo Cash Flow at Risk (Unhedged vs. Layered Hedge)
    cfar = compute_monte_carlo_cfar(
        monthly_net,
        mkt,
        profile,
        hedge_schedule=schedule,
        confidence=0.95,
        n_simulations=10_000,
    )
    print("\n--- 4. 12-Month Monte Carlo CFaR (10,000 Paths, 95% Confidence) ---")
    print(f"Unhedged CFaR                  : R{cfar.unhedged_cfar_zar:,.0f} ({cfar.unhedged_cfar_to_ebitda_pct:.1f}% of EBITDA)")
    print(f"Layered-Hedge CFaR             : R{cfar.hedged_cfar_zar:,.0f} ({cfar.hedged_cfar_to_ebitda_pct:.1f}% of EBITDA)")
    print(f"Cash Flow Risk Eliminated      : R{cfar.risk_reduction_zar:,.0f} (-{cfar.risk_reduction_pct:.1f}%)")

    # 5. Historical 8-Quarter Cliff-Effect Backtest (USD/ZAR)
    bt_df, bt_stats = backtest_layered_vs_spot(mkt, pair="USD/ZAR", n_quarters=8)
    print("\n--- 5. 8-Quarter Historical Backtest (Layered Hedge vs. Spot Cliff Effect) ---")
    print(bt_df.to_string(index=False))
    print(
        f"\nQoQ Rate Volatility Reduction  : {bt_stats['rate_volatility_reduction_pct']:.1f}% "
        f"(Max Spot Jump: R{bt_stats['max_spot_cliff_jump_zar']:.2f} vs. Layered: R{bt_stats['max_layered_jump_zar']:.2f})"
    )


if __name__ == "__main__":
    main()