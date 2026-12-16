import ORE
import QuantLib as ql

from core.exposures import CorporateProfile, compute_cfc_netting, generate_exporter_cashflows
from core.market_data import fetch_live_market_data


def main() -> None:
    print("=" * 72)
    print("PHASE 1 DIAGNOSTIC | SA CORPORATE FX TREASURY ENGINE")
    print("=" * 72)
    print(f"QuantLib loaded : v{ql.__version__}")
    print(f"ORE module      : {ORE.__name__} (C++ SWIG bindings active)")

    # 1. Fetch Live Market Data + Build QuantLib ZARONIA Curves
    mkt = fetch_live_market_data(period="5y")
    print(f"\nMarket Data Source : {mkt.data_source} (As of {mkt.as_of})")
    print("Live Spot Rates    :", mkt.spot_rates)
    print("1Y Realized Vol    :", mkt.realized_volatility(252))

    print("\n--- QuantLib CIP Forward Curve (USD/ZAR | ZARONIA vs SOFR) ---")
    print(mkt.forward_curve_table("USD/ZAR").to_string(index=False))

    # 2. Load SA Commodity Exporter Persona & Run CFC Natural Netting
    profile = CorporateProfile()
    raw_cf = generate_exporter_cashflows(start_date=mkt.as_of, horizon_months=12)
    monthly_net, ccy_map = compute_cfc_netting(raw_cf, mkt.spot_rates)

    print(f"\n--- Corporate Persona: {profile.company_name} ---")
    print(
        f"Projected EBITDA: R{profile.projected_ebitda_zar:,.0f} | "
        f"Risk-Bearing Capacity (5%): R{profile.max_acceptable_risk_zar:,.0f}"
    )

    print("\n--- Consolidated Currency Map & CFC Account Netting ---")
    print(ccy_map.to_string(index=False))

    print("\n--- First 6 Months Net USD Exposure (Firm vs Forecast) ---")
    usd_view = monthly_net[monthly_net["currency"] == "USD"][
        ["period", "gross_inflow_fcy", "gross_outflow_fcy", "cfc_natural_hedge_fcy", "net_exposure_fcy", "firm_net_fcy", "forecast_net_fcy"]
    ].head(6)
    print(usd_view.to_string(index=False))


if __name__ == "__main__":
    main()