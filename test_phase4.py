from api.main import HedgeRunRequest, health_check, run_full_treasury_suite
from core.ifrs9_governance import (
    run_ifrs9_dollar_offset_test,
    simulate_pnl_with_vs_without_hedge_accounting,
)
from db.ledger import TreasuryLedger


def main() -> None:
    print("=" * 80)
    print("PHASE 4 DIAGNOSTIC | IFRS 9, SARB EXCON, SQLITE BLOTTER & FASTAPI LAYER")
    print("=" * 80)

    # 1. IFRS 9 Dollar-Offset & P&L Volatility Impact
    ifrs9 = run_ifrs9_dollar_offset_test()
    print("\n--- 1. IFRS 9 Cash Flow Hedge Effectiveness Test ---")
    print(ifrs9.designation_memo)
    print(
        f"OCI Deferred (Effective): R{ifrs9.effective_portion_oci_zar:,.0f} | "
        f"P&L Ineffectiveness: R{ifrs9.ineffective_portion_pnl_zar:,.0f}"
    )

    print("\n--- 2. P&L Comparison: With vs. Without IFRS 9 Hedge Accounting (ZAR) ---")
    pnl_df = simulate_pnl_with_vs_without_hedge_accounting()
    print(pnl_df.to_string(index=False))

    # 2. Test FastAPI Enterprise Endpoint + SQLite Trade Blotter Sync
    print("\n--- 3. FastAPI Enterprise Suite Execution & SQLite Audit Trail ---")
    print("Health Check :", health_check())
    res = run_full_treasury_suite(HedgeRunRequest())
    print(f"Company      : {res['company']}")
    print(f"CFaR Cut     : -{res['cfar_reduction_pct']}% | Net Carry: +R{res['net_forward_carry_zar']:,.0f}")
    print(f"ORE CVA      : R{res['ore_total_cva_zar']:,.2f} | IFRS 9 Qualified: {res['ifrs9_effective']}")

    ledger = TreasuryLedger()
    blotter = ledger.get_blotter()
    audit = ledger.get_audit_log(limit=3)
    print(f"\nSQLite Blotter Rows Persisted : {len(blotter)} trades -> db/treasury_ledger.db")
    print("\nLatest Audit Log Entries:")
    print(audit.to_string(index=False))


if __name__ == "__main__":
    main()