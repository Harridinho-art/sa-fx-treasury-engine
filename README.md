# SA Corporate FX Hedging & ORE Risk Workbench

An enterprise-grade South African Corporate Treasury FX hedging, pricing, and counterparty credit risk (XVA) workbench built in Python with **QuantLib**, **Open Source Risk Engine (ORE)**, **FastAPI**, **SQLite**, and **Streamlit**.

Designed around a South African commodity exporter (*Highveld Bulk Resources*) to solve real-world Rand volatility, Customer Foreign Currency (CFC) natural hedging, layered hedging execution, bank credit line management, and IFRS 9 / SARB FinSurv compliance.

## Core Capabilities

1. **Live FX Market & Volatility Engine (`yfinance` + QuantLib)**
   - Pulls live and 5-year historical `USD/ZAR`, `EUR/ZAR`, and `GBP/ZAR` spot rates and realized volatility.
   - Bootstraps **ZARONIA**, **SOFR**, **€STR**, and **SONIA** zero curves in QuantLib for exact Covered Interest Parity (CIP) forward pricing and South African forward points carry.

2. **Real Cash Flow Ingestion & Multi-Currency CFC Netting**
   - Upload any corporate FX cash flow file (`.csv` / `.xlsx`) or edit/add/delete rows live in the workbench.
   - Automatically nets foreign currency inflows against outflows across `USD`, `EUR`, and `GBP` inside **Customer Foreign Currency (CFC)** accounts before hedging.

3. **Custom Layered Hedging & Execution Schedule**
   - Full control over Q1–Q4 hedge ratios, firm-commitment minimum cover, FEC vs. Option mix, and bank execution spreads (pips).
   - Quantifies net South African forward points carry and exports a ready-to-execute CSV schedule.

4. **QuantLib Deal Scenario Tester**
   - Prices **FECs**, **Vanilla FX Options**, **Zero-Cost Collars (Risk Reversals)**, **Zero-Cost Participating Forwards**, and **Target Redemption Forwards (TARFs)** with exact Rand cash payout matrices across custom maturity spot rates.

5. **ORE Counterparty Credit Risk (XVA) & XML Export**
   - Generates genuine **ORE XML** configurations (`ore.xml`, `portfolio.xml`, `market.txt`, `simulation.xml`, `netting.xml`) across South African Authorised Dealers (Standard Bank, RMB with CSA, Nedbank).
   - Computes 3D Monte Carlo NPV Cubes, **EPE / 95% PFE** bank credit line utilization, **CVA / DVA / FVA**, and **Pykhtin-Rosen** trade-level CVA allocation.

6. **IFRS 9 Hedge Accounting, SARB FinSurv Guardrails & SQLite Blotter**
   - Live IFRS 9 Dollar-Offset effectiveness testing (80%–125% corridor) linked directly to a 2-year P&L and Balance Sheet OCI Reserve comparison.
   - Real-time SARB FinSurv (CEMAD) & board policy guardrails (`PASS` / `REVIEW` / `BREACH`) backed by a persistent **SQLite** trade blotter and audit trail.

## Quick Start

### Option 1: Local Python Environment
```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Launch the Dark FX Workbench
streamlit run app/Home.py

# (Optional) Launch the FastAPI Swagger Docs in a second terminal
uvicorn api.main:app --reload> **Live Interactive Workbench:** [Launch SA FX Hedging & ORE Workbench](https://YOUR-LIVE-APP-URL.streamlit.app)  
> *Hosted live on Streamlit Community Cloud — upload your own CSV/Excel cash flows or test the pre-loaded SA exporter dataset directly in your browser.*