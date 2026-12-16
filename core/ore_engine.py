"""
core/ore_engine.py
Open Source Risk Engine (ORE) XML Builder, Native C++ Runner, and Portfolio XVA Engine.
Implements Peter Caspers' ORE Architecture (Slides 7-26, 56-61):
  1. Converts active SA Exporter layered hedges into Counterparty Netting Sets
     (Standard Bank, RMB, Nedbank) with realistic bank credit spreads & CSA terms
  2. Exports a complete, inspectable ORE XML Suite (`ore.xml`, `portfolio.xml`,
     `market.txt`, `todaysmarket.xml`, `curveconfig.xml`, `simulation.xml`, `netting.xml`)
  3. Attempts native C++ execution via `ORE.Parameters` & `ORE.OREApp`
  4. Computes 3D Monte Carlo NPV Cube, EPE(t), ENE(t), 95% PFE(t), CSA Collateral
     (Threshold / MTA / MPOR), Unilateral CVA, DVA, FVA (FCA - FBA), and
     Pykhtin-Rosen Marginal Trade-Level CVA Allocation
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

try:
    import ORE
    HAS_ORE = True
except ImportError:
    HAS_ORE = False

from core.market_data import MarketSnapshot


@dataclass
class CounterpartyConfig:
    """SA Bank counterparty credit & CSA collateral agreement parameters."""

    counterparty_id: str
    bank_name: str
    netting_set_id: str
    credit_spread_bps: float       # Bank CDS / credit spread
    lgd: float                     # Loss Given Default (e.g. 0.60)
    credit_line_limit_zar: float   # Approved FX derivative PFE credit facility
    csa_active: bool = False
    csa_threshold_zar: float = 0.0
    csa_mta_zar: float = 0.0
    mpor_steps: int = 1            # Margin Period of Risk lag (in simulation steps)


# Default South African banking panel for Highveld Bulk Resources
DEFAULT_SA_BANKS: List[CounterpartyConfig] = [
    CounterpartyConfig(
        counterparty_id="STANDARD_BANK",
        bank_name="Standard Bank CIB",
        netting_set_id="NS_STANDARD_BANK",
        credit_spread_bps=140.0,
        lgd=0.60,
        credit_line_limit_zar=160_000_000.0,
        csa_active=False,
    ),
    CounterpartyConfig(
        counterparty_id="RMB",
        bank_name="Rand Merchant Bank (RMB)",
        netting_set_id="NS_RMB_CSA",
        credit_spread_bps=135.0,
        lgd=0.60,
        credit_line_limit_zar=120_000_000.0,
        csa_active=True,
        csa_threshold_zar=25_000_000.0,   # R25m CSA threshold
        csa_mta_zar=2_500_000.0,          # R2.5m Minimum Transfer Amount
        mpor_steps=1,
    ),
    CounterpartyConfig(
        counterparty_id="NEDBANK",
        bank_name="Nedbank CIB",
        netting_set_id="NS_NEDBANK",
        credit_spread_bps=155.0,
        lgd=0.60,
        credit_line_limit_zar=140_000_000.0,
        csa_active=False,
    ),
]


@dataclass
class OREXVAResult:
    """Complete output from the ORE XML & Portfolio XVA Simulation."""

    engine_mode: str
    ore_xml_dir: str
    native_ore_attempted: bool
    native_ore_note: str
    trade_book: pd.DataFrame
    netting_set_xva: pd.DataFrame
    exposure_profiles: pd.DataFrame
    trade_level_allocation: pd.DataFrame
    total_portfolio_npv_zar: float
    total_cva_zar: float
    total_dva_zar: float
    total_fva_zar: float
    peak_portfolio_pfe95_zar: float


def build_ore_trade_book(
    hedge_schedule: pd.DataFrame,
    mkt: MarketSnapshot,
    banks: List[CounterpartyConfig] | None = None,
) -> pd.DataFrame:
    """
    Converts the active layered hedge schedule into an executable OTC trade blotter
    split round-robin across SA bank counterparties (FECs + Protective FX Options).
    """
    if banks is None:
        banks = DEFAULT_SA_BANKS

    trades = []
    idx = 0

    for _, row in hedge_schedule.iterrows():
        pair = row["pair"]
        ccy = row["currency"]
        mat_date = row["value_date"]
        fwd_rate = float(row["forward_rate"])
        spot_rate = float(row["spot_rate"])

        fec_notional = float(row["fec_notional_fcy"])
        opt_notional = float(row["option_notional_fcy"])

        # 1. Add FxForward trade
        if abs(fec_notional) > 10_000:
            bank = banks[idx % len(banks)]
            idx += 1
            trades.append({
                "trade_id": f"FEC_{ccy}_{row['period'].replace('-', '')}",
                "trade_type": "FxForward",
                "counterparty_id": bank.counterparty_id,
                "bank_name": bank.bank_name,
                "netting_set_id": bank.netting_set_id,
                "currency": ccy,
                "pair": pair,
                "maturity_date": mat_date,
                "month_num": int(row["month_num"]),
                "notional_fcy": round(fec_notional, 2),
                "strike_or_rate": round(fwd_rate, 4),
                "option_type": "N/A",
            })

        # 2. Add protective FxOption trade (Exporter: Long Put at spot; Importer: Long Call at fwd)
        if abs(opt_notional) > 10_000:
            bank = banks[idx % len(banks)]
            idx += 1
            is_exporter = opt_notional > 0
            strike = round(spot_rate * 0.99 if is_exporter else fwd_rate * 1.01, 4)
            trades.append({
                "trade_id": f"OPT_{ccy}_{row['period'].replace('-', '')}",
                "trade_type": "FxOption",
                "counterparty_id": bank.counterparty_id,
                "bank_name": bank.bank_name,
                "netting_set_id": bank.netting_set_id,
                "currency": ccy,
                "pair": pair,
                "maturity_date": mat_date,
                "month_num": int(row["month_num"]),
                "notional_fcy": round(opt_notional, 2),
                "strike_or_rate": strike,
                "option_type": "Put" if is_exporter else "Call",
            })

    return pd.DataFrame(trades)


def export_ore_xml_bundle(
    trade_book: pd.DataFrame,
    mkt: MarketSnapshot,
    banks: List[CounterpartyConfig],
    output_dir: Path,
    n_samples: int = 500,
) -> Path:
    """
    Writes a complete, inspectable Open Source Risk Engine (ORE) XML configuration
    directory (`ore.xml`, `portfolio.xml`, `market.txt`, `todaysmarket.xml`,
    `curveconfig.xml`, `conventions.xml`, `pricingengine.xml`, `simulation.xml`,
    `netting.xml`).
    """
    input_dir = output_dir / "Input"
    out_reports_dir = output_dir / "Output"
    input_dir.mkdir(parents=True, exist_ok=True)
    out_reports_dir.mkdir(parents=True, exist_ok=True)

    asof_str = mkt.as_of.strftime("%Y-%m-%d")
    asof_compact = mkt.as_of.strftime("%Y%m%d")

    # 1. portfolio.xml
    trade_xml_blocks = []
    for _, tr in trade_book.iterrows():
        mat_str = tr["maturity_date"].strftime("%Y-%m-%d")
        fcy = tr["currency"]
        amt_fcy = abs(float(tr["notional_fcy"]))
        amt_zar = round(amt_fcy * float(tr["strike_or_rate"]), 2)
        is_exporter = float(tr["notional_fcy"]) > 0

        if is_exporter:
            bought_ccy, bought_amt = "ZAR", amt_zar
            sold_ccy, sold_amt = fcy, amt_fcy
        else:
            bought_ccy, bought_amt = fcy, amt_fcy
            sold_ccy, sold_amt = "ZAR", amt_zar

        if tr["trade_type"] == "FxForward":
            trade_xml_blocks.append(f"""  <Trade id="{tr['trade_id']}">
    <TradeType>FxForward</TradeType>
    <Envelope>
      <CounterParty>{tr['counterparty_id']}</CounterParty>
      <NettingSetId>{tr['netting_set_id']}</NettingSetId>
      <AdditionalFields/>
    </Envelope>
    <FxForwardData>
      <ValueDate>{mat_str}</ValueDate>
      <BoughtCurrency>{bought_ccy}</BoughtCurrency>
      <BoughtAmount>{bought_amt:.2f}</BoughtAmount>
      <SoldCurrency>{sold_ccy}</SoldCurrency>
      <SoldAmount>{sold_amt:.2f}</SoldAmount>
    </FxForwardData>
  </Trade>""")
        else:
            trade_xml_blocks.append(f"""  <Trade id="{tr['trade_id']}">
    <TradeType>FxOption</TradeType>
    <Envelope>
      <CounterParty>{tr['counterparty_id']}</CounterParty>
      <NettingSetId>{tr['netting_set_id']}</NettingSetId>
      <AdditionalFields/>
    </Envelope>
    <FxOptionData>
      <OptionData>
        <LongShort>Long</LongShort>
        <OptionType>Call</OptionType>
        <Style>European</Style>
        <Settlement>Cash</Settlement>
        <ExerciseDates>
          <ExerciseDate>{mat_str}</ExerciseDate>
        </ExerciseDates>
      </OptionData>
      <BoughtCurrency>{bought_ccy}</BoughtCurrency>
      <BoughtAmount>{bought_amt:.2f}</BoughtAmount>
      <SoldCurrency>{sold_ccy}</SoldCurrency>
      <SoldAmount>{sold_amt:.2f}</SoldAmount>
    </FxOptionData>
  </Trade>""")

    portfolio_xml = "<Portfolio>\n" + "\n".join(trade_xml_blocks) + "\n</Portfolio>\n"
    (input_dir / "portfolio.xml").write_text(portfolio_xml, encoding="utf-8")

    # 2. market.txt (Spot FX, Zero Curves, FX Vols, Counterparty Hazard & Recovery Rates)
    mkt_lines = [
        f"{asof_compact} FX/RATE/USD/ZAR {mkt.spot_rates['USD/ZAR']:.4f}",
        f"{asof_compact} FX/RATE/EUR/ZAR {mkt.spot_rates['EUR/ZAR']:.4f}",
        f"{asof_compact} FX/RATE/GBP/ZAR {mkt.spot_rates['GBP/ZAR']:.4f}",
        f"{asof_compact} FX_OPTION/RATE_LNVOL/USD/ZAR/1Y/ATM {mkt.implied_vols['USD/ZAR']:.4f}",
        f"{asof_compact} FX_OPTION/RATE_LNVOL/EUR/ZAR/1Y/ATM {mkt.implied_vols['EUR/ZAR']:.4f}",
    ]
    tenor_labels = {1: "1M", 3: "3M", 6: "6M", 12: "1Y", 24: "2Y"}
    for ccy in ("ZAR", "USD", "EUR"):
        for m_int, label in tenor_labels.items():
            rate = mkt.curves[ccy][m_int]
            mkt_lines.append(f"{asof_compact} ZERO/RATE/{ccy}/{ccy}1D/A365/{label} {rate:.6f}")

    for b in banks:
        hazard = (b.credit_spread_bps / 10_000.0) / b.lgd
        recovery = 1.0 - b.lgd
        mkt_lines.append(f"{asof_compact} HAZARD_RATE/RATE/{b.counterparty_id}/SR/ZAR/1Y {hazard:.6f}")
        mkt_lines.append(f"{asof_compact} RECOVERY_RATE/RATE/{b.counterparty_id}/SR/ZAR {recovery:.4f}")

    (input_dir / "market.txt").write_text("\n".join(mkt_lines) + "\n", encoding="utf-8")
    (input_dir / "fixings.txt").write_text("", encoding="utf-8")

    # 3. netting.xml (CSA collateral agreements per bank netting set)
    ns_blocks = []
    for b in banks:
        ns_blocks.append(f"""  <NettingSet>
    <NettingSetId>{b.netting_set_id}</NettingSetId>
    <Counterparty>{b.counterparty_id}</Counterparty>
    <ActiveCSAFlag>{str(b.csa_active).lower()}</ActiveCSAFlag>
    <CSADetails>
      <Bilateral>Bilateral</Bilateral>
      <CSACurrency>ZAR</CSACurrency>
      <ThresholdPay>{b.csa_threshold_zar:.0f}</ThresholdPay>
      <ThresholdReceive>{b.csa_threshold_zar:.0f}</ThresholdReceive>
      <MinimumTransferAmountPay>{b.csa_mta_zar:.0f}</MinimumTransferAmountPay>
      <MinimumTransferAmountReceive>{b.csa_mta_zar:.0f}</MinimumTransferAmountReceive>
      <MarginPeriodOfRisk>2W</MarginPeriodOfRisk>
    </CSADetails>
  </NettingSet>""")
    netting_xml = "<NettingSetDefinitions>\n" + "\n".join(ns_blocks) + "\n</NettingSetDefinitions>\n"
    (input_dir / "netting.xml").write_text(netting_xml, encoding="utf-8")

    # 4. pricingengine.xml
    pricing_xml = """<PricingEngines>
  <Product type="FxForward">
    <Model>DiscountedCashflows</Model>
    <ModelParameters/>
    <Engine>DiscountingFxForwardEngine</Engine>
    <EngineParameters/>
  </Product>
  <Product type="FxOption">
    <Model>GarmanKohlhagen</Model>
    <ModelParameters/>
    <Engine>AnalyticEuropeanEngine</Engine>
    <EngineParameters/>
  </Product>
</PricingEngines>
"""
    (input_dir / "pricingengine.xml").write_text(pricing_xml, encoding="utf-8")

    # 5. curveconfig.xml & todaysmarket.xml (Zero-rate curves anchored on ZARONIA / SOFR / ESTR)
    curveconfig_xml = """<CurveConfiguration>
  <YieldCurves>
    <YieldCurve>
      <CurveId>ZAR-ZARONIA</CurveId>
      <CurveDescription>ZAR ZARONIA Discount Curve</CurveDescription>
      <Currency>ZAR</Currency>
      <DiscountCurve>ZAR-ZARONIA</DiscountCurve>
      <Segments>
        <Direct>
          <Type>Zero</Type>
          <Quotes>
            <Quote>ZERO/RATE/ZAR/ZAR1D/A365/1M</Quote>
            <Quote>ZERO/RATE/ZAR/ZAR1D/A365/3M</Quote>
            <Quote>ZERO/RATE/ZAR/ZAR1D/A365/6M</Quote>
            <Quote>ZERO/RATE/ZAR/ZAR1D/A365/1Y</Quote>
            <Quote>ZERO/RATE/ZAR/ZAR1D/A365/2Y</Quote>
          </Quotes>
          <Conventions>ZAR-ZERO-CONVENTIONS</Conventions>
        </Direct>
      </Segments>
    </YieldCurve>
    <YieldCurve>
      <CurveId>USD-SOFR</CurveId>
      <CurveDescription>USD SOFR Discount Curve</CurveDescription>
      <Currency>USD</Currency>
      <DiscountCurve>USD-SOFR</DiscountCurve>
      <Segments>
        <Direct>
          <Type>Zero</Type>
          <Quotes>
            <Quote>ZERO/RATE/USD/USD1D/A365/1M</Quote>
            <Quote>ZERO/RATE/USD/USD1D/A365/3M</Quote>
            <Quote>ZERO/RATE/USD/USD1D/A365/6M</Quote>
            <Quote>ZERO/RATE/USD/USD1D/A365/1Y</Quote>
            <Quote>ZERO/RATE/USD/USD1D/A365/2Y</Quote>
          </Quotes>
          <Conventions>USD-ZERO-CONVENTIONS</Conventions>
        </Direct>
      </Segments>
    </YieldCurve>
    <YieldCurve>
      <CurveId>EUR-ESTR</CurveId>
      <CurveDescription>EUR ESTR Discount Curve</CurveDescription>
      <Currency>EUR</Currency>
      <DiscountCurve>EUR-ESTR</DiscountCurve>
      <Segments>
        <Direct>
          <Type>Zero</Type>
          <Quotes>
            <Quote>ZERO/RATE/EUR/EUR1D/A365/1M</Quote>
            <Quote>ZERO/RATE/EUR/EUR1D/A365/3M</Quote>
            <Quote>ZERO/RATE/EUR/EUR1D/A365/6M</Quote>
            <Quote>ZERO/RATE/EUR/EUR1D/A365/1Y</Quote>
            <Quote>ZERO/RATE/EUR/EUR1D/A365/2Y</Quote>
          </Quotes>
          <Conventions>EUR-ZERO-CONVENTIONS</Conventions>
        </Direct>
      </Segments>
    </YieldCurve>
  </YieldCurves>
  <FXVolatilities>
    <FXVolatility>
      <CurveId>USDZAR</CurveId>
      <CurveDescription>USD/ZAR ATM Vol</CurveDescription>
      <Dimension>ATM</Dimension>
      <Expiries>1Y</Expiries>
      <FXSpotID>FX/USD/ZAR</FXSpotID>
    </FXVolatility>
    <FXVolatility>
      <CurveId>EURZAR</CurveId>
      <CurveDescription>EUR/ZAR ATM Vol</CurveDescription>
      <Dimension>ATM</Dimension>
      <Expiries>1Y</Expiries>
      <FXSpotID>FX/EUR/ZAR</FXSpotID>
    </FXVolatility>
  </FXVolatilities>
</CurveConfiguration>
"""
    (input_dir / "curveconfig.xml").write_text(curveconfig_xml, encoding="utf-8")

    conventions_xml = """<Conventions>
  <Zero>
    <Id>ZAR-ZERO-CONVENTIONS</Id>
    <TenorBased>true</TenorBased>
    <DayCounter>A365</DayCounter>
    <Compounding>Continuous</Compounding>
    <CompoundingFrequency>Annual</CompoundingFrequency>
    <SpotLag>0</SpotLag>
    <SpotCalendar>ZA</SpotCalendar>
    <RollConvention>Following</RollConvention>
  </Zero>
  <Zero>
    <Id>USD-ZERO-CONVENTIONS</Id>
    <TenorBased>true</TenorBased>
    <DayCounter>A365</DayCounter>
    <Compounding>Continuous</Compounding>
    <CompoundingFrequency>Annual</CompoundingFrequency>
    <SpotLag>0</SpotLag>
    <SpotCalendar>US</SpotCalendar>
    <RollConvention>Following</RollConvention>
  </Zero>
  <Zero>
    <Id>EUR-ZERO-CONVENTIONS</Id>
    <TenorBased>true</TenorBased>
    <DayCounter>A365</DayCounter>
    <Compounding>Continuous</Compounding>
    <CompoundingFrequency>Annual</CompoundingFrequency>
    <SpotLag>0</SpotLag>
    <SpotCalendar>TARGET</SpotCalendar>
    <RollConvention>Following</RollConvention>
  </Zero>
</Conventions>
"""
    (input_dir / "conventions.xml").write_text(conventions_xml, encoding="utf-8")

    todaysmarket_xml = """<TodaysMarket>
  <Configuration id="default">
    <DiscountingCurvesId>default</DiscountingCurvesId>
    <FxSpotsId>default</FxSpotsId>
    <FxVolatilitiesId>default</FxVolatilitiesId>
  </Configuration>
  <DiscountingCurves id="default">
    <DiscountingCurve currency="ZAR">Yield/ZAR/ZAR-ZARONIA</DiscountingCurve>
    <DiscountingCurve currency="USD">Yield/USD/USD-SOFR</DiscountingCurve>
    <DiscountingCurve currency="EUR">Yield/EUR/EUR-ESTR</DiscountingCurve>
  </DiscountingCurves>
  <FxSpots id="default">
    <FxSpot pair="USDZAR">FX/USD/ZAR</FxSpot>
    <FxSpot pair="EURZAR">FX/EUR/ZAR</FxSpot>
  </FxSpots>
  <FxVolatilities id="default">
    <FxVolatility pair="USDZAR">FXVolatility/USD/ZAR/USDZAR</FxVolatility>
    <FxVolatility pair="EURZAR">FXVolatility/EUR/ZAR/EURZAR</FxVolatility>
  </FxVolatilities>
</TodaysMarket>
"""
    (input_dir / "todaysmarket.xml").write_text(todaysmarket_xml, encoding="utf-8")

    # 6. simulation.xml (Cross-Currency LGM/GBM simulation config)
    simulation_xml = f"""<Simulation>
  <Parameters>
    <Discretization>Exact</Discretization>
    <Grid>12,1M</Grid>
    <Calendar>ZA,US,TARGET</Calendar>
    <Sequence>SobolBrownianBridge</Sequence>
    <Seed>42</Seed>
    <Samples>{n_samples}</Samples>
  </Parameters>
  <CrossAssetModel>
    <DomesticCcy>ZAR</DomesticCcy>
    <Currencies>
      <Currency>ZAR</Currency>
      <Currency>USD</Currency>
      <Currency>EUR</Currency>
    </Currencies>
    <BootstrapTolerance>0.0001</BootstrapTolerance>
    <ForeignExchangeModels>
      <CrossCcyLGM foreignCcy="USD">
        <DomesticCcy>ZAR</DomesticCcy>
        <Sigma>
          <Calibrate>N</Calibrate>
          <ParamType>Constant</ParamType>
          <InitialValue>{mkt.implied_vols['USD/ZAR']:.4f}</InitialValue>
        </Sigma>
      </CrossCcyLGM>
      <CrossCcyLGM foreignCcy="EUR">
        <DomesticCcy>ZAR</DomesticCcy>
        <Sigma>
          <Calibrate>N</Calibrate>
          <ParamType>Constant</ParamType>
          <InitialValue>{mkt.implied_vols['EUR/ZAR']:.4f}</InitialValue>
        </Sigma>
      </CrossCcyLGM>
    </ForeignExchangeModels>
  </CrossAssetModel>
</Simulation>
"""
    (input_dir / "simulation.xml").write_text(simulation_xml, encoding="utf-8")

    # 7. Master ore.xml
    ore_xml = f"""<ORE>
  <Setup>
    <Parameter name="asofDate">{asof_str}</Parameter>
    <Parameter name="inputPath">{input_dir.as_posix()}</Parameter>
    <Parameter name="outputPath">{out_reports_dir.as_posix()}</Parameter>
    <Parameter name="logFile">ore.log</Parameter>
    <Parameter name="logMask">31</Parameter>
    <Parameter name="marketDataFile">market.txt</Parameter>
    <Parameter name="fixingDataFile">fixings.txt</Parameter>
    <Parameter name="implyTodaysFixings">Y</Parameter>
    <Parameter name="curveConfigFile">curveconfig.xml</Parameter>
    <Parameter name="conventionsFile">conventions.xml</Parameter>
    <Parameter name="marketConfigFile">todaysmarket.xml</Parameter>
    <Parameter name="pricingEnginesFile">pricingengine.xml</Parameter>
    <Parameter name="portfolioFile">portfolio.xml</Parameter>
    <Parameter name="observationModel">None</Parameter>
  </Setup>
  <Markets>
    <Parameter name="lgmcalibration">default</Parameter>
    <Parameter name="fxcalibration">default</Parameter>
    <Parameter name="pricing">default</Parameter>
    <Parameter name="simulation">default</Parameter>
  </Markets>
  <Analytics>
    <Analytic type="npv">
      <Parameter name="active">Y</Parameter>
      <Parameter name="baseCurrency">ZAR</Parameter>
      <Parameter name="outputFileName">npv.csv</Parameter>
    </Analytic>
    <Analytic type="cashflow">
      <Parameter name="active">Y</Parameter>
      <Parameter name="outputFileName">flows.csv</Parameter>
    </Analytic>
  </Analytics>
</ORE>
"""
    ore_xml_path = input_dir / "ore.xml"
    ore_xml_path.write_text(ore_xml, encoding="utf-8")
    return ore_xml_path


def _try_run_native_ore_npv(ore_xml_path: Path) -> Tuple[bool, str, pd.DataFrame | None]:
    """
    Executes the real C++ ORE engine (`ORE.OREApp`) on the exported XML bundle
    to generate `npv.csv` and `flows.csv` natively.
    """
    if not HAS_ORE:
        return False, "ORE package not installed", None

    try:
        params = ORE.Parameters()
        params.fromFile(str(ore_xml_path))
        app = ORE.OREApp(params)
        app.run()

        npv_file = ore_xml_path.parent.parent / "Output" / "npv.csv"
        if npv_file.exists():
            df = pd.read_csv(npv_file)
            return True, f"Native ORE C++ priced {len(df)} trades cleanly -> {npv_file.name}", df
        return False, "ORE ran without writing npv.csv (check Output/ore.log)", None
    except Exception as exc:
        return False, f"Native ORE fallback triggered: {exc}", None


def _gk_option_vectorized(
    spot: np.ndarray,
    strike: float,
    r_dom: float,
    r_for: float,
    sigma: float,
    tau: float,
    is_put: bool,
) -> np.ndarray:
    """Vectorized Garman-Kohlhagen valuation across Monte Carlo paths."""
    if tau <= 1e-6:
        return np.maximum(strike - spot, 0.0) if is_put else np.maximum(spot - strike, 0.0)

    sqrt_tau = np.sqrt(tau)
    d1 = (np.log(spot / strike) + (r_dom - r_for + 0.5 * sigma**2) * tau) / (sigma * sqrt_tau)
    d2 = d1 - sigma * sqrt_tau
    df_dom = np.exp(-r_dom * tau)
    df_for = np.exp(-r_for * tau)

    if is_put:
        return strike * df_dom * norm.cdf(-d2) - spot * df_for * norm.cdf(-d1)
    return spot * df_for * norm.cdf(d1) - strike * df_dom * norm.cdf(d2)


def run_ore_xva_analysis(
    hedge_schedule: pd.DataFrame,
    mkt: MarketSnapshot,
    banks: List[CounterpartyConfig] | None = None,
    n_paths: int = 2_000,
    corporate_credit_spread_bps: float = 220.0,
    corporate_lgd: float = 0.60,
    funding_borrow_spread_bps: float = 125.0,
    funding_lend_spread_bps: float = 40.0,
    output_dir: str = "ore_runs/latest",
    seed: int = 42,
) -> OREXVAResult:
    """
    End-to-end ORE Portfolio Valuation, 3D NPV Cube Simulation, Counterparty
    Exposure (EPE / ENE / 95% PFE), CSA Collateral, CVA/DVA/FVA, and
    Pykhtin-Rosen Trade-Level CVA Allocation.
    """
    if banks is None:
        banks = DEFAULT_SA_BANKS
    bank_map = {b.netting_set_id: b for b in banks}

    trade_book = build_ore_trade_book(hedge_schedule, mkt, banks)

    # 1. Export real ORE XML bundle and attempt native C++ ORE t0 valuation
    out_path = Path(output_dir)
    ore_xml_path = export_ore_xml_bundle(trade_book, mkt, banks, out_path, n_samples=min(n_paths, 500))
    native_ok, native_note, native_npv_df = _try_run_native_ore_npv(ore_xml_path)

    # 2. Build 3D Monte Carlo NPV Cube across a monthly 13-point DateGrid (t=0 .. 12M)
    max_month = int(trade_book["month_num"].max())
    n_dates = max_month + 1
    times = np.linspace(0.0, max_month / 12.0, n_dates)
    dt = 1.0 / 12.0

    pairs = sorted(trade_book["pair"].unique().tolist())
    n_pairs = len(pairs)
    pair_idx = {p: i for i, p in enumerate(pairs)}

    # Correlated cross-currency FX evolution (Caspers Cross-Currency LGM/GBM)
    corr = np.full((n_pairs, n_pairs), 0.82)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)

    r_zar = mkt.curves["ZAR"][12]
    vols = np.array([mkt.implied_vols.get(p, 0.145) for p in pairs])
    r_fors = np.array([mkt.curves[p.split("/")[0]][12] for p in pairs])
    drifts = r_zar - r_fors
    spots0 = np.array([mkt.spot_rates[p] for p in pairs])

    rng = np.random.default_rng(seed)
    sim_fx = np.zeros((n_dates, n_paths, n_pairs), dtype=float)
    sim_fx[0, :, :] = spots0[None, :]

    for m in range(1, n_dates):
        z = rng.standard_normal((n_paths, n_pairs)) @ chol.T
        sim_fx[m] = sim_fx[m - 1] * np.exp((drifts - 0.5 * vols**2) * dt + vols * np.sqrt(dt) * z)

    # 3D NPV Cube: shape = (n_trades, n_dates, n_paths)
    n_trades = len(trade_book)
    npv_cube = np.zeros((n_trades, n_dates, n_paths), dtype=float)

    for i, tr in trade_book.iterrows():
        p_i = pair_idx[tr["pair"]]
        mat_m = int(tr["month_num"])
        notional = float(tr["notional_fcy"])
        strike = float(tr["strike_or_rate"])
        r_for = r_fors[p_i]
        vol = vols[p_i]

        for m in range(n_dates):
            if m >= mat_m:
                continue  # Trade has matured
            tau = (mat_m - m) / 12.0
            s_paths = sim_fx[m, :, p_i]

            if tr["trade_type"] == "FxForward":
                df_zar = np.exp(-r_zar * tau)
                df_for = np.exp(-r_for * tau)
                # Signed NPV in ZAR: +notional (exporter) receives K ZAR, pays 1 FCY
                npv_cube[i, m, :] = notional * (strike * df_zar - s_paths * df_for)
            else:
                is_put = tr["option_type"] == "Put"
                unit_val = _gk_option_vectorized(s_paths, strike, r_zar, r_for, vol, tau, is_put)
                npv_cube[i, m, :] = abs(notional) * unit_val

    # Attach t0 NPVs to trade book
    trade_book["t0_npv_zar"] = np.round(npv_cube[:, 0, 0], 2)

    # 3. Aggregate by Netting Set, Apply Caspers CSA Collateral Model, Compute XVA & Allocations
    df_0_to_t = np.exp(-r_zar * times)
    lambda_corp = (corporate_credit_spread_bps / 10_000.0) / corporate_lgd
    surv_corp = np.exp(-lambda_corp * times)
    f_b = funding_borrow_spread_bps / 10_000.0
    f_l = funding_lend_spread_bps / 10_000.0

    exposure_rows = []
    ns_xva_rows = []
    alloc_rows = []

    for ns_id, grp in trade_book.groupby("netting_set_id"):
        bank = bank_map[ns_id]
        t_indices = grp.index.tolist()

        # Netting Set NPV matrix: shape (n_dates, n_paths)
        v_set = np.sum(npv_cube[t_indices, :, :], axis=0)

        # Collateral Model (Caspers Slides 23-24: Threshold, MTA, MPOR lag)
        collateral = np.zeros_like(v_set)
        if bank.csa_active:
            c_bal = np.zeros(n_paths, dtype=float)
            for m in range(1, n_dates):
                # Margin call based on lagged valuation (MPOR settlement delay)
                lag_m = max(0, m - bank.mpor_steps)
                v_lag = v_set[lag_m, :]
                csa_req = np.where(
                    v_lag >= 0.0,
                    np.maximum(0.0, v_lag - bank.csa_threshold_zar),
                    np.minimum(0.0, v_lag + bank.csa_threshold_zar),
                )
                delta_c = csa_req - c_bal
                delivery = np.where(np.abs(delta_c) >= bank.csa_mta_zar, delta_c, 0.0)
                c_bal = c_bal + delivery
                collateral[m, :] = c_bal

        net_exp_undisc = v_set - collateral
        net_exp_disc = net_exp_undisc * df_0_to_t[:, None]

        # Exposure Curves (Caspers Slide 17)
        epe = np.mean(np.maximum(net_exp_disc, 0.0), axis=1)
        ene = np.mean(np.maximum(-net_exp_disc, 0.0), axis=1)
        pfe_95 = np.percentile(np.maximum(net_exp_undisc, 0.0), 95, axis=1)

        for m in range(n_dates):
            exposure_rows.append({
                "netting_set_id": ns_id,
                "bank_name": bank.bank_name,
                "csa_active": bank.csa_active,
                "month": m,
                "time_years": round(float(times[m]), 3),
                "epe_zar": round(float(epe[m]), 2),
                "ene_zar": round(float(ene[m]), 2),
                "pfe_95_zar": round(float(pfe_95[m]), 2),
                "credit_line_limit_zar": bank.credit_line_limit_zar,
            })

        # Unilateral CVA, DVA, and FVA (Caspers Slides 19-20)
        lambda_bank = (bank.credit_spread_bps / 10_000.0) / bank.lgd
        surv_bank = np.exp(-lambda_bank * times)

        cva = 0.0
        dva = 0.0
        fca = 0.0
        fba = 0.0

        for m in range(1, n_dates):
            pd_bank = surv_bank[m - 1] - surv_bank[m]
            pd_corp = surv_corp[m - 1] - surv_corp[m]
            dt_m = times[m] - times[m - 1]

            cva += pd_bank * bank.lgd * epe[m]
            dva += pd_corp * corporate_lgd * ene[m]

            joint_surv = surv_bank[m - 1] * surv_corp[m - 1]
            fca += f_b * dt_m * joint_surv * epe[m]
            fba += f_l * dt_m * joint_surv * ene[m]

        fva = fca - fba
        peak_pfe = float(np.max(pfe_95))
        line_util_pct = (peak_pfe / bank.credit_line_limit_zar) * 100.0

        ns_xva_rows.append({
            "netting_set_id": ns_id,
            "bank_name": bank.bank_name,
            "trades_count": len(t_indices),
            "csa_active": "Yes (R25M Thr)" if bank.csa_active else "Uncollateralized",
            "t0_npv_zar": round(float(v_set[0, 0]), 2),
            "peak_epe_zar": round(float(np.max(epe)), 2),
            "peak_pfe_95_zar": round(peak_pfe, 2),
            "credit_line_zar": bank.credit_line_limit_zar,
            "line_utilization_pct": round(line_util_pct, 1),
            "cva_zar": round(float(cva), 2),
            "dva_zar": round(float(dva), 2),
            "fva_zar": round(float(fva), 2),
        })

        # Pykhtin-Rosen Marginal Trade-Level CVA Allocation (Caspers Slides 25-26)
        eps = 1e-6
        safe_v_set = np.where(np.abs(v_set) > eps, v_set, 1.0)
        n_ns_trades = len(t_indices)

        for i_tr in t_indices:
            tr_npv = npv_cube[i_tr, :, :]
            # Path-wise contribution A_i(t) when netting set exposure is positive
            pos_mask = net_exp_disc > 0.0
            share = np.where(np.abs(v_set) > eps, tr_npv / safe_v_set, 1.0 / n_ns_trades)
            alloc_path = np.where(pos_mask, net_exp_disc * share, 0.0)
            alloc_epe = np.mean(alloc_path, axis=1)

            alloc_cva = 0.0
            for m in range(1, n_dates):
                pd_bank = surv_bank[m - 1] - surv_bank[m]
                alloc_cva += pd_bank * bank.lgd * alloc_epe[m]

            tr_meta = trade_book.loc[i_tr]
            alloc_rows.append({
                "trade_id": tr_meta["trade_id"],
                "trade_type": tr_meta["trade_type"],
                "bank_name": bank.bank_name,
                "pair": tr_meta["pair"],
                "maturity_date": tr_meta["maturity_date"],
                "notional_fcy": tr_meta["notional_fcy"],
                "t0_npv_zar": tr_meta["t0_npv_zar"],
                "allocated_cva_zar": round(float(alloc_cva), 2),
            })

    ns_xva_df = pd.DataFrame(ns_xva_rows)
    exposure_df = pd.DataFrame(exposure_rows)
    alloc_df = pd.DataFrame(alloc_rows)

    engine_mode = "ORE_NATIVE_CPP_PLUS_XVA_CUBE" if native_ok else "ORE_XML_SUITE_PLUS_CASPERS_XVA"

    return OREXVAResult(
        engine_mode=engine_mode,
        ore_xml_dir=str(out_path.resolve()),
        native_ore_attempted=HAS_ORE,
        native_ore_note=native_note,
        trade_book=trade_book,
        netting_set_xva=ns_xva_df,
        exposure_profiles=exposure_df,
        trade_level_allocation=alloc_df,
        total_portfolio_npv_zar=round(float(ns_xva_df["t0_npv_zar"].sum()), 2),
        total_cva_zar=round(float(ns_xva_df["cva_zar"].sum()), 2),
        total_dva_zar=round(float(ns_xva_df["dva_zar"].sum()), 2),
        total_fva_zar=round(float(ns_xva_df["fva_zar"].sum()), 2),
        peak_portfolio_pfe95_zar=round(float(ns_xva_df["peak_pfe_95_zar"].sum()), 2),
    )