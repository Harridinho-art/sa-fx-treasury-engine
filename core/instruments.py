"""
core/instruments.py
QuantLib FX Pricing & Structured Product Lab for South African Corporate Treasury.
Supports:
  - Forward Exchange Contracts (FEC) with Ex-Ante Bank Spread Cost Disclosure
  - Vanilla FX Options (QuantLib Garman-Kohlhagen) with Full Greeks & Break-Even Rates
  - Zero-Cost Collars (Risk Reversals) with Exact Brentq Cap/Floor Solving
  - Zero-Cost Participating Forwards with Solved Participation Ratio
  - Target Redemption Forwards (TARFs / TPFs) via Monte Carlo with 2x Leverage & Knock-Out
  - Multi-Instrument Effective Conversion Rate Curves (Frankfurt School Figs. 9, 12, 14, 15)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Dict

import numpy as np
import pandas as pd
import QuantLib as ql
from scipy.optimize import brentq

from core.market_data import MarketSnapshot


@dataclass
class FECQuote:
    pair: str
    direction: str          # "exporter" (sell FCY) or "importer" (buy FCY)
    notional_fcy: float
    maturity: date
    spot_rate: float
    interbank_forward: float
    bank_markup_pips: float
    client_all_in_rate: float
    ex_ante_cost_zar: float
    forward_points_cents: float
    annualized_carry_pct: float


@dataclass
class VanillaOptionQuote:
    pair: str
    option_type: str        # "Put" (exporter protection) or "Call" (importer protection)
    notional_fcy: float
    maturity: date
    spot_rate: float
    forward_rate: float
    strike: float
    volatility: float
    premium_per_fcy: float
    premium_total_zar: float
    premium_pct_of_notional: float
    worst_case_rate: float
    breakeven_vs_forward: float
    delta: float
    gamma: float
    vega_per_1pct: float
    theta_per_day_zar: float


@dataclass
class ZeroCostCollarQuote:
    pair: str
    direction: str
    notional_fcy: float
    maturity: date
    spot_rate: float
    forward_rate: float
    protection_strike: float     # Worst-case floor (exporter) or cap (importer)
    participation_strike: float  # Solved zero-cost cap (exporter) or floor (importer)
    long_leg_value_zar: float
    short_leg_value_zar: float
    embedded_bank_margin_zar: float
    upside_band_cents: float
    net_delta: float


@dataclass
class ParticipatingForwardQuote:
    pair: str
    direction: str
    notional_fcy: float
    maturity: date
    spot_rate: float
    forward_rate: float
    protection_strike: float
    participation_pct: float     # % of favourable move captured by corporate
    obligated_ratio_pct: float   # % locked at protection strike if spot moves favourably
    embedded_bank_margin_zar: float


@dataclass
class TARFQuote:
    pair: str
    direction: str
    monthly_notional_fcy: float
    leverage_ratio: float
    n_fixings: int
    target_profit_zar_per_fcy: float
    avg_forward_rate: float
    enhanced_strike: float
    strike_enhancement_cents: float
    prob_early_knockout_pct: float
    avg_fixings_before_ko: float
    expected_effective_rate: float
    tail_worst_5pct_rate: float
    expected_leveraged_months: float


def _ql_garman_kohlhagen(
    mkt: MarketSnapshot,
    pair: str,
    option_type: str,
    strike: float,
    maturity: date,
    vol: float | None = None,
) -> Dict[str, float]:
    """
    Prices a European FX Option using QuantLib's Garman-Kohlhagen engine.
    For CCY/ZAR: base=CCY (foreign curve), quote=ZAR (domestic curve).
    Returns unit option price (in ZAR per 1 unit of base currency) and Greeks.
    """
    base_ccy, quote_ccy = pair.split("/")
    spot = mkt.spot_rates[pair]
    sigma = vol if vol is not None else mkt.implied_vols.get(pair, 0.145)

    eval_date = ql.Date(mkt.as_of.day, mkt.as_of.month, mkt.as_of.year)
    mat_date = ql.Date(maturity.day, maturity.month, maturity.year)
    ql.Settings.instance().evaluationDate = eval_date

    spot_handle = ql.QuoteHandle(ql.SimpleQuote(float(spot)))
    vol_ts = ql.BlackConstantVol(eval_date, ql.SouthAfrica(), float(sigma), ql.Actual365Fixed())
    vol_handle = ql.BlackVolTermStructureHandle(vol_ts)

    foreign_ts = mkt.get_ql_curve(base_ccy)
    domestic_ts = mkt.get_ql_curve(quote_ccy)

    process = ql.BlackScholesMertonProcess(spot_handle, foreign_ts, domestic_ts, vol_handle)

    ql_opt_type = ql.Option.Put if option_type.lower() == "put" else ql.Option.Call
    payoff = ql.PlainVanillaPayoff(ql_opt_type, float(strike))
    exercise = ql.EuropeanExercise(mat_date)

    option = ql.VanillaOption(payoff, exercise)
    option.setPricingEngine(ql.AnalyticEuropeanEngine(process))

    return {
        "price_per_fcy": float(option.NPV()),
        "delta": float(option.delta()),
        "gamma": float(option.gamma()),
        "vega_per_1pct": float(option.vega()) / 100.0,
        "theta_per_day": float(option.theta()) / 365.0,
    }


def price_fec(
    mkt: MarketSnapshot,
    pair: str,
    notional_fcy: float,
    maturity: date,
    direction: str = "exporter",
    bank_markup_pips: float = 35.0,
) -> FECQuote:
    """
    Prices an SA Forward Exchange Contract (FEC) with explicit Ex-Ante Bank Spread Disclosure
    (Frankfurt School Sec. 2.1 & 4.1.3).
    """
    fwd_info = mkt.forward_rate(pair, maturity)
    interbank_fwd = fwd_info["forward"]
    spread = bank_markup_pips / 10_000.0

    # Exporter sells FCY (receives bid = lower rate); Importer buys FCY (pays offer = higher rate)
    if direction.lower() == "exporter":
        client_rate = interbank_fwd - spread
    else:
        client_rate = interbank_fwd + spread

    ex_ante_cost = abs(interbank_fwd - client_rate) * notional_fcy

    return FECQuote(
        pair=pair,
        direction=direction.lower(),
        notional_fcy=notional_fcy,
        maturity=maturity,
        spot_rate=fwd_info["spot"],
        interbank_forward=round(interbank_fwd, 4),
        bank_markup_pips=bank_markup_pips,
        client_all_in_rate=round(client_rate, 4),
        ex_ante_cost_zar=round(ex_ante_cost, 2),
        forward_points_cents=round(fwd_info["forward_points"] * 100.0, 2),
        annualized_carry_pct=fwd_info["annualized_carry_pct"],
    )


def price_vanilla_option(
    mkt: MarketSnapshot,
    pair: str,
    notional_fcy: float,
    maturity: date,
    strike: float,
    direction: str = "exporter",
    vol: float | None = None,
    bank_margin_bps: float = 20.0,
) -> VanillaOptionQuote:
    """
    Prices a protective Vanilla FX Option via QuantLib Garman-Kohlhagen:
      - Exporter buys FCY Put (protects against ZAR strengthening / rate falling)
      - Importer buys FCY Call (protects against ZAR weakening / rate rising)
    """
    opt_type = "Put" if direction.lower() == "exporter" else "Call"
    sigma = vol if vol is not None else mkt.implied_vols.get(pair, 0.145)
    fwd_info = mkt.forward_rate(pair, maturity)
    spot = fwd_info["spot"]
    fwd = fwd_info["forward"]

    res = _ql_garman_kohlhagen(mkt, pair, opt_type, strike, maturity, vol=sigma)

    # Add bank structuring/sales margin (in bps of notional)
    margin_per_fcy = spot * (bank_margin_bps / 10_000.0)
    prem_per_fcy = res["price_per_fcy"] + margin_per_fcy
    prem_total_zar = prem_per_fcy * notional_fcy
    prem_pct = (prem_per_fcy / spot) * 100.0

    # Direct-quote (CCY/ZAR) worst-case & break-even conversion rates
    if direction.lower() == "exporter":
        worst_case = strike - prem_per_fcy
        breakeven = fwd + prem_per_fcy
    else:
        worst_case = strike + prem_per_fcy
        breakeven = fwd - prem_per_fcy

    return VanillaOptionQuote(
        pair=pair,
        option_type=opt_type,
        notional_fcy=notional_fcy,
        maturity=maturity,
        spot_rate=spot,
        forward_rate=fwd,
        strike=round(strike, 4),
        volatility=sigma,
        premium_per_fcy=round(prem_per_fcy, 4),
        premium_total_zar=round(prem_total_zar, 2),
        premium_pct_of_notional=round(prem_pct, 2),
        worst_case_rate=round(worst_case, 4),
        breakeven_vs_forward=round(breakeven, 4),
        delta=round(res["delta"], 4),
        gamma=round(res["gamma"], 4),
        vega_per_1pct=round(res["vega_per_1pct"] * notional_fcy, 2),
        theta_per_day_zar=round(res["theta_per_day"] * notional_fcy, 2),
    )


def price_zero_cost_collar(
    mkt: MarketSnapshot,
    pair: str,
    notional_fcy: float,
    maturity: date,
    protection_strike: float,
    direction: str = "exporter",
    vol: float | None = None,
    bank_margin_bps: float = 25.0,
) -> ZeroCostCollarQuote:
    """
    Structures a Zero-Cost Collar (Risk Reversal) using QuantLib + Brent's root finder:
      - Exporter: Long Put at protection_strike (floor) + Short Call at solved cap strike
      - Importer: Long Call at protection_strike (cap) + Short Put at solved floor strike
    Solves for the exact participation strike such that upfront liquidity outlay = R0.
    """
    sigma = vol if vol is not None else mkt.implied_vols.get(pair, 0.145)
    fwd_info = mkt.forward_rate(pair, maturity)
    spot = fwd_info["spot"]
    fwd = fwd_info["forward"]

    margin_per_fcy = spot * (bank_margin_bps / 10_000.0)
    is_exporter = direction.lower() == "exporter"
    long_type = "Put" if is_exporter else "Call"
    short_type = "Call" if is_exporter else "Put"

    long_leg = _ql_garman_kohlhagen(mkt, pair, long_type, protection_strike, maturity, vol=sigma)
    target_short_prem = long_leg["price_per_fcy"] + margin_per_fcy

    # Root-find participation strike K where short_option(K) == target_short_prem
    def objective(k: float) -> float:
        short_val = _ql_garman_kohlhagen(mkt, pair, short_type, k, maturity, vol=sigma)["price_per_fcy"]
        return short_val - target_short_prem

    if is_exporter:
        lo, hi = protection_strike * 1.001, fwd * 2.2
    else:
        lo, hi = max(0.01, fwd * 0.45), protection_strike * 0.999

    try:
        solved_k = float(brentq(objective, lo, hi, xtol=1e-5))
    except ValueError:
        # Fallback if user selected an aggressive strike above forward
        solved_k = fwd

    short_leg = _ql_garman_kohlhagen(mkt, pair, short_type, solved_k, maturity, vol=sigma)

    return ZeroCostCollarQuote(
        pair=pair,
        direction=direction.lower(),
        notional_fcy=notional_fcy,
        maturity=maturity,
        spot_rate=spot,
        forward_rate=fwd,
        protection_strike=round(protection_strike, 4),
        participation_strike=round(solved_k, 4),
        long_leg_value_zar=round(long_leg["price_per_fcy"] * notional_fcy, 2),
        short_leg_value_zar=round(short_leg["price_per_fcy"] * notional_fcy, 2),
        embedded_bank_margin_zar=round(margin_per_fcy * notional_fcy, 2),
        upside_band_cents=round(abs(solved_k - protection_strike) * 100.0, 2),
        net_delta=round(long_leg["delta"] - short_leg["delta"], 4),
    )


def price_participating_forward(
    mkt: MarketSnapshot,
    pair: str,
    notional_fcy: float,
    maturity: date,
    protection_strike: float,
    direction: str = "exporter",
    vol: float | None = None,
    bank_margin_bps: float = 25.0,
) -> ParticipatingForwardQuote:
    """
    Structures a Zero-Cost Participating Forward (Standard Bank Toolkit p. 24):
      - Exporter sets protection_strike < forward_rate:
        Long 100% Put(K) + Short alpha% Call(K) -> Corporate participates in (1 - alpha)%
        of all favourable ZAR weakness with zero upfront cash outlay!
    """
    sigma = vol if vol is not None else mkt.implied_vols.get(pair, 0.145)
    fwd_info = mkt.forward_rate(pair, maturity)
    spot = fwd_info["spot"]
    fwd = fwd_info["forward"]

    margin_per_fcy = spot * (bank_margin_bps / 10_000.0)
    is_exporter = direction.lower() == "exporter"
    long_type = "Put" if is_exporter else "Call"
    short_type = "Call" if is_exporter else "Put"

    long_val = _ql_garman_kohlhagen(mkt, pair, long_type, protection_strike, maturity, vol=sigma)["price_per_fcy"]
    short_val = _ql_garman_kohlhagen(mkt, pair, short_type, protection_strike, maturity, vol=sigma)["price_per_fcy"]

    # alpha = fraction sold to bank to make upfront premium = 0
    alpha = float(np.clip((long_val + margin_per_fcy) / max(short_val, 1e-6), 0.0, 1.0))
    participation = 1.0 - alpha

    return ParticipatingForwardQuote(
        pair=pair,
        direction=direction.lower(),
        notional_fcy=notional_fcy,
        maturity=maturity,
        spot_rate=spot,
        forward_rate=fwd,
        protection_strike=round(protection_strike, 4),
        participation_pct=round(participation * 100.0, 1),
        obligated_ratio_pct=round(alpha * 100.0, 1),
        embedded_bank_margin_zar=round(margin_per_fcy * notional_fcy, 2),
    )


def simulate_tarf(
    mkt: MarketSnapshot,
    pair: str = "USD/ZAR",
    monthly_notional_fcy: float = 5_000_000.0,
    n_fixings: int = 12,
    strike_enhancement_cents: float = 55.0,
    target_profit_zar_per_fcy: float = 2.50,
    leverage_ratio: float = 2.0,
    direction: str = "exporter",
    n_paths: int = 2_000,
    seed: int = 42,
) -> TARFQuote:
    """
    Simulates a Target Redemption Forward / Target Profit Forward (TARF / TPF)
    per Frankfurt School Sec. 3.4.3 (Table 5):
      - Exporter gets an enhanced strike ABOVE the average forward rate
      - When spot < strike (in-the-money), exporter accumulates intrinsic profit up to target cap
      - Once target profit is hit, the TARF KNOCKS OUT early (leaving remaining months unhedged!)
      - When spot > strike (out-of-the-money), exporter must sell 2x leveraged notional at strike
    """
    base_ccy, quote_ccy = pair.split("/")
    spot = mkt.spot_rates[pair]
    sigma = mkt.implied_vols.get(pair, 0.145)

    # Average forward across the n_fixings schedule
    fwd_rates = []
    for m in range(1, n_fixings + 1):
        mat = (pd.Timestamp(mkt.as_of) + pd.DateOffset(months=m)).date()
        fwd_rates.append(mkt.forward_rate(pair, mat)["forward"])
    avg_fwd = float(np.mean(fwd_rates))

    is_exporter = direction.lower() == "exporter"
    enh = strike_enhancement_cents / 100.0
    strike = avg_fwd + enh if is_exporter else avg_fwd - enh

    # Simulate monthly GBM paths
    r_quote = mkt.curves[quote_ccy][12]
    r_base = mkt.curves[base_ccy][12]
    drift = r_quote - r_base
    dt = 1.0 / 12.0

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_fixings))
    log_steps = (drift - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    sim_spots = spot * np.exp(np.cumsum(log_steps, axis=1))

    ko_flags = np.zeros(n_paths, dtype=bool)
    ko_months = np.full(n_paths, n_fixings, dtype=float)
    leveraged_counts = np.zeros(n_paths, dtype=float)
    eff_rates = np.zeros(n_paths, dtype=float)

    for p in range(n_paths):
        cum_profit = 0.0
        alive = True
        total_zar = 0.0
        total_fcy = 0.0

        for m in range(n_fixings):
            s_t = sim_spots[p, m]
            if not alive:
                # Unhedged post-knockout exposure settles at spot
                total_zar += monthly_notional_fcy * s_t
                total_fcy += monthly_notional_fcy
                continue

            if is_exporter:
                if s_t <= strike:
                    # Favourable fixing: exporter sells 1x notional at enhanced strike
                    gain = strike - s_t
                    cum_profit += gain
                    total_zar += monthly_notional_fcy * strike
                    total_fcy += monthly_notional_fcy
                    if cum_profit >= target_profit_zar_per_fcy:
                        alive = False
                        ko_flags[p] = True
                        ko_months[p] = m + 1
                else:
                    # Adverse fixing: exporter forced to sell 2x leveraged notional at strike
                    lev_notional = monthly_notional_fcy * leverage_ratio
                    total_zar += lev_notional * strike
                    total_fcy += lev_notional
                    leveraged_counts[p] += 1
            else:
                if s_t >= strike:
                    gain = s_t - strike
                    cum_profit += gain
                    total_zar += monthly_notional_fcy * strike
                    total_fcy += monthly_notional_fcy
                    if cum_profit >= target_profit_zar_per_fcy:
                        alive = False
                        ko_flags[p] = True
                        ko_months[p] = m + 1
                else:
                    lev_notional = monthly_notional_fcy * leverage_ratio
                    total_zar += lev_notional * strike
                    total_fcy += lev_notional
                    leveraged_counts[p] += 1

        eff_rates[p] = total_zar / total_fcy

    tail_pct = 5 if is_exporter else 95

    return TARFQuote(
        pair=pair,
        direction=direction.lower(),
        monthly_notional_fcy=monthly_notional_fcy,
        leverage_ratio=leverage_ratio,
        n_fixings=n_fixings,
        target_profit_zar_per_fcy=target_profit_zar_per_fcy,
        avg_forward_rate=round(avg_fwd, 4),
        enhanced_strike=round(strike, 4),
        strike_enhancement_cents=strike_enhancement_cents,
        prob_early_knockout_pct=round(float(np.mean(ko_flags) * 100.0), 1),
        avg_fixings_before_ko=round(float(np.mean(ko_months)), 1),
        expected_effective_rate=round(float(np.mean(eff_rates)), 4),
        tail_worst_5pct_rate=round(float(np.percentile(eff_rates, tail_pct)), 4),
        expected_leveraged_months=round(float(np.mean(leveraged_counts)), 1),
    )


def generate_payoff_comparison(
    fec: FECQuote,
    opt: VanillaOptionQuote,
    collar: ZeroCostCollarQuote,
    part_fwd: ParticipatingForwardQuote,
    span_pct: float = 0.18,
    n_points: int = 81,
) -> pd.DataFrame:
    """
    Generates Final Effective Conversion Rate curves across maturity spot rates
    for Unhedged Spot, FEC, Vanilla Option (net of premium), Zero-Cost Collar,
    and Participating Forward (directly matching Frankfurt School Figs. 9, 12, 14, 15).
    """
    spot0 = fec.spot_rate
    spot_grid = np.linspace(spot0 * (1.0 - span_pct), spot0 * (1.0 + span_pct), n_points)
    is_exporter = fec.direction == "exporter"

    rows = []
    alpha = part_fwd.obligated_ratio_pct / 100.0
    part = part_fwd.participation_pct / 100.0

    for s in spot_grid:
        if is_exporter:
            opt_rate = max(opt.strike, s) - opt.premium_per_fcy
            collar_rate = min(max(s, collar.protection_strike), collar.participation_strike)
            pf_rate = (
                part_fwd.protection_strike
                if s <= part_fwd.protection_strike
                else alpha * part_fwd.protection_strike + part * s
            )
        else:
            opt_rate = min(opt.strike, s) + opt.premium_per_fcy
            collar_rate = max(min(s, collar.protection_strike), collar.participation_strike)
            pf_rate = (
                part_fwd.protection_strike
                if s >= part_fwd.protection_strike
                else alpha * part_fwd.protection_strike + part * s
            )

        rows.append({
            "maturity_spot": round(float(s), 4),
            "Unhedged Spot": round(float(s), 4),
            "FEC (All-In)": round(float(fec.client_all_in_rate), 4),
            "Vanilla Option (Net)": round(float(opt_rate), 4),
            "Zero-Cost Collar": round(float(collar_rate), 4),
            "Participating Forward": round(float(pf_rate), 4),
        })

    return pd.DataFrame(rows)