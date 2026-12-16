"""
core/risk_metrics.py
Corporate FX Risk Quantification Engine:
  - 10-Day Historical Simulation VaR (95% / 99%)
  - 10-Day Parametric (Variance-Covariance) VaR with Cross-Currency Correlations
  - 12-Month Correlated Monte Carlo Cash Flow at Risk (CFaR): Unhedged vs. Hedged
  - EBITDA Risk-Bearing Capacity & Policy Limit Checks
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.stats import norm

from core.exposures import CorporateProfile
from core.market_data import MarketSnapshot


@dataclass
class VaRResult:
    """Container for Historical and Parametric Value-at-Risk diagnostics."""

    confidence: float
    horizon_days: int
    historical_var_zar: float
    parametric_var_zar: float
    portfolio_daily_vol_zar: float
    undiversified_var_zar: float
    diversification_benefit_zar: float
    var_to_ebitda_pct: float
    breaches_capacity: bool
    pair_exposures_zar: Dict[str, float]


@dataclass
class CFaRResult:
    """Container for Monte Carlo Cash Flow at Risk (Unhedged vs. Hedged)."""

    confidence: float
    n_simulations: int
    budget_cashflow_zar: float
    unhedged_expected_zar: float
    unhedged_worst_case_zar: float
    unhedged_cfar_zar: float
    unhedged_cfar_to_ebitda_pct: float
    hedged_expected_zar: Optional[float] = None
    hedged_worst_case_zar: Optional[float] = None
    hedged_cfar_zar: Optional[float] = None
    hedged_cfar_to_ebitda_pct: Optional[float] = None
    risk_reduction_zar: Optional[float] = None
    risk_reduction_pct: Optional[float] = None
    unhedged_paths_zar: Optional[np.ndarray] = None
    hedged_paths_zar: Optional[np.ndarray] = None


def _get_daily_log_returns(
    mkt: MarketSnapshot,
    pairs: list[str],
    lookback_days: int = 1260,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Extracts daily log returns from live yfinance history.
    If offline/fallback history is empty, generates a realistic correlated 5-year
    synthetic return series using implied volatilities so calculations never fail.
    """
    if not mkt.history.empty and all(p in mkt.history.columns for p in pairs):
        log_ret = np.log(mkt.history[pairs] / mkt.history[pairs].shift(1)).dropna()
        if len(log_ret) >= 60:
            return log_ret.tail(lookback_days)

    # Synthetic fallback with realistic SA ZAR cross-pair correlations (~0.82)
    rng = np.random.default_rng(seed)
    n = len(pairs)
    corr = np.full((n, n), 0.82)
    np.fill_diagonal(corr, 1.0)
    chol = np.linalg.cholesky(corr)

    daily_vols = np.array([mkt.implied_vols.get(p, 0.145) / np.sqrt(252) for p in pairs])
    z = rng.standard_normal((lookback_days, n)) @ chol.T
    synth = z * daily_vols
    return pd.DataFrame(synth, columns=pairs)


def compute_portfolio_var(
    monthly_net: pd.DataFrame,
    mkt: MarketSnapshot,
    profile: CorporateProfile,
    confidence: float = 0.99,
    horizon_days: int = 10,
) -> VaRResult:
    """
    Calculates 10-day Historical Simulation VaR and Parametric Variance-Covariance VaR
    on the exporter's net consolidated FX exposure (matching Frankfurt School Sec 3.3.1).
    """
    # Signed ZAR exposure per currency pair (+ for long export inflows, - for short CapEx outflows)
    pair_totals = monthly_net.groupby("pair")["net_exposure_zar"].sum()
    pairs = list(pair_totals.index)
    w = pair_totals.values.astype(float)

    log_ret = _get_daily_log_returns(mkt, pairs)

    # 1. Historical Simulation VaR (overlapping h-day cumulative returns)
    h_day_log_ret = log_ret.rolling(window=horizon_days).sum().dropna()
    h_day_pct_ret = np.exp(h_day_log_ret.values) - 1.0
    hist_pnl = h_day_pct_ret @ w
    hist_var = float(max(0.0, -np.percentile(hist_pnl, (1.0 - confidence) * 100.0)))

    # 2. Parametric (Variance-Covariance) VaR
    cov_1d = log_ret.cov().values
    port_var_1d = float(w.T @ cov_1d @ w)
    port_vol_1d = np.sqrt(max(port_var_1d, 0.0))
    z_score = float(norm.ppf(confidence))
    param_var = float(z_score * port_vol_1d * np.sqrt(horizon_days))

    # Undiversified VaR (sum of standalone pair VaRs ignoring ZAR cross-correlations)
    standalone_vols = np.sqrt(np.diag(cov_1d))
    undiv_var = float(np.sum(np.abs(w) * standalone_vols * z_score * np.sqrt(horizon_days)))
    div_benefit = max(0.0, undiv_var - param_var)

    # Check against EBITDA Risk-Bearing Capacity (Frankfurt School Eq. 5)
    governing_var = max(hist_var, param_var)
    var_to_ebitda = governing_var / profile.projected_ebitda_zar * 100.0
    breaches = governing_var > profile.max_acceptable_risk_zar

    return VaRResult(
        confidence=confidence,
        horizon_days=horizon_days,
        historical_var_zar=round(hist_var, 2),
        parametric_var_zar=round(param_var, 2),
        portfolio_daily_vol_zar=round(port_vol_1d, 2),
        undiversified_var_zar=round(undiv_var, 2),
        diversification_benefit_zar=round(div_benefit, 2),
        var_to_ebitda_pct=round(var_to_ebitda, 2),
        breaches_capacity=breaches,
        pair_exposures_zar={p: round(float(val), 2) for p, val in pair_totals.items()},
    )


def compute_monte_carlo_cfar(
    monthly_net: pd.DataFrame,
    mkt: MarketSnapshot,
    profile: CorporateProfile,
    hedge_schedule: Optional[pd.DataFrame] = None,
    confidence: float = 0.95,
    n_simulations: int = 10_000,
    seed: int = 42,
) -> CFaRResult:
    """
    Runs a correlated multi-currency Geometric Brownian Motion (GBM) Monte Carlo
    simulation across the full 12-month cash flow schedule to quantify
    Cash Flow at Risk (CFaR) before and after applying a layered hedging programme.
    """
    df = monthly_net.copy()
    pairs = sorted(df["pair"].unique().tolist())
    n_pairs = len(pairs)
    pair_idx = {p: i for i, p in enumerate(pairs)}
    max_month = int(df["month_num"].max())

    # Estimate annual volatilities and correlation matrix from history (or fallback)
    log_ret = _get_daily_log_returns(mkt, pairs)
    corr = log_ret.corr().values
    # Ensure strict positive-definiteness for Cholesky decomposition
    chol = np.linalg.cholesky(corr + 1e-8 * np.eye(n_pairs))

    ann_vols = np.array([float(log_ret[p].std() * np.sqrt(252)) for p in pairs])
    dt = 1.0 / 12.0

    # Risk-neutral forward drift per pair (ZAR rate - Foreign rate)
    drifts = []
    for p in pairs:
        base_ccy, quote_ccy = p.split("/")
        r_quote = mkt.curves[quote_ccy][12]
        r_base = mkt.curves[base_ccy][12]
        drifts.append(r_quote - r_base)
    drifts_arr = np.array(drifts)

    # Simulate correlated monthly FX paths: shape = (n_simulations, max_month, n_pairs)
    rng = np.random.default_rng(seed)
    z_indep = rng.standard_normal((n_simulations, max_month, n_pairs))
    z_corr = z_indep @ chol.T

    step_log_ret = (drifts_arr - 0.5 * ann_vols**2) * dt + ann_vols * np.sqrt(dt) * z_corr
    cum_log_ret = np.cumsum(step_log_ret, axis=1)

    spots = np.array([mkt.spot_rates[p] for p in pairs])
    sim_rates = spots[None, None, :] * np.exp(cum_log_ret)

    # Evaluate Unhedged 12-month ZAR cash flow across all 10,000 paths
    unhedged_paths = np.zeros(n_simulations, dtype=float)
    budget_cf = 0.0

    for _, row in df.iterrows():
        m_i = int(row["month_num"]) - 1
        p_i = pair_idx[row["pair"]]
        net_fcy = float(row["net_exposure_fcy"])
        unhedged_paths += net_fcy * sim_rates[:, m_i, p_i]
        budget_cf += net_fcy * profile.budget_rates.get(row["pair"], row["spot_rate"])

    alpha_tail = (1.0 - confidence) * 100.0
    unhedged_exp = float(np.mean(unhedged_paths))
    unhedged_worst = float(np.percentile(unhedged_paths, alpha_tail))
    unhedged_cfar = max(0.0, unhedged_exp - unhedged_worst)

    result = CFaRResult(
        confidence=confidence,
        n_simulations=n_simulations,
        budget_cashflow_zar=round(budget_cf, 2),
        unhedged_expected_zar=round(unhedged_exp, 2),
        unhedged_worst_case_zar=round(unhedged_worst, 2),
        unhedged_cfar_zar=round(unhedged_cfar, 2),
        unhedged_cfar_to_ebitda_pct=round(unhedged_cfar / profile.projected_ebitda_zar * 100.0, 2),
        unhedged_paths_zar=unhedged_paths,
    )

    # Evaluate Hedged 12-month ZAR cash flow if a layered hedge schedule is supplied
    if hedge_schedule is not None and not hedge_schedule.empty:
        hedged_paths = np.zeros(n_simulations, dtype=float)
        for _, row in hedge_schedule.iterrows():
            m_i = int(row["month_num"]) - 1
            p_i = pair_idx[row["pair"]]
            hedged_fcy = float(row["hedged_fcy"])
            unhedged_fcy = float(row["unhedged_fcy"])
            locked_rate = float(row["forward_rate"])

            # Locked portion converts at forward rate; open portion floats at simulated spot
            hedged_paths += hedged_fcy * locked_rate + unhedged_fcy * sim_rates[:, m_i, p_i]

        hedged_exp = float(np.mean(hedged_paths))
        hedged_worst = float(np.percentile(hedged_paths, alpha_tail))
        hedged_cfar = max(0.0, hedged_exp - hedged_worst)
        reduction = max(0.0, unhedged_cfar - hedged_cfar)
        reduction_pct = (reduction / unhedged_cfar * 100.0) if unhedged_cfar > 0 else 0.0

        result.hedged_expected_zar = round(hedged_exp, 2)
        result.hedged_worst_case_zar = round(hedged_worst, 2)
        result.hedged_cfar_zar = round(hedged_cfar, 2)
        result.hedged_cfar_to_ebitda_pct = round(
            hedged_cfar / profile.projected_ebitda_zar * 100.0, 2
        )
        result.risk_reduction_zar = round(reduction, 2)
        result.risk_reduction_pct = round(reduction_pct, 1)
        result.hedged_paths_zar = hedged_paths

    return result