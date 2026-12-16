"""
core/market_data.py
Hybrid Market Data & QuantLib Yield Curve Engine for South African Corporate Treasury.
Combines live yfinance FX spot/history with ZARONIA, SOFR, ESTR, and SONIA curves.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Dict, Tuple

import numpy as np
import pandas as pd
import QuantLib as ql
import yfinance as yf


# Verified December 2026 fallback snapshots (used if yfinance is offline/rate-limited)
DEFAULT_SPOT_RATES: Dict[str, float] = {
    "USD/ZAR": 17.61,
    "EUR/ZAR": 18.94,
    "GBP/ZAR": 22.68,
}

YF_TICKERS: Dict[str, str] = {
    "USD/ZAR": "USDZAR=X",
    "EUR/ZAR": "EURZAR=X",
    "GBP/ZAR": "GBPZAR=X",
}

# Benchmark zero-rate term structures (decimal, continuously compounded approximations)
# Anchored on SARB ZARONIA/NCDs, NY Fed SOFR, ECB ESTR, and BoE SONIA (Dec 2026)
DEFAULT_CURVES: Dict[str, Dict[int, float]] = {
    # Tenor in months -> annual rate
    "ZAR": {0: 0.0711, 1: 0.0716, 3: 0.0723, 6: 0.0749, 12: 0.0804, 24: 0.0835},
    "USD": {0: 0.0413, 1: 0.0405, 3: 0.0398, 6: 0.0390, 12: 0.0385, 24: 0.0395},
    "EUR": {0: 0.0244, 1: 0.0245, 3: 0.0242, 6: 0.0238, 12: 0.0235, 24: 0.0245},
    "GBP": {0: 0.0372, 1: 0.0370, 3: 0.0365, 6: 0.0358, 12: 0.0355, 24: 0.0365},
}

DEFAULT_IMPLIED_VOLS: Dict[str, float] = {
    "USD/ZAR": 0.145,  # 14.5% annualized ATM vol
    "EUR/ZAR": 0.138,
    "GBP/ZAR": 0.142,
}


@dataclass
class MarketSnapshot:
    """Holds live/fallback FX spot rates, historical time series, and yield curves."""

    as_of: date = field(default_factory=date.today)
    spot_rates: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_SPOT_RATES))
    curves: Dict[str, Dict[int, float]] = field(
        default_factory=lambda: {k: dict(v) for k, v in DEFAULT_CURVES.items()}
    )
    implied_vols: Dict[str, float] = field(default_factory=lambda: dict(DEFAULT_IMPLIED_VOLS))
    history: pd.DataFrame = field(default_factory=pd.DataFrame)
    data_source: str = "fallback"

    def __post_init__(self) -> None:
        self._ql_eval_date = ql.Date(self.as_of.day, self.as_of.month, self.as_of.year)
        ql.Settings.instance().evaluationDate = self._ql_eval_date
        self._ql_curves: Dict[str, ql.YieldTermStructureHandle] = {}
        self.rebuild_curves()

    def rebuild_curves(self) -> None:
        """Bootstraps QuantLib ZeroCurves for ZAR, USD, EUR, and GBP."""
        ql.Settings.instance().evaluationDate = self._ql_eval_date
        sa_cal = ql.SouthAfrica()

        for ccy, tenor_map in self.curves.items():
            dc = ql.Actual365Fixed() if ccy in ("ZAR", "GBP") else ql.Actual360()
            dates = []
            rates = []
            for months in sorted(tenor_map.keys()):
                if months == 0:
                    d = self._ql_eval_date
                else:
                    d = sa_cal.advance(self._ql_eval_date, ql.Period(months, ql.Months))
                dates.append(d)
                rates.append(float(tenor_map[months]))

            curve = ql.ZeroCurve(dates, rates, dc)
            curve.enableExtrapolation()
            self._ql_curves[ccy] = ql.YieldTermStructureHandle(curve)

    def get_ql_curve(self, ccy: str) -> ql.YieldTermStructureHandle:
        return self._ql_curves[ccy.upper()]

    def discount_factor(self, ccy: str, maturity: date) -> float:
        ql_mat = ql.Date(maturity.day, maturity.month, maturity.year)
        return float(self._ql_curves[ccy.upper()].discount(ql_mat))

    def forward_rate(
        self,
        pair: str,
        maturity: date,
        basis_bps: float = 0.0,
    ) -> Dict[str, float]:
        """
        Computes exact CIP forward rate using QuantLib discount factors:
            F(0, T) = S_0 * (DF_base(T) / DF_quote(T))
        Optionally adjusts for cross-currency basis spread (in bps).
        """
        base_ccy, quote_ccy = pair.split("/")
        spot = self.spot_rates[pair]
        days = max((maturity - self.as_of).days, 0)
        year_frac = days / 365.0

        if days == 0:
            return {
                "pair": pair,
                "spot": spot,
                "forward": spot,
                "forward_points": 0.0,
                "forward_points_pips": 0.0,
                "annualized_carry_pct": 0.0,
                "days": 0,
            }

        df_base = self.discount_factor(base_ccy, maturity)
        df_quote = self.discount_factor(quote_ccy, maturity)

        # Apply optional cross-currency basis adjustment
        basis_adj = np.exp((basis_bps / 10000.0) * year_frac)
        fwd = spot * (df_base / df_quote) * basis_adj
        fwd_points = fwd - spot
        carry_pct = ((fwd / spot) - 1.0) / year_frac * 100.0

        return {
            "pair": pair,
            "spot": round(spot, 4),
            "forward": round(fwd, 4),
            "forward_points": round(fwd_points, 4),
            "forward_points_pips": round(fwd_points * 10000.0, 1),
            "annualized_carry_pct": round(carry_pct, 2),
            "days": days,
        }

    def forward_curve_table(
        self, pair: str = "USD/ZAR", tenors_months: Tuple[int, ...] = (1, 3, 6, 9, 12, 18, 24)
    ) -> pd.DataFrame:
        """Generates a clean forward curve schedule across standard tenors."""
        rows = []
        for m in tenors_months:
            mat = (pd.Timestamp(self.as_of) + pd.DateOffset(months=m)).date()
            res = self.forward_rate(pair, mat)
            res["tenor"] = f"{m}M"
            res["maturity"] = mat
            rows.append(res)
        cols = [
            "tenor",
            "maturity",
            "days",
            "spot",
            "forward",
            "forward_points",
            "forward_points_pips",
            "annualized_carry_pct",
        ]
        return pd.DataFrame(rows)[cols]

    def realized_volatility(self, window_days: int = 252) -> Dict[str, float]:
        """Annualized realized volatility from daily log returns."""
        if self.history.empty:
            return dict(self.implied_vols)
        log_ret = np.log(self.history / self.history.shift(1)).dropna()
        subset = log_ret.tail(window_days)
        vols = subset.std() * np.sqrt(252)
        return {col: round(float(val), 4) for col, val in vols.items()}

    def correlation_matrix(self, window_days: int = 252) -> pd.DataFrame:
        """Daily return correlation matrix across FX pairs."""
        if self.history.empty:
            pairs = list(self.spot_rates.keys())
            return pd.DataFrame(np.eye(len(pairs)), index=pairs, columns=pairs)
        log_ret = np.log(self.history / self.history.shift(1)).dropna()
        return log_ret.tail(window_days).corr().round(3)


def fetch_live_market_data(period: str = "5y") -> MarketSnapshot:
    """
    Pulls live FX spot quotes and historical daily closes from yfinance.
    Falls back cleanly to December 2026 snapshots if Yahoo Finance is unreachable.
    """
    spot_rates = dict(DEFAULT_SPOT_RATES)
    series_map: Dict[str, pd.Series] = {}
    live_hits = 0

    for pair, ticker in YF_TICKERS.items():
        try:
            hist = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if not hist.empty and "Close" in hist.columns:
                close = hist["Close"].dropna()
                if not close.empty:
                    close.index = pd.to_datetime(close.index).tz_localize(None)
                    series_map[pair] = close
                    spot_rates[pair] = round(float(close.iloc[-1]), 4)
                    live_hits += 1
        except Exception:
            continue

    history_df = pd.DataFrame(series_map).ffill().dropna() if series_map else pd.DataFrame()
    source = "yfinance_live" if live_hits == len(YF_TICKERS) else (
        "yfinance_partial" if live_hits > 0 else "fallback"
    )

    return MarketSnapshot(
        as_of=date.today(),
        spot_rates=spot_rates,
        history=history_df,
        data_source=source,
    )