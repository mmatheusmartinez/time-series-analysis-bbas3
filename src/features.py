"""
src/features.py
---------------
Feature engineering and stationarity diagnostics for BBAS3.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import adfuller, kpss


# ── Transformations ───────────────────────────────────────────────────────────

def log_returns(series: pd.Series) -> pd.Series:
    """Daily log returns."""
    return np.log(series / series.shift(1)).dropna().rename("log_return")


def rolling_volatility(series: pd.Series, window: int = 21) -> pd.Series:
    """Annualised historical volatility (rolling window of business days)."""
    ret = log_returns(series)
    return (ret.rolling(window).std() * np.sqrt(252) * 100).rename(f"vol_{window}d_%")


def moving_averages(series: pd.Series, windows: list[int] | None = None) -> pd.DataFrame:
    windows = windows or [21, 63, 126]
    return pd.concat({f"MA{w}": series.rolling(w).mean() for w in windows}, axis=1)


# ── Stationarity tests ────────────────────────────────────────────────────────

def _adf(series: pd.Series) -> dict:
    stat, p, *_ = adfuller(series.dropna(), autolag="AIC")
    return {"stat": round(stat, 4), "p-value": round(p, 4), "stationary": p < 0.05}


def _kpss(series: pd.Series) -> dict:
    try:
        stat, p, *_ = kpss(series.dropna(), regression="c", nlags="auto")
        return {"stat": round(stat, 4), "p-value": round(p, 4), "stationary": p > 0.05}
    except Exception:
        return {"stat": None, "p-value": None, "stationary": None}


def stationarity_report(series: pd.Series) -> pd.DataFrame:
    """
    ADF + KPSS on level, first difference, and log returns.

    Returns
    -------
    pd.DataFrame  — one row per transformation
    """
    candidates = {
        "Level (price)":   series,
        "1st Difference":  series.diff().dropna(),
        "Log Return":      log_returns(series),
    }
    rows = []
    for label, s in candidates.items():
        a, k = _adf(s), _kpss(s)
        rows.append({
            "Series":      label,
            "ADF stat":    a["stat"],
            "ADF p":       a["p-value"],
            "ADF H0 rej.": "✔ stationary" if a["stationary"] else "✗ non-stationary",
            "KPSS stat":   k["stat"] if k["stat"] else "—",
            "KPSS p":      k["p-value"] if k["p-value"] else "—",
            "KPSS H0 acc.":("✔ stationary" if k["stationary"] else "✗ non-stationary")
                            if k["stationary"] is not None else "—",
            "Conclusion":  (
                "I(0) — stationary"
                if a["stationary"] and k["stationary"]
                else "I(1) — needs differencing"
                if not a["stationary"] and not k["stationary"]
                else "Ambiguous"
            ),
        })
    return pd.DataFrame(rows)
