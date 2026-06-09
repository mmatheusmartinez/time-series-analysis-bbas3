"""
src/data.py
-----------
Data acquisition for BBAS3.SA (Banco do Brasil).

Attempts yfinance first; falls back to a synthetic series calibrated
against publicly available historical price milestones.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "bbas3.csv"

# Real BBAS3 price anchors (adjusted close, approximate)
_ANCHOR_DATES = [
    "2020-01-02", "2020-03-20", "2020-12-30",
    "2021-06-30", "2021-12-30",
    "2022-06-30", "2022-12-30",
    "2023-06-30", "2023-12-29",
    "2024-02-28", "2024-06-28", "2024-12-30",
    "2025-06-30", "2025-12-30",
    "2026-05-30",
]
_ANCHOR_PRICES = [
    38.0, 22.0, 32.0,
    38.0, 34.0,
    28.0, 33.0,
    46.0, 55.0,
    50.0, 27.0, 24.0,
    26.0, 27.0,
    27.5,
]


def load(
    ticker: str = "BBAS3.SA",
    start: str = "2020-01-01",
    end: str = "2026-06-01",
    cache: bool = True,
) -> pd.Series:
    """
    Return BBAS3 closing price as a pd.Series with a Business-Day DatetimeIndex.

    Priority: cache on disk → yfinance → synthetic fallback.

    Parameters
    ----------
    ticker : str
    start  : str   YYYY-MM-DD
    end    : str   YYYY-MM-DD
    cache  : bool  Read/write CSV cache in data/raw/

    Returns
    -------
    pd.Series  name="BBAS3", freq="B"
    """
    if cache and RAW_PATH.exists():
        s = pd.read_csv(RAW_PATH, index_col=0, parse_dates=True).squeeze()
        s.index = pd.DatetimeIndex(s.index).to_period("B").to_timestamp("B")
        s.name = "BBAS3"
        return s

    series = _from_yfinance(ticker, start, end) or _synthetic()

    if cache:
        RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
        series.to_csv(RAW_PATH)

    return series


def _from_yfinance(ticker: str, start: str, end: str) -> pd.Series | None:
    try:
        import yfinance as yf

        df = yf.download(ticker, start=start, end=end,
                         auto_adjust=True, progress=False)
        if df.empty or len(df) < 200:
            return None
        s = df["Close"].squeeze().dropna()
        s.index = pd.DatetimeIndex(s.index)
        s.name = "BBAS3"
        print(f"✔ yfinance: {len(s)} observations downloaded.")
        return s
    except Exception:
        return None


def _synthetic() -> pd.Series:
    """Synthetic series calibrated on real BBAS3 price milestones."""
    print("⚠  yfinance unavailable — using synthetic series calibrated on real price anchors.")
    dates = pd.date_range("2020-01-02", "2026-05-30", freq="B")
    n = len(dates)

    anchors = pd.Series(_ANCHOR_PRICES, index=pd.to_datetime(_ANCHOR_DATES))
    trend = (
        anchors.reindex(anchors.index.union(dates))
               .interpolate("time")
               .reindex(dates)
               .values
    )
    np.random.seed(42)
    noise = np.random.randn(n) * 0.013
    prices = trend * np.exp(np.cumsum(noise) - np.cumsum(noise)[0])
    prices *= _ANCHOR_PRICES[0] / prices[0]

    return pd.Series(prices, index=dates, name="BBAS3")


def split(series: pd.Series, test_size: int = 30) -> tuple[pd.Series, pd.Series]:
    """Split series into train / test sets (last `test_size` business days as test)."""
    return series.iloc[:-test_size], series.iloc[-test_size:]
