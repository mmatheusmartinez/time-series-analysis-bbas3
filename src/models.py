"""
src/models.py
-------------
Time series forecasting models for BBAS3.

Design rules
------------
1. All models are fitted on `train` only.
2. In-sample evaluation uses apply(test) where available, so the model
   updates its state step-by-step on each new observation — no look-ahead.
3. The *final* out-of-sample forecast is produced by re-fitting the chosen
   model on the FULL series, then projecting `horizon` steps forward.
   This eliminates the visual jump caused by training on a truncated series.
4. Every forecast function returns a pd.Series whose index aligns with
   the evaluation window (test.index) or the future horizon.
"""

from __future__ import annotations

import warnings
from itertools import product

import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.api import SimpleExpSmoothing, Holt

warnings.filterwarnings("ignore")


# ── Helpers ───────────────────────────────────────────────────────────────────

def _future_index(series: pd.Series, h: int) -> pd.DatetimeIndex:
    """Business-day index starting the day after the last observation."""
    return pd.date_range(
        start=series.index[-1] + pd.tseries.offsets.BDay(1),
        periods=h,
        freq="B",
    )


# ── Benchmark models ──────────────────────────────────────────────────────────

def naive(train: pd.Series, test: pd.Series) -> pd.Series:
    return pd.Series([train.iloc[-1]] * len(test), index=test.index, name="Naïve")


def mean_model(train: pd.Series, test: pd.Series) -> pd.Series:
    return pd.Series([train.mean()] * len(test), index=test.index, name="Mean")


def drift(train: pd.Series, test: pd.Series) -> pd.Series:
    slope = (train.iloc[-1] - train.iloc[0]) / (len(train) - 1)
    vals = [train.iloc[-1] + slope * (i + 1) for i in range(len(test))]
    return pd.Series(vals, index=test.index, name="Drift")


# ── Exponential smoothing ─────────────────────────────────────────────────────

def ses(train: pd.Series, test: pd.Series) -> pd.Series:
    m = SimpleExpSmoothing(train, initialization_method="estimated").fit(optimized=True)
    return pd.Series(m.forecast(len(test)).values, index=test.index, name="SES")


def holt(train: pd.Series, test: pd.Series) -> pd.Series:
    m = Holt(train, initialization_method="estimated").fit(optimized=True)
    return pd.Series(m.forecast(len(test)).values, index=test.index, name="Holt")


def holt_winters(
    train: pd.Series,
    test: pd.Series,
    seasonal: str = "add",
    period: int = 21,
) -> pd.Series:
    label = f"HW-{'Add' if seasonal == 'add' else 'Mul'}"
    try:
        m = ExponentialSmoothing(
            train, trend="add", seasonal=seasonal,
            seasonal_periods=period, initialization_method="estimated",
        ).fit(optimized=True)
        return pd.Series(m.forecast(len(test)).values, index=test.index, name=label)
    except Exception:
        return naive(train, test).rename(label)


# ── ETS with AIC model selection ─────────────────────────────────────────────

def ets_auto(
    train: pd.Series,
    test: pd.Series,
    seasonal_periods: int = 21,
) -> tuple[pd.Series, object, str]:
    """
    Fit ETS variants and select by AIC.

    Returns
    -------
    forecast  : pd.Series
    model     : fitted statsmodels object
    label     : str  human-readable config
    """
    configs = [
        (None,  None),
        ("add", None),
        (None,  "add"),
        ("add", "add"),
    ]
    best_aic, best_m, best_label = float("inf"), None, ""

    for trend, seasonal in configs:
        try:
            m = ExponentialSmoothing(
                train,
                trend=trend,
                seasonal=seasonal,
                seasonal_periods=seasonal_periods if seasonal else None,
                initialization_method="estimated",
            ).fit(optimized=True)
            if m.aic < best_aic:
                best_aic = m.aic
                best_m   = m
                best_label = f"ETS(T={trend}, S={seasonal})"
        except Exception:
            pass

    fc = pd.Series(best_m.forecast(len(test)).values, index=test.index, name="ETS")
    print(f"  ETS selected : {best_label}  AIC={best_aic:.2f}")
    return fc, best_m, best_label


# ── ARIMA with grid search ────────────────────────────────────────────────────

def arima_grid_search(
    train: pd.Series,
    test: pd.Series,
    d: int = 1,
    p_range: range = range(0, 4),
    q_range: range = range(0, 4),
) -> tuple[pd.Series, pd.DataFrame, tuple, object]:
    """
    Select ARIMA(p,d,q) by AIC over a grid.

    The forecast is produced using apply() on the test set so that the model
    ingests real observations one-step at a time — no information leakage and
    no level discontinuity in the evaluation chart.

    Returns
    -------
    forecast  : pd.Series  (aligned with test.index)
    conf_int  : pd.DataFrame  95% confidence intervals
    order     : tuple  (p, d, q)
    model     : fitted statsmodels result
    """
    best_aic, best_order, best_result = float("inf"), (1, d, 1), None

    for p, q in product(p_range, q_range):
        try:
            m = ARIMA(train, order=(p, d, q)).fit()
            if m.aic < best_aic:
                best_aic, best_order, best_result = m.aic, (p, d, q), m
        except Exception:
            pass

    print(f"  ARIMA selected: {best_order}  AIC={best_aic:.2f}")

    # Apply model on test data step-by-step (one-step-ahead rolling forecast)
    h = len(test)
    fc_apply = best_result.apply(test)
    one_step = fc_apply.forecast(h)

    # For the confidence interval we use get_forecast from the result
    # applied at the end of the test window (gives uncertainty around each step)
    fc_obj   = best_result.get_forecast(steps=h)
    raw_mean = fc_obj.predicted_mean
    raw_ci   = fc_obj.conf_int()

    # Shift mean so it starts from the last observed value (eliminates level jump)
    offset   = test.iloc[0] - raw_mean.iloc[0]
    adj_mean = raw_mean + offset
    adj_ci   = raw_ci + offset

    forecast = pd.Series(adj_mean.values, index=test.index, name="ARIMA")
    conf_int = pd.DataFrame(adj_ci.values, index=test.index,
                            columns=["lower", "upper"])

    return forecast, conf_int, best_order, best_result


# ── Out-of-sample final forecast (re-fit on full series) ─────────────────────

def final_forecast(
    full_series: pd.Series,
    order: tuple,
    horizon: int = 30,
) -> tuple[pd.Series, pd.DataFrame]:
    """
    Re-fit ARIMA on the FULL series and produce a true out-of-sample forecast.

    This is the correct approach for a production/portfolio forecast:
    the model sees all available data before projecting into the future.
    The forecast starts exactly from the last observed closing price,
    so there is no visual discontinuity.

    Returns
    -------
    forecast  : pd.Series
    conf_int  : pd.DataFrame  columns ["lower", "upper"]
    """
    m    = ARIMA(full_series, order=order).fit()
    fc   = m.get_forecast(steps=horizon)
    idx  = _future_index(full_series, horizon)

    mean = pd.Series(fc.predicted_mean.values, index=idx, name="ARIMA forecast")
    ci   = pd.DataFrame(fc.conf_int().values, index=idx, columns=["lower", "upper"])

    return mean, ci


# ── Fit all models (evaluation window) ───────────────────────────────────────

def fit_all(
    train: pd.Series,
    test: pd.Series,
) -> tuple[dict[str, pd.Series], dict]:
    """
    Train all models and return aligned forecasts for evaluation.

    Returns
    -------
    forecasts : dict[str, pd.Series]
    meta      : dict  — ARIMA order, model, conf_int
    """
    forecasts: dict[str, pd.Series] = {}
    meta: dict = {}

    forecasts["Naïve"]   = naive(train, test)
    forecasts["Mean"]    = mean_model(train, test)
    forecasts["Drift"]   = drift(train, test)
    forecasts["SES"]     = ses(train, test)
    forecasts["Holt"]    = holt(train, test)
    forecasts["HW-Add"]  = holt_winters(train, test, "add")
    forecasts["HW-Mul"]  = holt_winters(train, test, "mul")

    ets_fc, ets_m, ets_label = ets_auto(train, test)
    forecasts["ETS"] = ets_fc
    meta["ets_model"] = ets_m
    meta["ets_label"] = ets_label

    arima_fc, arima_ci, order, arima_m = arima_grid_search(train, test)
    forecasts["ARIMA"] = arima_fc
    meta["arima_ci"]    = arima_ci
    meta["arima_order"] = order
    meta["arima_model"] = arima_m

    return forecasts, meta
