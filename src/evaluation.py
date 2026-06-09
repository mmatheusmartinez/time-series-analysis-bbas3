"""
src/evaluation.py
-----------------
Accuracy metrics, model ranking, and residual diagnostics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_absolute_percentage_error,
)
from statsmodels.stats.diagnostic import acorr_ljungbox


# ── Metrics ───────────────────────────────────────────────────────────────────

def theil_u2(actual: np.ndarray, forecast: np.ndarray) -> float:
    """
    Theil's U2 coefficient.
    U2 < 1  →  model beats the naïve random walk.
    U2 = 1  →  model equivalent to naïve.
    U2 > 1  →  naïve is better.
    """
    num = np.sqrt(np.mean(((forecast[1:] - actual[1:]) / (actual[:-1] + 1e-12)) ** 2))
    den = np.sqrt(np.mean(((actual[1:] - actual[:-1])  / (actual[:-1] + 1e-12)) ** 2))
    return num / (den + 1e-12)


def compute_metrics(actual: np.ndarray, forecast: np.ndarray, name: str) -> dict:
    a, f = np.asarray(actual, float), np.asarray(forecast, float)
    return {
        "Model":    name,
        "ME":       float(np.mean(a - f)),
        "MAE":      float(mean_absolute_error(a, f)),
        "RMSE":     float(np.sqrt(mean_squared_error(a, f))),
        "MPE%":     float(np.mean((a - f) / (a + 1e-12)) * 100),
        "MAPE%":    float(mean_absolute_percentage_error(a, f) * 100),
        "Theil-U2": float(theil_u2(a, f)),
    }


def ranking(
    test: pd.Series,
    forecasts: dict[str, pd.Series],
    sort_by: str = "MAPE%",
) -> pd.DataFrame:
    rows = [
        compute_metrics(test.values, fc.values, name)
        for name, fc in forecasts.items()
    ]
    df = pd.DataFrame(rows).sort_values(sort_by).reset_index(drop=True)
    df.index += 1
    return df


# ── Residual diagnostics ──────────────────────────────────────────────────────

def residual_diagnostics(model, verbose: bool = True) -> dict:
    """
    Run Ljung-Box and Shapiro-Wilk on model residuals.

    Returns dict with test statistics.
    """
    resid = model.resid.dropna()

    lb = acorr_ljungbox(resid, lags=[10, 20], return_df=True)
    sw_stat, sw_p = stats.shapiro(resid[:5000])

    result = {
        "ljung_box":  lb,
        "shapiro_w":  sw_stat,
        "shapiro_p":  sw_p,
        "residuals":  resid,
    }

    if verbose:
        print("\n  ── Residual Diagnostics ──────────────────────────────")
        print(f"  Shapiro-Wilk : W={sw_stat:.4f}  p={sw_p:.4f}")
        note = "normal" if sw_p > 0.05 else "non-normal (expected for financial returns)"
        print(f"  Residuals appear {note}.")
        print(f"\n  Ljung-Box:\n{lb[['lb_stat','lb_pvalue']].to_string()}")
        if lb['lb_pvalue'].min() > 0.05:
            print("  → No significant autocorrelation in residuals ✔")
        else:
            print("  → Residual autocorrelation detected — consider higher order.")

    return result
