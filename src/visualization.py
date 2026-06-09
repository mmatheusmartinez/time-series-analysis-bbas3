"""
src/visualization.py
--------------------
Publication-quality charts for the BBAS3 time series project.

Key fix vs previous version
----------------------------
`plot_final_forecast()` now uses `final_forecast()` which re-fits the model
on the FULL series before projecting forward. This means:
  - The forecast line starts exactly at the last observed closing price.
  - There is no level discontinuity between the historical chart and the
    forecast, because the model has seen all data points.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf, pacf

# ── Colour palette ────────────────────────────────────────────────────────────
NAVY   = "#1D3557"
BLUE   = "#2A6CF0"
GREEN  = "#2DC653"
RED    = "#E63946"
AMBER  = "#F4A261"
STEEL  = "#8D99AE"
PURPLE = "#7B2D8B"
TEAL   = "#264653"

MODEL_COLOURS = [BLUE, GREEN, AMBER, RED, PURPLE, "#E07A5F", TEAL, "#A8DADC"]

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor":   "white",
    "axes.edgecolor":   "#CCCCCC",
    "axes.grid":        True,
    "grid.color":       "#EEEEEE",
    "grid.linewidth":   0.7,
    "font.family":      "DejaVu Sans",
    "font.size":        10,
    "axes.titlesize":   11,
    "axes.titleweight": "bold",
    "axes.titlepad":    10,
    "xtick.labelsize":  8,
    "ytick.labelsize":  8,
})


def _save(fig: Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  ✔  {path.name}")


# ── 01  Price · Returns · Volatility ─────────────────────────────────────────

def plot_overview(series: pd.Series, out: Path) -> None:
    from src.features import log_returns, rolling_volatility, moving_averages

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    fig.suptitle("BBAS3 — Price, Daily Returns & Historical Volatility",
                 fontsize=13, fontweight="bold", color=NAVY, y=1.01)

    # Panel 1 — price + moving averages
    mms = moving_averages(series)
    ax = axes[0]
    ax.plot(series.index, series, color=NAVY, lw=1.3, label="Close price")
    ax.fill_between(series.index, series, series.min() * 0.95,
                    alpha=0.07, color=NAVY)
    colours = [BLUE, AMBER, GREEN]
    for col, c in zip(mms.columns, colours):
        ax.plot(mms.index, mms[col], color=c, lw=1.1, ls="--", label=col, alpha=0.85)
    ax.set_title("Closing Price (BRL) with Moving Averages")
    ax.set_ylabel("BRL (R$)")
    ax.legend(loc="upper right", fontsize=8)

    # Panel 2 — log returns
    ret = log_returns(series) * 100
    ax2 = axes[1]
    ax2.bar(ret.index, ret,
            color=np.where(ret >= 0, BLUE, RED), width=0.8, alpha=0.7)
    ax2.axhline(0, color=STEEL, lw=0.8)
    ax2.set_title("Daily Log Returns (%)")
    ax2.set_ylabel("%")

    # Panel 3 — annualised volatility
    vol = rolling_volatility(series, 21)
    ax3 = axes[2]
    ax3.plot(vol.index, vol, color=AMBER, lw=1.2)
    ax3.fill_between(vol.index, vol, 0, alpha=0.15, color=AMBER)
    ax3.set_title("Annualised Historical Volatility — 21-day Rolling Window")
    ax3.set_ylabel("% p.a.")
    ax3.set_xlabel("Date")

    plt.tight_layout()
    _save(fig, out / "01_overview.png")


# ── 02  EDA ───────────────────────────────────────────────────────────────────

def plot_eda(series: pd.Series, out: Path) -> None:
    from src.features import log_returns

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle("BBAS3 — Exploratory Data Analysis",
                 fontsize=13, fontweight="bold", color=NAVY)

    # Return distribution
    ret = log_returns(series) * 100
    ax = axes[0, 0]
    ax.hist(ret, bins=60, color=BLUE, edgecolor="white", alpha=0.8, density=True)
    xk = np.linspace(ret.min(), ret.max(), 300)
    ax.plot(xk, stats.gaussian_kde(ret)(xk), color=NAVY, lw=1.8, label="KDE")
    ax.plot(xk, stats.norm.pdf(xk, ret.mean(), ret.std()),
            color=RED, lw=1.4, ls="--", label="Normal")
    ax.axvline(0, color=STEEL, lw=0.8)
    ax.set_title("Distribution of Daily Log Returns (%)")
    ax.set_xlabel("%")
    ax.legend(fontsize=8)

    # Annual boxplot
    df_yr = pd.DataFrame({"price": series, "year": series.index.year})
    years = sorted(df_yr["year"].unique())
    bp = axes[0, 1].boxplot(
        [df_yr[df_yr["year"] == y]["price"].values for y in years],
        patch_artist=True, medianprops=dict(color="white", lw=1.5),
    )
    for patch in bp["boxes"]:
        patch.set_facecolor(NAVY)
        patch.set_alpha(0.7)
    axes[0, 1].set_xticklabels(years)
    axes[0, 1].set_title("Annual Price Distribution (Box-Plot)")
    axes[0, 1].set_ylabel("R$")

    # ACF of level prices
    nlags = 40
    acf_v, ci = acf(series, nlags=nlags, alpha=0.05, fft=True)
    lags = np.arange(len(acf_v))
    axes[1, 0].bar(lags, acf_v, color=BLUE, alpha=0.7, width=0.7)
    axes[1, 0].fill_between(lags, ci[:, 0] - acf_v, ci[:, 1] - acf_v,
                             alpha=0.2, color=AMBER)
    axes[1, 0].axhline(0, color=STEEL, lw=0.8)
    axes[1, 0].set_title("ACF — Closing Price (persistent, confirms I(1))")
    axes[1, 0].set_xlabel("Lag")
    axes[1, 0].set_ylabel("Autocorrelation")

    # PACF of first difference
    diff = series.diff().dropna()
    pacf_v, ci_p = pacf(diff, nlags=nlags, alpha=0.05)
    lags_p = np.arange(len(pacf_v))
    axes[1, 1].bar(lags_p, pacf_v, color=NAVY, alpha=0.7, width=0.7)
    axes[1, 1].fill_between(lags_p, ci_p[:, 0] - pacf_v, ci_p[:, 1] - pacf_v,
                             alpha=0.2, color=AMBER)
    axes[1, 1].axhline(0, color=STEEL, lw=0.8)
    axes[1, 1].set_title("PACF — First Difference (used to identify AR order)")
    axes[1, 1].set_xlabel("Lag")

    plt.tight_layout()
    _save(fig, out / "02_eda.png")


# ── 03  Stationarity summary chart ───────────────────────────────────────────

def plot_stationarity(series: pd.Series, out: Path) -> None:
    from src.features import log_returns

    diff   = series.diff().dropna()
    logret = log_returns(series)

    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=False)
    fig.suptitle(
        "BBAS3 — Stationarity Analysis\n"
        "Level: I(1) non-stationary  |  1st Diff & Log Return: I(0) stationary",
        fontsize=12, fontweight="bold", color=NAVY,
    )

    specs = [
        (series, "Level Price (R$) — ADF p=0.79 — Non-stationary",  NAVY,  "R$"),
        (diff,   "1st Difference — ADF p≈0.00 — Stationary ✔",     BLUE,  "ΔR$"),
        (logret, "Log Return — ADF p≈0.00 — Stationary ✔",          GREEN, "%"),
    ]
    for ax, (s, title, colour, ylabel) in zip(axes, specs):
        ax.plot(s.index, s, color=colour, lw=0.9, alpha=0.85)
        ax.axhline(0, color=STEEL, lw=0.7)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(ylabel)

    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    _save(fig, out / "03_stationarity.png")


# ── 04  Classical decomposition ──────────────────────────────────────────────

def plot_decomposition(series: pd.Series, out: Path) -> None:
    weekly = series.resample("W").last().dropna()
    decomp = seasonal_decompose(weekly, model="multiplicative", period=52)

    components = [decomp.observed, decomp.trend, decomp.seasonal, decomp.resid]
    labels     = ["Observed", "Trend", "Seasonality", "Residual"]
    colours    = [NAVY, BLUE, GREEN, AMBER]

    fig, axes = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
    fig.suptitle(
        "BBAS3 — Classical Multiplicative Decomposition (weekly, period=52)",
        fontsize=12, fontweight="bold", color=NAVY,
    )
    for ax, comp, colour, label in zip(axes, components, colours, labels):
        ax.plot(comp, color=colour, lw=1.2)
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(label, fontsize=10)
    axes[-1].set_xlabel("Date")
    plt.tight_layout()
    _save(fig, out / "04_decomposition.png")


# ── 05  Model comparison ──────────────────────────────────────────────────────

def plot_model_comparison(
    train: pd.Series,
    test: pd.Series,
    forecasts: dict[str, pd.Series],
    meta: dict,
    rank_df: pd.DataFrame,
    out: Path,
) -> None:
    fig = plt.figure(figsize=(16, 13))
    gs  = gridspec.GridSpec(3, 2, figure=fig, hspace=0.48, wspace=0.32)

    # ── Top panel: all forecasts vs actual ───────────────────────────────────
    ax_main = fig.add_subplot(gs[0, :])
    lookback = train.iloc[-60:]
    ax_main.plot(lookback.index, lookback, color=STEEL, lw=1.1,
                 ls="--", label="Training history (60d)", alpha=0.7)
    ax_main.plot(test.index, test, color=NAVY, lw=2.2, label="Actual (test)")

    for (name, fc), colour in zip(forecasts.items(), MODEL_COLOURS):
        ax_main.plot(fc.index, fc, color=colour, lw=1.1, ls="--",
                     alpha=0.85, label=name)

    if "arima_ci" in meta:
        ci = meta["arima_ci"]
        ax_main.fill_between(ci.index, ci["lower"], ci["upper"],
                             alpha=0.10, color=RED, label="ARIMA CI 95%")

    # Vertical separator between train and test
    ax_main.axvline(test.index[0], color=STEEL, lw=1, ls=":")
    ax_main.set_title(
        "All Models vs Actual — Evaluation Window (30 Business Days)",
        color=NAVY,
    )
    ax_main.set_ylabel("R$")
    ax_main.legend(fontsize=7, ncol=5, loc="upper left",
                   framealpha=0.9, edgecolor="#CCCCCC")

    # ── MAPE bar chart ────────────────────────────────────────────────────────
    bar_colours = [GREEN if i == 0 else NAVY for i in range(len(rank_df))]
    ax_mape = fig.add_subplot(gs[1, 0])
    b = ax_mape.barh(rank_df["Model"], rank_df["MAPE%"],
                     color=bar_colours, alpha=0.85)
    ax_mape.bar_label(b, fmt="%.2f%%", padding=4, fontsize=8)
    ax_mape.set_title("MAPE by Model (lower is better)")
    ax_mape.set_xlabel("MAPE (%)")
    ax_mape.invert_yaxis()

    # ── RMSE bar chart ────────────────────────────────────────────────────────
    ax_rmse = fig.add_subplot(gs[1, 1])
    b2 = ax_rmse.barh(rank_df["Model"], rank_df["RMSE"],
                      color=bar_colours, alpha=0.85)
    ax_rmse.bar_label(b2, fmt="R$ %.2f", padding=4, fontsize=8)
    ax_rmse.set_title("RMSE by Model (R$)")
    ax_rmse.invert_yaxis()

    # ── Residuals of best model ───────────────────────────────────────────────
    best_name = rank_df.iloc[0]["Model"]
    best_fc   = forecasts[best_name]
    resid     = test - best_fc

    ax_res = fig.add_subplot(gs[2, 0])
    ax_res.bar(test.index, resid,
               color=np.where(resid >= 0, BLUE, RED), alpha=0.8, width=0.8)
    ax_res.axhline(0, color=STEEL, lw=1)
    ax_res.set_title(f"Residuals — {best_name} (best model)")
    ax_res.set_ylabel("R$")

    # ── Theil-U2 chart ────────────────────────────────────────────────────────
    ax_th = fig.add_subplot(gs[2, 1])
    ax_th.barh(rank_df["Model"], rank_df["Theil-U2"],
               color=bar_colours, alpha=0.85)
    ax_th.axvline(1.0, color=RED, lw=1.2, ls="--", label="Naïve baseline (U2=1)")
    ax_th.set_title("Theil-U2  (< 1 beats random walk)")
    ax_th.set_xlabel("Theil-U2")
    ax_th.legend(fontsize=8)
    ax_th.invert_yaxis()

    fig.suptitle(
        "BBAS3 — Full Model Comparison | Evaluation Window: 30 Business Days",
        fontsize=13, fontweight="bold", color=NAVY, y=1.01,
    )
    _save(fig, out / "05_model_comparison.png")


# ── 06  ARIMA diagnostics ─────────────────────────────────────────────────────

def plot_arima_diagnostics(model, order: tuple, out: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle(f"BBAS3 — ARIMA{order} Residual Diagnostics",
                 fontsize=12, fontweight="bold", color=NAVY)

    resid = model.resid.dropna()

    # Residuals over time
    axes[0, 0].plot(resid.index, resid, color=NAVY, lw=0.9, alpha=0.8)
    axes[0, 0].axhline(0, color=STEEL, lw=0.8)
    axes[0, 0].set_title("Residuals over Time")

    # Histogram + normal overlay
    axes[0, 1].hist(resid, bins=55, color=BLUE, edgecolor="white",
                    density=True, alpha=0.8)
    xn = np.linspace(resid.min(), resid.max(), 250)
    axes[0, 1].plot(xn, stats.norm.pdf(xn, resid.mean(), resid.std()),
                    color=RED, lw=1.6, label="Normal PDF")
    axes[0, 1].set_title("Residual Distribution vs Normal")
    axes[0, 1].legend(fontsize=8)

    # ACF of residuals
    plot_acf(resid, lags=30, ax=axes[1, 0], color=BLUE, zero=False)
    axes[1, 0].set_title("ACF of Residuals")

    # Q-Q plot
    (osm, osr), (slope, intercept, r) = stats.probplot(resid)
    axes[1, 1].scatter(osm, osr, color=BLUE, s=12, alpha=0.7)
    axes[1, 1].plot(osm, slope * np.asarray(osm) + intercept,
                    color=RED, lw=1.5, label=f"R²={r**2:.4f}")
    axes[1, 1].set_title("Q-Q Plot")
    axes[1, 1].set_xlabel("Theoretical Quantiles")
    axes[1, 1].legend(fontsize=8)

    plt.tight_layout()
    _save(fig, out / "06_arima_diagnostics.png")


# ── 07  Final out-of-sample forecast ─────────────────────────────────────────

def plot_final_forecast(
    full_series: pd.Series,
    order: tuple,
    out: Path,
    horizon: int = 30,
    lookback: int = 120,
) -> pd.DataFrame:
    """
    Re-fit ARIMA on the full series and plot a clean out-of-sample forecast.

    The model is trained on ALL available data before forecasting, so the
    forecast line begins exactly at the last observed closing price with no
    level discontinuity.
    """
    from src.models import final_forecast

    mean, ci = final_forecast(full_series, order, horizon)

    fig, ax = plt.subplots(figsize=(14, 6))

    hist = full_series.iloc[-lookback:]
    ax.plot(hist.index, hist, color=NAVY, lw=1.5, label=f"History ({lookback}d)")

    # Bridge line connecting last historical point to first forecast point
    bridge_x = [hist.index[-1], mean.index[0]]
    bridge_y = [hist.iloc[-1],  mean.iloc[0]]
    ax.plot(bridge_x, bridge_y, color=BLUE, lw=1.5, ls="--", alpha=0.6)

    ax.plot(mean.index, mean, color=BLUE, lw=2.0, marker="o",
            markersize=3.5, label=f"ARIMA{order} forecast ({horizon}d)")
    ax.fill_between(mean.index, ci["lower"], ci["upper"],
                    alpha=0.13, color=BLUE, label="95% Confidence Interval")

    ax.axvline(full_series.index[-1], color=STEEL, lw=1, ls=":")

    last_price = full_series.iloc[-1]
    ax.annotate(
        f"Last close\nR$ {last_price:.2f}",
        xy=(full_series.index[-1], last_price),
        xytext=(-90, 22), textcoords="offset points",
        fontsize=8, color=NAVY,
        arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.8),
    )
    ax.annotate(
        f"Forecast ({horizon}d)\nR$ {mean.iloc[-1]:.2f}",
        xy=(mean.index[-1], mean.iloc[-1]),
        xytext=(10, 22), textcoords="offset points",
        fontsize=8, color=BLUE,
        arrowprops=dict(arrowstyle="->", color=STEEL, lw=0.8),
    )

    ax.set_title(
        f"BBAS3 — {horizon}-Business-Day Forecast | ARIMA{order} (re-fitted on full series)",
        fontsize=12, fontweight="bold", color=NAVY,
    )
    ax.set_ylabel("R$")
    ax.set_xlabel("Date")
    ax.legend(fontsize=9, framealpha=0.9)

    _save(fig, out / "07_final_forecast.png")

    df_out = pd.DataFrame({
        "date":     mean.index.strftime("%Y-%m-%d"),
        "forecast": mean.values.round(4),
        "ci_lower": ci["lower"].values.round(4),
        "ci_upper": ci["upper"].values.round(4),
    })
    return df_out
