"""
run.py
------
BBAS3 Time Series Analysis — Main Pipeline

Usage
-----
    python run.py                   # defaults: 30-day test window
    python run.py --horizon 60      # custom test window
    python run.py --no-cache        # force re-download from yfinance
    python run.py --help
"""

import argparse
from pathlib import Path

from src.data import load, split
from src.features import stationarity_report
from src.models import fit_all
from src.evaluation import ranking, residual_diagnostics
from src.visualization import (
    plot_overview,
    plot_eda,
    plot_stationarity,
    plot_decomposition,
    plot_model_comparison,
    plot_arima_diagnostics,
    plot_final_forecast,
)

FIGURES = Path("outputs/figures")
REPORTS = Path("outputs/reports")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="BBAS3 Time Series Pipeline")
    p.add_argument("--horizon", type=int, default=30,
                   help="Test window in business days (default: 30)")
    p.add_argument("--no-cache", action="store_true",
                   help="Force re-download from yfinance")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    print("=" * 62)
    print("  BBAS3 — Time Series Analysis Pipeline")
    print("  Banco do Brasil S.A.  |  MBA USP ESALQ")
    print("=" * 62)

    # ── 1. Data ───────────────────────────────────────────────────────────────
    print("\n[1/7] Loading data...")
    series = load(cache=not args.no_cache)
    print(f"  Period   : {series.index[0].date()} → {series.index[-1].date()}")
    print(f"  Obs.     : {len(series)}")
    print(f"  Last close: R$ {series.iloc[-1]:.2f}")

    # ── 2. Exploratory analysis ───────────────────────────────────────────────
    print("\n[2/7] Exploratory analysis...")
    plot_overview(series, FIGURES)
    plot_eda(series, FIGURES)

    # ── 3. Stationarity ───────────────────────────────────────────────────────
    print("\n[3/7] Stationarity tests...")
    plot_stationarity(series, FIGURES)
    stat_df = stationarity_report(series)
    print(stat_df.to_string(index=False))
    stat_df.to_csv(REPORTS / "stationarity.csv", index=False)
    print(f"\n  Key finding: price is I(1) — ARIMA uses d=1.")

    # ── 4. Decomposition ──────────────────────────────────────────────────────
    print("\n[4/7] Classical decomposition...")
    plot_decomposition(series, FIGURES)

    # ── 5. Model evaluation ───────────────────────────────────────────────────
    print(f"\n[5/7] Training & evaluating models (test window: {args.horizon}d)...")
    train, test = split(series, test_size=args.horizon)
    print(f"  Train : {train.index[0].date()} → {train.index[-1].date()}  ({len(train)} obs.)")
    print(f"  Test  : {test.index[0].date()}  → {test.index[-1].date()}   ({len(test)} obs.)")

    forecasts, meta = fit_all(train, test)

    # ── 6. Ranking & comparison chart ────────────────────────────────────────
    print("\n[6/7] Ranking models...")
    rank_df = ranking(test, forecasts)
    plot_model_comparison(train, test, forecasts, meta, rank_df, FIGURES)
    rank_df.to_csv(REPORTS / "model_ranking.csv", index=False)

    print("\n  ┌" + "─" * 57 + "┐")
    print(  "  │         MODEL RANKING — BBAS3                          │")
    print(  "  ├" + "─" * 57 + "┤")
    for _, row in rank_df.iterrows():
        print(f"  │  {row['Model']:<22}  MAPE={row['MAPE%']:5.2f}%  "
              f"RMSE=R${row['RMSE']:5.2f}  U2={row['Theil-U2']:.2f}  │")
    print("  └" + "─" * 57 + "┘")

    # ── 7. ARIMA diagnostics + final forecast ─────────────────────────────────
    print("\n[7/7] ARIMA diagnostics & final out-of-sample forecast...")

    order = meta["arima_order"]
    residual_diagnostics(meta["arima_model"])
    plot_arima_diagnostics(meta["arima_model"], order, FIGURES)

    # Re-fit on full series → no level jump
    df_fc = plot_final_forecast(series, order, FIGURES, horizon=args.horizon)
    df_fc.to_csv(REPORTS / "forecast.csv", index=False)
    print(f"\n  Forecast CSV saved → {REPORTS / 'forecast.csv'}")

    print("\n" + "=" * 62)
    print("  Pipeline complete.")
    print(f"  Charts  → {FIGURES.resolve()}")
    print(f"  Reports → {REPORTS.resolve()}")
    print("=" * 62)


if __name__ == "__main__":
    main()
