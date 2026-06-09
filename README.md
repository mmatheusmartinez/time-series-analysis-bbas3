# 📈 BBAS3 — Time Series Analysis & Forecasting

<p align="center">
  <img src="outputs/figures/07_final_forecast.png" width="820"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/statsmodels-0.14-informational"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.4-orange"/>
  <img src="https://img.shields.io/badge/license-MIT-green"/>
  <img src="https://img.shields.io/github/actions/workflow/status/SEU_USER/bbas3-time-series/ci.yml?label=CI"/>
</p>

> End-to-end time series analysis and forecasting applied to **Banco do Brasil (BBAS3.SA)** daily closing prices (2020–2026). Covers everything from stationarity testing to multi-model comparison and a clean out-of-sample 30-business-day forecast.

---

## Results

| Rank | Model | MAPE | RMSE (R$) | Theil-U2 |
|:----:|-------|:----:|:---------:|:--------:|
| 🥇 | ETS (trend=add) | **4.29%** | 3.57 | 0.62 |
| 🥈 | Holt | 4.29% | 3.57 | 0.62 |
| 🥉 | Holt-Winters Multiplicative | 4.31% | 3.58 | 0.62 |
| 4 | Holt-Winters Additive | 4.33% | 3.60 | 0.63 |
| 5 | ARIMA(1,1,1) | 4.69% | 3.90 | 0.68 |
| 6 | Drift | 5.63% | 4.68 | 0.81 |
| 7 | Naïve | 6.00% | 4.99 | — |
| 8 | SES | 6.00% | 4.99 | 0.86 |
| 9 | Mean | 38.94% | 28.44 | — |

*Evaluation window: 30 business days. All Theil-U2 < 1 beat the naïve random-walk benchmark.*

---

## Methods

```
Stationarity     →  ADF + KPSS tests on level, 1st difference, and log return
                    Conclusion: price is I(1); models use d=1
Decomposition    →  Classical multiplicative (weekly resampling, period=52)
Benchmarks       →  Naïve · Mean · Drift
Exp. Smoothing   →  SES · Holt · Holt-Winters (additive & multiplicative)
ETS              →  Automatic configuration selection by AIC
ARIMA            →  Grid search over (p, 1, q) — ARIMA(1,1,1) selected
Diagnostics      →  Ljung-Box · Shapiro-Wilk · Q-Q plot · ACF of residuals
Forecast         →  Model re-fitted on full series → no level discontinuity
                    30 business days ahead with 95% confidence interval
```

---

## Project structure

```
bbas3-time-series/
│
├── run.py                      ← entry point
│
├── src/
│   ├── data.py                 ← yfinance download + synthetic fallback
│   ├── features.py             ← returns, volatility, ADF/KPSS
│   ├── models.py               ← all 9 models; correct out-of-sample design
│   ├── evaluation.py           ← MAPE, RMSE, Theil-U2, Ljung-Box
│   └── visualization.py        ← 7 publication-quality charts
│
├── data/
│   ├── raw/                    ← downloaded series (auto-generated)
│   └── processed/
│
├── outputs/
│   ├── figures/                ← 7 PNG charts
│   └── reports/                ← model ranking, forecast, stationarity CSVs
│
├── .github/workflows/ci.yml    ← GitHub Actions (lint + smoke test)
├── requirements.txt
└── README.md
```

---

## Quickstart

```bash
# Clone
git clone https://github.com/SEU_USER/bbas3-time-series.git
cd bbas3-time-series

# Virtual environment
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Install
pip install -r requirements.txt

# Run
python run.py                    # default: 30-day test window
python run.py --horizon 60       # custom window
python run.py --no-cache         # force yfinance re-download
```

---

## Chart gallery

| Overview (Price · Returns · Volatility) | Exploratory Analysis |
|:---:|:---:|
| ![](outputs/figures/01_overview.png) | ![](outputs/figures/02_eda.png) |

| Stationarity Analysis | Classical Decomposition |
|:---:|:---:|
| ![](outputs/figures/03_stationarity.png) | ![](outputs/figures/04_decomposition.png) |

| Model Comparison | ARIMA Diagnostics |
|:---:|:---:|
| ![](outputs/figures/05_model_comparison.png) | ![](outputs/figures/06_arima_diagnostics.png) |

---

## Key findings

**Stationarity** — The price series is I(1): ADF fails to reject the unit root (p=0.79) and KPSS rejects stationarity at the level. Both tests confirm stationarity after first differencing or log returns. All ARIMA models are estimated with d=1.

**Best model** — ETS with additive trend and no seasonal component achieves MAPE=4.29% on the 30-day test window. It ties with plain Holt — both capture the linear trend component effectively.

**ARIMA diagnostics** — Ljung-Box does not reject residual independence at lags 10 and 20 (p≈0.999), indicating the ARIMA(1,1,1) whitens the residuals adequately. Shapiro-Wilk rejects normality, which is expected for financial time series with fat tails.

**Forecast design** — The final out-of-sample forecast re-fits the ARIMA model on the complete series before projecting forward. This eliminates the level discontinuity that arises when forecasting from a truncated training set.

---

## Next steps

- [ ] GARCH(1,1) for conditional volatility modelling
- [ ] Prophet with exogenous regressors (Selic rate, BRL/USD, Ibovespa)
- [ ] Backtesting framework with rolling-window evaluation
- [ ] Inverse-MAPE ensemble weighting

---

## References

- Hyndman, R. J.; Athanasopoulos, G. — [Forecasting: Principles and Practice (3rd ed.)](https://otexts.com/fpp3/)
- Box, G. E. P.; Jenkins, G. M. — *Time Series Analysis: Forecasting and Control*
- statsmodels documentation — [statsmodels.org](https://www.statsmodels.org)
- Lima, F. G. — *Time Series — MBA Data Science & Analytics*, USP ESALQ (2026)

---

## Author

**Mart Sousa** · Senior Data Scientist  
MBA Data Science & Analytics — USP ESALQ  
Analiza Solutions

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Mart%20Sousa-0077B5?logo=linkedin)](https://linkedin.com/in/SEU_PERFIL)
[![GitHub](https://img.shields.io/badge/GitHub-SEU_USER-181717?logo=github)](https://github.com/SEU_USER)

---

*Academic and portfolio project. Not financial advice.*
