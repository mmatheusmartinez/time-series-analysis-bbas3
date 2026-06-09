# 📈 BBAS3 — Análise e Previsão de Séries Temporais

<p align="center">
  <img src="outputs/figures/07_final_forecast.png" width="820"/>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/statsmodels-0.14-informational"/>
  <img src="https://img.shields.io/badge/scikit--learn-1.4-orange"/>
  <img src="https://img.shields.io/badge/licença-MIT-green"/>
  <img src="https://img.shields.io/github/actions/workflow/status/SEU_USER/bbas3-time-series/ci.yml?label=CI"/>
</p>

> Pipeline completo de análise e previsão de séries temporais aplicado às ações do **Banco do Brasil (BBAS3.SA)** — cotações diárias de 2020 a 2026. Cobre desde os testes de estacionariedade até a comparação de 9 modelos e uma previsão fora da amostra de 30 dias úteis.

---

## Resultados

| # | Modelo | MAPE | RMSE (R$) | Theil-U2 |
|:-:|--------|:----:|:---------:|:--------:|
| 🥇 | ETS (tendência aditiva) | **4,29%** | 3,57 | 0,62 |
| 🥈 | Holt | 4,29% | 3,57 | 0,62 |
| 🥉 | Holt-Winters Multiplicativo | 4,31% | 3,58 | 0,62 |
| 4 | Holt-Winters Aditivo | 4,33% | 3,60 | 0,63 |
| 5 | ARIMA(1,1,1) | 4,69% | 3,90 | 0,68 |
| 6 | Drift | 5,63% | 4,68 | 0,81 |
| 7 | Naïve | 6,00% | 4,99 | — |
| 8 | SES | 6,00% | 4,99 | 0,86 |
| 9 | Média | 38,94% | 28,44 | — |

*Janela de avaliação: 30 dias úteis. Todos os Theil-U2 < 1 superam o benchmark de caminho aleatório.*

---

## Metodologia

```
Estacionariedade →  Testes ADF + KPSS sobre nível, 1ª diferença e retorno log
                    Conclusão: preço é I(1); modelos usam d=1
Decomposição     →  Clássica multiplicativa (dados semanais, período=52)
Referência       →  Naïve · Média · Drift
Suavização Exp.  →  SES · Holt · Holt-Winters (aditivo e multiplicativo)
ETS              →  Seleção automática de configuração por AIC
ARIMA            →  Grid search em (p, 1, q) — ARIMA(1,1,1) selecionado
Diagnóstico      →  Ljung-Box · Shapiro-Wilk · QQ-plot · ACF dos resíduos
Previsão         →  Modelo reajustado na série completa → sem descontinuidade
                    30 dias úteis à frente com IC 95%
```

---

## Estrutura do projeto

```
bbas3-time-series/
│
├── run.py                      ← ponto de entrada
│
├── src/
│   ├── data.py                 ← download yfinance + série sintética de fallback
│   ├── features.py             ← retornos, volatilidade, ADF/KPSS
│   ├── models.py               ← 9 modelos; design correto fora da amostra
│   ├── evaluation.py           ← MAPE, RMSE, Theil-U2, Ljung-Box
│   └── visualization.py        ← 7 gráficos de qualidade editorial
│
├── data/
│   ├── raw/                    ← série histórica (gerada automaticamente)
│   └── processed/
│
├── outputs/
│   ├── figures/                ← 7 gráficos PNG
│   └── reports/                ← ranking, previsão e estacionariedade em CSV
│
├── .github/workflows/ci.yml    ← GitHub Actions (lint + smoke test)
├── requirements.txt
├── README.md                   ← versão em inglês
└── README_pt.md                ← este arquivo
```

---

## Instalação e uso

```bash
# Clonar
git clone https://github.com/SEU_USER/bbas3-time-series.git
cd bbas3-time-series

# Ambiente virtual
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# Instalar dependências
pip install -r requirements.txt

# Executar
python run.py                    # padrão: janela de teste de 30 dias
python run.py --horizon 60       # janela customizada
python run.py --no-cache         # força re-download via yfinance
```

---

## Galeria

| Visão Geral (Preço · Retornos · Volatilidade) | Análise Exploratória |
|:---:|:---:|
| ![](outputs/figures/01_overview.png) | ![](outputs/figures/02_eda.png) |

| Análise de Estacionariedade | Decomposição Clássica |
|:---:|:---:|
| ![](outputs/figures/03_stationarity.png) | ![](outputs/figures/04_decomposition.png) |

| Comparação de Modelos | Diagnóstico ARIMA |
|:---:|:---:|
| ![](outputs/figures/05_model_comparison.png) | ![](outputs/figures/06_arima_diagnostics.png) |

---

## Principais achados

**Estacionariedade** — A série de preços é I(1): o ADF não rejeita a raiz unitária (p=0,79) e o KPSS rejeita a hipótese de estacionariedade no nível. Ambos os testes confirmam estacionariedade após a primeira diferença ou retorno logarítmico. Todos os modelos ARIMA são estimados com d=1.

**Melhor modelo** — ETS com tendência aditiva e sem componente sazonal atinge MAPE de 4,29% na janela de 30 dias. Empata praticamente com o Holt puro — ambos capturam o componente de tendência linear com eficiência.

**Diagnóstico ARIMA** — O Ljung-Box não rejeita independência dos resíduos nos lags 10 e 20 (p≈0,999), indicando que o ARIMA(1,1,1) embranquece os resíduos adequadamente. O Shapiro-Wilk rejeita normalidade — comportamento esperado em séries financeiras com caudas pesadas.

**Design da previsão** — A previsão final fora da amostra reajusta o ARIMA na série completa antes de projetar o futuro. Isso elimina a descontinuidade de nível que surge quando a previsão parte de um conjunto de treinamento truncado.

---

## Próximos passos

- [ ] GARCH(1,1) para modelagem de volatilidade condicional
- [ ] Prophet com regressores exógenos (taxa Selic, BRL/USD, Ibovespa)
- [ ] Framework de backtesting com janela deslizante
- [ ] Ensemble ponderado pelo inverso do MAPE

---

## Referências

- Hyndman, R. J.; Athanasopoulos, G. — [Forecasting: Principles and Practice (3ª ed.)](https://otexts.com/fpp3/)
- Box, G. E. P.; Jenkins, G. M. — *Time Series Analysis: Forecasting and Control*
- statsmodels — [statsmodels.org](https://www.statsmodels.org)
- Lima, F. G. — *Séries Temporais — MBA Data Science & Analytics*, USP ESALQ (2026)

---

## Autor

**Mart Sousa** · Senior Data Scientist  
MBA Data Science & Analytics — USP ESALQ  
Analiza Solutions

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Mart%20Sousa-0077B5?logo=linkedin)](https://linkedin.com/in/SEU_PERFIL)
[![GitHub](https://img.shields.io/badge/GitHub-SEU_USER-181717?logo=github)](https://github.com/SEU_USER)

---

*Projeto de portfólio acadêmico. Não constitui recomendação de investimento.*
