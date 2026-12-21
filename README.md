# Cashflow forecasting and liquidity stress testing for an insurer

> **Status: in progress.** Replace every `[...]` with your own result before you publish this. Delete this note when done.

How much cash does a general insurer need to keep liquid, and how far ahead can its cashflow be forecast with confidence? This project answers both on a synthetic dataset, using time series models, machine learning and Monte Carlo simulation, and ends in an interactive stress-testing dashboard.

All data is simulated for a fictional insurer (`src/generate_data.py`), so no company data is involved.

## Results

| Question | Answer |
|---|---|
| Best 24-month premium forecast | [model], MASE [x] vs [x] for seasonal naive |
| Did machine learning beat SARIMA on net cashflow? | [yes/no], [one-sentence reason] |
| Useful forecast horizon (backtest) | about [n] months before error [describe] |
| 80% interval coverage on the test period | [x]% |
| 12-month probability of breaching the cash buffer | base [x]%, adverse [x]%, severe [x]% |
| Extra starting cash for < 5% breach in the severe case | IDR [x] bn |

![Liquidity fan chart](reports/figures/lab3_liquidity.png)

## What is inside

| Part | Methods |
|---|---|
| [Lab 0: warm-up](notebooks/lab0_warmup.ipynb) | pandas date indexes, shift and rolling without leakage, recursive loops, vectorised simulation |
| [Lab 1: time series](notebooks/lab1_time_series.ipynb) | STL decomposition, ADF tests, naive baselines, ETS, SARIMA, MASE |
| [Lab 2: cashflow forecasting](notebooks/lab2_cashflow_forecasting.ipynb) | leakage-safe lag features, gradient boosting with recursive multi-step forecasts, direct vs component forecasting, rolling-origin backtest, prediction intervals |
| [Lab 3: risk simulation](notebooks/lab3_risk_simulation.ipynb) | lognormal severity and Poisson frequency by MLE, compound Poisson Monte Carlo, VaR and Expected Shortfall, historical market VaR, 12-month liquidity scenarios |
| [Dashboard](dashboard/app.py) | Streamlit app to change stress assumptions and see breach probability, fan chart and drivers |

## Key findings

1. [Your finding on forecast accuracy, with the number.]
2. [Your finding on ML vs statistical models, and why.]
3. [Your finding on which risk driver moves liquidity most.]

## Limitations

- Synthetic data: the patterns were designed, so results show method, not market facts.
- [Assumption you are least sure of, and how real data would test it.]
- [Anything else you would do with more time.]

## Run it

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python src/generate_data.py
jupyter lab notebooks/
streamlit run dashboard/app.py
```

## References

- Hyndman, R.J. & Athanasopoulos, G. *Forecasting: Principles and Practice*, 3rd ed. otexts.com/fpp3
- Klugman, Panjer & Willmot. *Loss Models: From Data to Decisions* (collective risk model).
