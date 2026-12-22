# Cashflow forecasting and liquidity stress testing for an insurer

*Personal project, synthetic data.* · **[Open the live dashboard](https://ai-risk-forecasting-lab-hhtduu86mwnnyngnrql8sv.streamlit.app/)**

How much cash does a general insurer need to keep liquid, and how far ahead can its cashflow be forecast with confidence? This project answers both for a fictional insurer, using time series models, machine learning and Monte Carlo simulation, and ends in an interactive stress-testing dashboard.

All data is simulated (`src/generate_data.py`), so no company data is involved.

## Results

| Question | Answer |
|---|---|
| Best 24-month premium forecast | SARIMA, MASE 0.62 vs 1.76 for seasonal naive (ETS close behind at 0.66) |
| Did machine learning beat SARIMA on net cashflow? | No. Gradient boosting scored MASE 1.47, level with seasonal naive, because ~100 monthly rows are too few to learn trend and seasonality that SARIMA has built in |
| Useful forecast horizon (backtest) | All 12 months tested: mean absolute error stays at IDR 6–9 bn from month 1 to month 12 instead of growing |
| 80% interval coverage on the test period | 62% (the model is overconfident) |
| 12-month probability of breaching the cash buffer | base 0.2%, adverse 25%, severe 83% |
| Extra starting cash for < 5% breach in the severe case | IDR 50 bn (breach probability falls to 3.8%) |

![Liquidity fan chart](reports/figures/lab3_liquidity.png)

## What is inside

| Part | Methods |
|---|---|
| [Lab 0: warm-up](notebooks/lab0_warmup.ipynb) | pandas date indexes, shift and rolling without leakage, recursive loops, vectorised simulation |
| [Lab 1: time series](notebooks/lab1_time_series.ipynb) | STL decomposition, ADF tests, naive baselines, ETS, SARIMA, MASE |
| [Lab 2: cashflow forecasting](notebooks/lab2_cashflow_forecasting.ipynb) | leakage-safe lag features, gradient boosting with recursive multi-step forecasts, direct vs component forecasting, rolling-origin backtest, prediction intervals |
| [Lab 3: risk simulation](notebooks/lab3_risk_simulation.ipynb) | lognormal severity and Poisson frequency by MLE, compound Poisson Monte Carlo, VaR and Expected Shortfall, historical market VaR, 12-month liquidity scenarios, one-driver-at-a-time sensitivity |
| [Dashboard](dashboard/app.py) | Streamlit app on the Lab 3 model ([`src/risk_engine.py`](src/risk_engine.py)): set the stress, see breach probability, fan chart, VaR, extra cash needed and which driver matters most |

The notebooks are written in Indonesian.

## Key findings

1. **Premium can be forecast to within about 4% a month.** SARIMA missed by IDR 3.8 bn a month on average over 2024–2025, and the error did not grow in the second year. The largest misses were one-off spikes (January 2024, October and December 2025) that no seasonal pattern predicts, so cash plans still need a buffer for single months that miss by IDR 10 bn.
2. **On small data, the right structure beats flexibility.** Gradient boosting did no better than repeating last year. Forecasting each cashflow component separately was slightly more accurate than forecasting the net figure (MASE 1.00 vs 1.15), and it shows treasury where the error comes from: claims and premium, not investment income or expenses.
3. **A market shock drives liquidity risk more than claims do.** Moving one driver at a time to its severe value, a 25% equity drop raises the breach probability to 12.6%, against 0.5–1.9% for premium, claim frequency or claim size. Together they reach 83%, far more than the sum, because the equity loss takes IDR 20 bn of cash in month one and leaves no room for the smaller pressures. Monthly surplus is only about IDR 1–2 bn, which is why small stresses matter.

![Sensitivity](reports/figures/lab3_sensitivity.png)

## Limitations

- Synthetic data: the patterns were designed, so results show method, not market facts. Claim sizes were generated from a lognormal, so the lognormal fit is perfect by construction; real claims usually have a heavier tail and would need a Pareto model above a threshold.
- The simulation treats months as independent, while a catastrophe can trigger claims over several months. With real data this would be tested with the autocorrelation of monthly claim counts.
- Premium income is not linked to the market shock; in a real crisis new business also falls.
- The 80% prediction interval covered only 62% of outcomes because SARIMA assumes normal errors. Wider intervals or a separate catastrophe buffer are needed before using them for cash decisions.

## Dashboard

Live: https://ai-risk-forecasting-lab-hhtduu86mwnnyngnrql8sv.streamlit.app/

![Dashboard, severe scenario](reports/figures/dashboard.png)

Base, adverse and severe presets reproduce the Lab 3 results; Custom unlocks the sliders. The extra-cash figure is computed exactly (IDR 47 bn for the severe case) rather than on the 5 bn grid used in Lab 3.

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
