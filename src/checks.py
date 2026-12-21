"""Self-checks for the lab exercises.

Each check prints PASS or raises an AssertionError that explains what is wrong.
They test properties of your answer (shape, leakage, accuracy against a baseline,
statistical sanity), never a single hard-coded number, so different valid
approaches can still pass.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRAIN_END = "2023-12-01"
TEST_START = "2024-01-01"


def _ok(name: str) -> None:
    print(f"PASS  {name}")


# ---------------------------------------------------------------- Lab 1 ----

def check_monthly_index(df: pd.DataFrame) -> None:
    assert isinstance(df.index, pd.DatetimeIndex), "Index must be a DatetimeIndex (use the 'date' column)."
    assert df.index.is_monotonic_increasing, "Sort the index by date."
    assert df.index.freqstr in ("MS",), f"Set a month-start frequency (asfreq('MS')); got {df.index.freqstr}."
    assert len(df) == 132, f"Expected 132 months (2015-01 to 2025-12), got {len(df)}."
    _ok("monthly index")


def check_split(train: pd.Series | pd.DataFrame, test: pd.Series | pd.DataFrame) -> None:
    assert train.index.max() == pd.Timestamp(TRAIN_END), f"Train must end at {TRAIN_END}."
    assert test.index.min() == pd.Timestamp(TEST_START), f"Test must start at {TEST_START}."
    assert len(test) == 24, f"Test should hold 24 months, got {len(test)}."
    assert train.index.intersection(test.index).empty, "Train and test overlap: that is leakage."
    _ok("train/test split")


def check_metrics(mae, rmse, mape, mase) -> None:
    y = np.array([100.0, 120, 130, 90])
    f = np.array([110.0, 115, 120, 100])
    tr = np.array([80.0, 95, 100, 85, 90, 105, 110, 98, 102, 96, 99, 101, 88, 97])
    assert np.isclose(mae(y, f), 8.75), "MAE: mean of |y - f|."
    assert np.isclose(rmse(y, f), np.sqrt(np.mean((y - f) ** 2))), "RMSE: sqrt of mean squared error."
    assert np.isclose(mape(y, f), np.mean(np.abs((y - f) / y)) * 100), "MAPE: in percent, divide by actuals."
    scale = np.mean(np.abs(tr[12:] - tr[:-12]))
    assert np.isclose(mase(y, f, tr, m=12), np.mean(np.abs(y - f)) / scale), (
        "MASE: MAE divided by the in-sample MAE of the seasonal naive forecast (lag m) on TRAIN data."
    )
    _ok("error metrics")


def _seasonal_naive(train: pd.Series, h: int, m: int = 12) -> np.ndarray:
    last = train.to_numpy()[-m:]
    return np.array([last[i % m] for i in range(h)])


def check_baselines(train: pd.Series, test: pd.Series, naive_fc, snaive_fc) -> None:
    naive_fc, snaive_fc = np.asarray(naive_fc, float), np.asarray(snaive_fc, float)
    assert naive_fc.shape == (len(test),), "Naive forecast must have one value per test month."
    assert np.allclose(naive_fc, train.iloc[-1]), "Naive: every forecast equals the last training value."
    assert np.allclose(snaive_fc, _seasonal_naive(train, len(test))), (
        "Seasonal naive: each month repeats the same month of the last training year."
    )
    _ok("baseline forecasts")


def check_beats_snaive(train: pd.Series, test: pd.Series, fc, label: str = "model", strict: bool = True) -> float:
    fc = np.asarray(fc, float)
    assert fc.shape == (len(test),), f"{label}: forecast length must equal the test length ({len(test)})."
    assert np.isfinite(fc).all(), f"{label}: forecast contains NaN or inf."
    scale = np.mean(np.abs(train.to_numpy()[12:] - train.to_numpy()[:-12]))
    m_model = np.mean(np.abs(test.to_numpy() - fc)) / scale
    m_snaive = np.mean(np.abs(test.to_numpy() - _seasonal_naive(train, len(test)))) / scale
    print(f"      {label}: MASE {m_model:.3f} vs seasonal naive {m_snaive:.3f}")
    if not strict and m_model >= m_snaive * 0.98:
        print(f"WARN  {label} does not clearly beat seasonal naive. Valid result: explain it in your findings.")
        return m_model
    assert m_model < m_snaive, (
        f"{label} does not beat seasonal naive. Check trend/seasonal settings, or log-transform the series."
    )
    _ok(f"{label} beats seasonal naive")
    return m_model


# ---------------------------------------------------------------- Lab 2 ----

def check_features(make_features, series: pd.Series) -> None:
    X = make_features(series)
    assert isinstance(X, pd.DataFrame), "make_features must return a DataFrame."
    need = {"lag_1", "lag_12", "roll_mean_3"}
    assert need <= set(X.columns), f"Missing feature columns: {sorted(need - set(X.columns))}."
    assert X.index.equals(series.index), "Keep the same index as the input series (drop NaN rows later)."
    # Leakage test: changing y at time t must not change any feature at time t.
    t = series.index[60]
    bumped = series.copy()
    bumped.loc[t] = bumped.loc[t] * 10
    X2 = make_features(bumped)
    assert np.allclose(X.loc[t].to_numpy(float), X2.loc[t].to_numpy(float), equal_nan=True), (
        "Leakage: a feature at month t uses the value of month t itself. Shift before rolling."
    )
    _ok("feature engineering, no leakage")


def check_backtest(results: pd.DataFrame, min_folds: int = 6) -> None:
    need = {"origin", "date", "horizon", "actual", "forecast"}
    assert need <= set(results.columns), f"Backtest table needs columns {sorted(need)}."
    folds = results["origin"].nunique()
    assert folds >= min_folds, f"Use at least {min_folds} forecast origins, got {folds}."
    later = pd.to_datetime(results["date"]) > pd.to_datetime(results["origin"])
    assert later.all(), "Every forecast date must come after its origin (the last month the model saw)."
    assert results["horizon"].min() == 1, "Horizons should start at 1 (one month ahead)."
    assert results[["actual", "forecast"]].notna().all().all(), "Backtest table has missing values."
    _ok(f"rolling-origin backtest ({folds} origins)")


def check_interval_coverage(test: pd.Series, lower, upper, nominal: float = 0.8) -> float:
    lower, upper = np.asarray(lower, float), np.asarray(upper, float)
    assert (upper >= lower).all(), "Upper bound must be >= lower bound."
    cov = float(np.mean((test.to_numpy() >= lower) & (test.to_numpy() <= upper)))
    print(f"      empirical coverage {cov:.0%} for a nominal {nominal:.0%} interval")
    assert nominal - 0.25 <= cov <= 1.0, "Interval is far too narrow for its nominal level."
    assert np.mean(upper - lower) < 4 * test.std(), "Interval is so wide it carries no information."
    _ok("prediction interval coverage")
    return cov


# ---------------------------------------------------------------- Lab 3 ----

def check_severity_fit(claims: pd.DataFrame, params: dict) -> None:
    for line, g in claims.groupby("line"):
        assert line in params, f"Missing fitted parameters for line '{line}'."
        mu, sigma = params[line]
        lx = np.log(g["amount_idr_mn"].to_numpy())
        assert abs(mu - lx.mean()) < 0.05, f"{line}: mu should be the mean of log(amount) (MLE)."
        assert abs(sigma - lx.std()) < 0.05, f"{line}: sigma should be the std of log(amount) (MLE)."
    _ok("lognormal severity fit")


def check_frequency_fit(claims: pd.DataFrame, lam_by_month: pd.Series) -> None:
    daily = claims.groupby(pd.to_datetime(claims["date"])).size()
    daily = daily.reindex(pd.date_range("2023-01-01", "2025-12-31"), fill_value=0)
    ref = daily.groupby(daily.index.month).mean()
    assert len(lam_by_month) == 12, "Give one daily Poisson rate per calendar month (12 values)."
    assert np.allclose(np.asarray(lam_by_month, float), ref.to_numpy(), rtol=0.02), (
        "Daily rate per calendar month = average number of claims per day in that month (zeros included)."
    )
    _ok("Poisson frequency fit")


def check_var_es(var_fn, es_fn) -> None:
    rng = np.random.default_rng(0)
    losses = rng.normal(0, 1, 400_000)
    v, e = var_fn(losses, 0.99), es_fn(losses, 0.99)
    assert abs(v - 2.326) < 0.03, "VaR(99%) of losses = the 99th percentile of the loss distribution."
    assert abs(e - 2.665) < 0.03, "ES(99%) = average of losses at or beyond VaR(99%)."
    _ok("VaR and expected shortfall")


def check_compound_sim(sim_totals, lam_month: float, mu: float, sigma: float) -> None:
    sim = np.asarray(sim_totals, float)
    assert sim.size >= 10_000, "Use at least 10,000 simulations."
    mean_th = lam_month * np.exp(mu + sigma**2 / 2)
    var_th = lam_month * np.exp(2 * mu + 2 * sigma**2)
    assert abs(sim.mean() / mean_th - 1) < 0.03, "Simulated mean must match E[N]E[X] for a compound Poisson."
    assert abs(sim.var() / var_th - 1) < 0.15, "Simulated variance must match lambda * E[X^2]."
    _ok("compound Poisson simulation")


def check_scenarios(breach_prob: dict) -> None:
    need = {"base", "adverse", "severe"}
    assert need <= set(breach_prob), f"Report a breach probability for {sorted(need)}."
    b, a, s = (breach_prob[k] for k in ("base", "adverse", "severe"))
    assert all(0 <= p <= 1 for p in (b, a, s)), "Probabilities must lie in [0, 1]."
    assert b <= a <= s, "Stress should not lower the breach probability: base <= adverse <= severe."
    assert s > b, "Severe scenario should be measurably worse than base. Is the stress applied?"
    _ok("scenario ordering")


# ---------------------------------------------------------------- Lab 0 ----

def _prem_ref() -> pd.Series:
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "insurer_monthly.csv"
    return pd.read_csv(p, parse_dates=["date"]).set_index("date")["premium"].asfreq("MS")


def check_w_series(prem: pd.Series) -> None:
    assert isinstance(prem, pd.Series), "prem must be a Series (one column), not a DataFrame."
    assert isinstance(prem.index, pd.DatetimeIndex), "The index must be dates: use parse_dates and set_index('date')."
    assert prem.index.freqstr == "MS", "Set the month-start frequency with .asfreq('MS')."
    assert prem.equals(_prem_ref()), "Values differ from the 'premium' column. Did you pick the right column?"
    _ok("datetime Series")


def check_w_slice(p2020: pd.Series, last6: pd.Series) -> None:
    ref = _prem_ref()
    assert p2020.equals(ref["2020"]), "p2020: all 12 months of 2020. Try prem['2020'] or prem['2020-01-01':'2020-12-01']."
    assert last6.equals(ref.iloc[-6:]), "last6: the final 6 rows. Position-based, so use .iloc."
    _ok("date slicing")


def check_w_shift(prev_month: pd.Series, yoy_pct: pd.Series) -> None:
    ref = _prem_ref()
    assert prev_month.equals(ref.shift(1)), "prev_month: each row holds the previous month's value (shift by 1)."
    exp = (ref / ref.shift(12) - 1) * 100
    assert np.allclose(yoy_pct.to_numpy(float), exp.to_numpy(float), equal_nan=True), (
        "yoy_pct: (this month / same month last year - 1) * 100. Same month last year is shift(12)."
    )
    assert yoy_pct.iloc[:12].isna().all(), "The first 12 months have no previous year: they must be NaN."
    _ok("shift and year-on-year growth")


def check_w_rolling(ma3_past: pd.Series) -> None:
    ref = _prem_ref()
    exp = ref.shift(1).rolling(3).mean()
    if np.allclose(ma3_past.to_numpy(float), ref.rolling(3).mean().to_numpy(float), equal_nan=True):
        raise AssertionError("This average includes the current month. Shift by 1 first, then roll.")
    assert np.allclose(ma3_past.to_numpy(float), exp.to_numpy(float), equal_nan=True), (
        "ma3_past: mean of the 3 months BEFORE each month."
    )
    _ok("rolling mean of past values only")


def check_w_aggregate(annual: pd.Series, by_month: pd.Series) -> None:
    ref = _prem_ref()
    assert len(annual) == 11, "annual: one total per year, 2015 to 2025 (11 values)."
    assert np.allclose(annual.to_numpy(float), ref.groupby(ref.index.year).sum().to_numpy()), "annual: sum of premium per year."
    assert len(by_month) == 12, "by_month: one value per calendar month (12)."
    assert np.allclose(by_month.to_numpy(float), ref.groupby(ref.index.month).mean().to_numpy()), (
        "by_month: average premium for each calendar month across all years."
    )
    _ok("resample and groupby")


def check_w_append(append_next) -> None:
    s = _prem_ref().iloc[:5]
    out = append_next(s, 99.0)
    assert len(out) == 6 and len(s) == 5, "Return a NEW series one longer; do not modify the input."
    assert out.index[-1] == pd.Timestamp("2015-06-01"), "The new index must be the month after the last one."
    assert out.iloc[-1] == 99.0, "The new value must be the one passed in."
    _ok("append next month")


def check_w_grow(grow) -> None:
    s = _prem_ref().iloc[:12]
    out = grow(s, 0.01, 3)
    assert len(out) == 15, "Append h months to the input series."
    exp = s.iloc[-1] * 1.01 ** np.arange(1, 4)
    assert np.allclose(out.iloc[-3:].to_numpy(), exp), "Each new month = previous value * (1 + rate), built one at a time."
    assert out.index[-1] == pd.Timestamp("2016-03-01"), "Dates must continue monthly."
    _ok("recursive loop")


def check_w_poisson(counts, share_zero: float) -> None:
    counts = np.asarray(counts)
    assert counts.shape == (100_000,), "Draw exactly 100,000 counts in one call, no Python loop."
    assert abs(counts.mean() - 3) < 0.03, "Use Poisson with mean 3."
    assert abs(share_zero - (counts == 0).mean()) < 1e-12, "share_zero: fraction of counts equal to 0 (a boolean mean)."
    assert abs(share_zero - np.exp(-3)) < 0.005, "Should be close to exp(-3) = 0.0498."
    _ok("vectorised Poisson draws")


def check_w_group_sum(sum_by_group) -> None:
    assert np.allclose(sum_by_group(np.array([2, 0, 3]), np.array([10.0, 20, 30, 40, 50])), [30, 0, 120]), (
        "Counts [2,0,3] split amounts into groups [10,20], [], [30,40,50]."
    )
    rng = np.random.default_rng(1)
    c = rng.poisson(4, 1000)
    a = rng.random(c.sum())
    ref = np.array([x.sum() for x in np.split(a, np.cumsum(c)[:-1])])
    assert np.allclose(sum_by_group(c, a), ref), "Wrong on a random case. Check groups with zero members."
    _ok("sum by group (bincount)")


def check_w_tail(q95: float, tail_mean: float, losses) -> None:
    losses = np.asarray(losses)
    assert np.isclose(q95, np.quantile(losses, 0.95)), "q95: the 95th percentile (np.quantile)."
    assert np.isclose(tail_mean, losses[losses >= q95].mean()), "tail_mean: mean of losses >= q95 (boolean mask)."
    _ok("quantile and tail mean")
