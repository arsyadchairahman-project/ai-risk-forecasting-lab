"""Generate the synthetic datasets used in every lab.

All data is simulated for a fictional general insurer ("Contoh Insurance").
No real company data is used, so the project can be shared publicly.

Run once from the project root:
    python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 2027
OUT = Path(__file__).resolve().parents[1] / "data"


def monthly_insurer(rng: np.random.Generator) -> pd.DataFrame:
    """Monthly cashflow components, Jan 2015 to Dec 2025, in IDR billions."""
    idx = pd.date_range("2015-01-01", "2025-12-01", freq="MS")
    n = len(idx)
    t = np.arange(n)
    month = idx.month.to_numpy()

    # Premiums: growth trend, renewal peak in January and a year-end push in December.
    season_p = 1 + 0.18 * (month == 1) + 0.10 * (month == 12) - 0.06 * np.isin(month, [6, 7])
    covid = np.where((idx >= "2020-04-01") & (idx <= "2020-12-01"), 0.82, 1.0)
    premium = 42 * (1.0065 ** t) * season_p * covid * rng.lognormal(0, 0.045, n)

    # Claims follow earned premium with a lag, plus a rainy-season bump (Dec to Feb)
    # and occasional catastrophe months.
    earned = pd.Series(premium).rolling(12, min_periods=1).mean().to_numpy()
    season_c = 1 + 0.12 * np.isin(month, [12, 1, 2])
    cat = np.zeros(n)
    for i in rng.choice(np.arange(12, n), size=5, replace=False):
        cat[i] = rng.uniform(8, 20)
    claims = 0.58 * earned * season_c * rng.lognormal(0, 0.09, n) + cat

    opex = 9.5 * (1.004 ** t) * (1 + 0.25 * (month == 12)) * rng.lognormal(0, 0.03, n)

    # Investment income depends on a policy-rate path.
    rate = 5.5 + 0.9 * np.sin(t / 22) + np.where(idx >= "2022-07-01", 0.9, 0) - np.where(
        (idx >= "2020-03-01") & (idx <= "2022-06-01"), 1.6, 0
    )
    rate = np.round(rate + rng.normal(0, 0.05, n), 2)
    invest = (380 + 2.2 * t) * (rate / 100) / 12 * rng.lognormal(0, 0.08, n)

    df = pd.DataFrame(
        {
            "date": idx,
            "premium": premium.round(2),
            "claims": claims.round(2),
            "opex": opex.round(2),
            "investment_income": invest.round(2),
            "policy_rate": rate,
            "cat_event": (cat > 0).astype(int),
        }
    )
    df["net_cashflow"] = (df.premium + df.investment_income - df.claims - df.opex).round(2)
    return df


def daily_market(rng: np.random.Generator) -> pd.DataFrame:
    """Daily equity index and 10-year bond yield on business days, 2019 to 2025."""
    idx = pd.bdate_range("2019-01-02", "2025-12-31")
    n = len(idx)
    # Regime-switching volatility: calm, plus a stressed regime around early 2020.
    vol = np.full(n, 0.009)
    stress = (idx >= "2020-02-20") & (idx <= "2020-06-30")
    vol[stress] = 0.028
    drift = np.where(stress, -0.0009, 0.00028)
    shocks = rng.standard_t(df=4, size=n) / np.sqrt(2)  # fat tails, unit variance
    ret = drift + vol * shocks
    index = 6200 * np.exp(np.cumsum(ret))
    y = 7.6 + np.cumsum(rng.normal(0, 0.03, n)) * 0.6 + np.where(stress, 0.9, 0)
    return pd.DataFrame(
        {"date": idx, "equity_index": index.round(2), "bond_yield_10y": y.round(3)}
    )


def policy_claims(rng: np.random.Generator) -> pd.DataFrame:
    """Individual claim records for 2023 to 2025, used for frequency and severity fitting."""
    rows = []
    for day in pd.date_range("2023-01-01", "2025-12-31", freq="D"):
        lam = 14 * (1.35 if day.month in (12, 1, 2) else 1.0)
        k = rng.poisson(lam)
        if k == 0:
            continue
        line = rng.choice(["motor", "property", "engineering"], size=k, p=[0.62, 0.30, 0.08])
        mu = np.select([line == "motor", line == "property"], [17.2, 18.0], 18.9)
        sev = rng.lognormal(mu, 1.05, k) / 1e6  # IDR millions
        for ln, s in zip(line, sev):
            rows.append((day, ln, round(float(s), 3)))
    return pd.DataFrame(rows, columns=["date", "line", "amount_idr_mn"])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)
    monthly_insurer(rng).to_csv(OUT / "insurer_monthly.csv", index=False)
    daily_market(rng).to_csv(OUT / "market_daily.csv", index=False)
    policy_claims(rng).to_csv(OUT / "claims_individual.csv", index=False)
    print("Wrote:", *sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
