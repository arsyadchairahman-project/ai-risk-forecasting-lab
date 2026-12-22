"""Reusable risk functions for the dashboard.

The same model as Lab 3, written as pure functions: inputs in, numbers out,
no plotting and no global state.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
DAYS = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]


def load_claims() -> pd.DataFrame:
    return pd.read_csv(DATA / "claims_individual.csv", parse_dates=["date"])


def fit_severity(claims: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Lognormal (mu, sigma) per line, by maximum likelihood. See Lab 3, step 1."""
    sev = {}
    for line, g in claims.groupby("line"):
        logx = np.log(g["amount_idr_mn"])
        sev[line] = (float(logx.mean()), float(logx.std(ddof=0)))
    return sev


def fit_frequency(claims: pd.DataFrame) -> pd.Series:
    """Daily Poisson rate per calendar month, index 1..12. See Lab 3, step 2."""
    daily = claims.groupby(claims["date"].dt.normalize()).size()
    start, end = daily.index.min(), daily.index.max()
    daily = daily.reindex(pd.date_range(f"{start.year}-01-01", f"{end.year}-12-31"), fill_value=0)
    return daily.groupby(daily.index.month).mean()


def simulate_liquidity(
    sev: dict[str, tuple[float, float]],
    lam_by_month: pd.Series,
    line_shares: dict[str, float],
    *,
    start_cash: float = 100.0,
    premium_mean: float = 61.0,
    premium_sd: float = 5.0,
    opex: float = 16.0,
    prem_mult: float = 1.0,
    freq_mult: float = 1.0,
    sev_mult: float = 1.0,
    equity: float = 80.0,
    equity_shock: float = 0.0,
    n_sims: int = 10_000,
    seed: int = 0,
) -> np.ndarray:
    """Month-end liquid cash paths, shape (n_sims, 12), IDR billions. See Lab 3, step 6."""
    rng = np.random.default_rng(seed)
    lines = sorted(sev)
    shares = np.array([line_shares[l] for l in lines], dtype=float)
    shares = shares / shares.sum()
    mu = np.array([sev[l][0] for l in lines])
    sg = np.array([sev[l][1] for l in lines])

    cash = np.empty((n_sims, 12))
    level = np.full(n_sims, start_cash) - equity * equity_shock
    for m in range(12):
        n = rng.poisson(lam_by_month[m + 1] * DAYS[m] * freq_mult, n_sims)
        which = rng.choice(len(lines), size=n.sum(), p=shares)
        amounts = rng.lognormal(mu[which], sg[which]) * sev_mult / 1000  # IDR mn -> bn
        claims = np.bincount(np.repeat(np.arange(n_sims), n), weights=amounts, minlength=n_sims)
        premium = rng.normal(premium_mean, premium_sd, n_sims) * prem_mult
        level = level + premium - opex - claims
        cash[:, m] = level
    return cash


def breach_probability(paths: np.ndarray, buffer: float) -> float:
    """Share of paths whose month-end cash falls below the buffer at least once."""
    return float((paths.min(axis=1) < buffer).mean())


def extra_cash_needed(paths: np.ndarray, buffer: float, target: float = 0.05) -> float:
    """Extra starting cash that brings the breach probability down to `target`.

    Starting cash shifts every path by the same amount, so a path stays above the
    buffer when extra > buffer - its lowest month. The answer is a quantile of that gap.
    """
    gap = buffer - paths.min(axis=1)
    return float(max(0.0, np.quantile(gap, 1 - target)))


def var(losses: np.ndarray, p: float) -> float:
    return float(np.quantile(losses, p))


def es(losses: np.ndarray, p: float) -> float:
    v = var(losses, p)
    return float(np.asarray(losses)[np.asarray(losses) >= v].mean())
