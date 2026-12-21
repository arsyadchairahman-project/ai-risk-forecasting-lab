"""Reusable risk functions for the dashboard (Lab 4).

Move your working code from Lab 3 into these functions. The dashboard imports
them, so it only shows results once every function here is implemented.
Keep them pure: inputs in, numbers out, no plotting and no global state.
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
    raise NotImplementedError("TODO: copy your Lab 3 step 1 solution here")


def fit_frequency(claims: pd.DataFrame) -> pd.Series:
    """Daily Poisson rate per calendar month, index 1..12. See Lab 3, step 2."""
    raise NotImplementedError("TODO: copy your Lab 3 step 2 solution here")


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
    raise NotImplementedError("TODO: generalise your Lab 3 simulate() into this function")


def var(losses: np.ndarray, p: float) -> float:
    raise NotImplementedError("TODO: copy from Lab 3 step 4")


def es(losses: np.ndarray, p: float) -> float:
    raise NotImplementedError("TODO: copy from Lab 3 step 4")
