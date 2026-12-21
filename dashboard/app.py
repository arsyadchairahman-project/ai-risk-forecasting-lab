"""Liquidity stress-testing dashboard (Lab 4).

Run from the project root:
    streamlit run dashboard/app.py

The layout is done. Your work is in src/risk_engine.py (the model) and the
TODO blocks below (what the risk committee sees).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import risk_engine as rk  # noqa: E402

st.set_page_config(page_title="Liquidity stress test", layout="wide")
st.title("Liquidity stress test")
st.caption("Synthetic data for a fictional insurer. Figures in IDR billions. Assumptions are adjustable on the left.")


@st.cache_data
def fitted():
    claims = rk.load_claims()
    shares = claims["line"].value_counts(normalize=True).to_dict()
    return rk.fit_severity(claims), rk.fit_frequency(claims), shares


try:
    sev, lam, shares = fitted()
except NotImplementedError as e:
    st.info(f"Finish src/risk_engine.py first. Missing: {e}")
    st.stop()

with st.sidebar:
    st.header("Assumptions")
    start = st.number_input("Starting liquid cash", 20.0, 400.0, 100.0, 5.0)
    buffer = st.number_input("Minimum cash buffer", 0.0, 300.0, 60.0, 5.0)
    st.subheader("Stress")
    prem = st.slider("Premium change", -30, 10, 0, 1, format="%d%%") / 100
    freq = st.slider("Claim frequency change", -10, 60, 0, 1, format="%d%%") / 100
    sevm = st.slider("Claim severity change", -10, 40, 0, 1, format="%d%%") / 100
    eq = st.slider("Equity shock in month 1", 0, 50, 0, 1, format="%d%%") / 100
    sims = st.select_slider("Simulations", [2_000, 5_000, 10_000, 20_000], 5_000)

paths = rk.simulate_liquidity(
    sev, lam, shares, start_cash=start, prem_mult=1 + prem, freq_mult=1 + freq,
    sev_mult=1 + sevm, equity_shock=eq, n_sims=sims,
)
breach = float((paths.min(axis=1) < buffer).mean())
change = paths[:, -1] - start

c1, c2, c3 = st.columns(3)
c1.metric("Probability of breaching the buffer", f"{breach:.1%}")
c2.metric("Median cash after 12 months", f"{np.median(paths[:, -1]):,.1f}")
c3.metric("99% VaR of 12-month cash change", f"{rk.var(-change, 0.99):,.1f}")

# TODO 1: fan chart of month-end cash (5th, 50th, 95th percentile) with the buffer
#         as a horizontal line. st.line_chart on a DataFrame indexed by month is enough
#         to start; use altair or plotly if you want the shaded band.

# TODO 2: histogram of the 12-month cash change, with the 99% VaR marked.

# TODO 3: a "what moves it most" table: re-run the simulation with one stress at a
#         time and show the breach probability for each driver.

# TODO 4: a short "How to read this" expander in plain language for non-technical readers.
