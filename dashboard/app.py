"""Liquidity stress-testing dashboard.

Run from the project root:
    streamlit run dashboard/app.py
"""
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import risk_engine as rk  # noqa: E402

st.set_page_config(page_title="Liquidity stress test", layout="wide")
st.title("Liquidity stress test")
st.caption(
    "Synthetic data for a fictional insurer. Figures in IDR billions. "
    "Personal project: claim model fitted from simulated claims, 12-month Monte Carlo."
)

PRESETS = {
    "Base": dict(prem=0, freq=0, sev=0, eq=0),
    "Adverse": dict(prem=-3, freq=5, sev=0, eq=15),
    "Severe": dict(prem=-4, freq=6, sev=3, eq=25),
    "Custom": None,
}


@st.cache_data
def fitted():
    claims = rk.load_claims()
    shares = claims["line"].value_counts(normalize=True).to_dict()
    return rk.fit_severity(claims), rk.fit_frequency(claims), shares


@st.cache_data(show_spinner="Simulating...")
def run(start, prem, freq, sevm, eq, sims):
    sev, lam, shares = fitted()
    return rk.simulate_liquidity(
        sev, lam, shares, start_cash=start, prem_mult=1 + prem, freq_mult=1 + freq,
        sev_mult=1 + sevm, equity_shock=eq, n_sims=sims,
    )


# ---------------------------------------------------------------- inputs ----
with st.sidebar:
    st.header("Assumptions")
    start = st.number_input("Starting liquid cash", 20.0, 400.0, 100.0, 5.0)
    buffer = st.number_input("Minimum cash buffer", 0.0, 300.0, 60.0, 5.0)

    st.subheader("Stress scenario")
    preset = st.radio("Preset", list(PRESETS), horizontal=True)
    d = PRESETS[preset] or PRESETS["Base"]
    locked = preset != "Custom"
    prem = st.slider("Premium change", -30, 10, d["prem"], 1, format="%d%%", key=f"p_{preset}", disabled=locked) / 100
    freq = st.slider("Claim frequency change", -10, 60, d["freq"], 1, format="%d%%", key=f"f_{preset}", disabled=locked) / 100
    sevm = st.slider("Claim severity change", -10, 40, d["sev"], 1, format="%d%%", key=f"s_{preset}", disabled=locked) / 100
    eq = st.slider("Equity shock in month 1", 0, 50, d["eq"], 1, format="%d%%", key=f"e_{preset}", disabled=locked) / 100
    if locked:
        st.caption("Choose Custom to move the sliders.")
    sims = st.select_slider("Simulations", [2_000, 5_000, 10_000, 20_000], 5_000)
    st.caption("Fixed: premium Normal(61, 5) a month, opex 16 a month, equity holding 80.")

paths = run(start, prem, freq, sevm, eq, sims)
breach = rk.breach_probability(paths, buffer)
change = paths[:, -1] - start
extra = rk.extra_cash_needed(paths, buffer, 0.05)

# --------------------------------------------------------------- metrics ----
c1, c2, c3, c4 = st.columns(4)
c1.metric("Probability of breaching the buffer", f"{breach:.1%}")
c2.metric("Median cash after 12 months", f"{np.median(paths[:, -1]):,.1f}")
c3.metric("99% VaR of 12-month cash change", f"{rk.var(-change, 0.99):,.1f}")
c4.metric("Extra starting cash for < 5% breach", "none needed" if extra == 0 else f"{extra:,.1f}")

# ------------------------------------------------------------- fan chart ----
left, right = st.columns([3, 2])

with left:
    st.subheader("Month-end liquid cash")
    q = np.percentile(paths, [5, 50, 95], axis=0)
    fan = pd.DataFrame({"Month": np.arange(1, 13), "p5": q[0], "Median": q[1], "p95": q[2]})
    x = alt.X("Month:Q", scale=alt.Scale(domain=[1, 12]), axis=alt.Axis(tickCount=12, format="d"))
    band = alt.Chart(fan).mark_area(opacity=0.25, color="#1f77b4").encode(
        x=x, y=alt.Y("p5:Q", title="Liquid cash (IDR bn)"), y2="p95:Q",
        tooltip=[alt.Tooltip("Month:Q"), alt.Tooltip("p5:Q", title="5th pct", format=",.1f"),
                 alt.Tooltip("p95:Q", title="95th pct", format=",.1f")],
    )
    line = alt.Chart(fan).mark_line(color="#1f77b4", strokeWidth=3).encode(
        x=x, y="Median:Q", tooltip=[alt.Tooltip("Median:Q", format=",.1f")]
    )
    rule = alt.Chart(pd.DataFrame({"y": [buffer]})).mark_rule(color="#d62728", strokeDash=[6, 4], strokeWidth=2).encode(y="y:Q")
    label = alt.Chart(pd.DataFrame({"Month": [1], "y": [buffer], "t": [f"Buffer {buffer:,.0f}"]})).mark_text(
        align="left", dx=4, dy=12, color="#d62728", fontWeight="bold"
    ).encode(x="Month:Q", y="y:Q", text="t:N")
    st.altair_chart((band + line + rule + label).properties(height=360), width="stretch")
    st.caption("Line: median path. Band: 90% of simulated outcomes (5th to 95th percentile).")

# ------------------------------------------------------------- histogram ----
with right:
    st.subheader("12-month change in cash")
    v99 = -rk.var(-change, 0.99)
    hist = alt.Chart(pd.DataFrame({"change": change})).mark_bar(color="#7f7f7f").encode(
        x=alt.X("change:Q", bin=alt.Bin(maxbins=60), title="Change in cash (IDR bn)"),
        y=alt.Y("count():Q", title="Simulations"),
    )
    vline = alt.Chart(pd.DataFrame({"x": [v99]})).mark_rule(color="#d62728", strokeWidth=2).encode(x="x:Q")
    vtext = alt.Chart(pd.DataFrame({"x": [v99], "t": [f"99% VaR: {v99:,.1f}"]})).mark_text(
        align="left", dx=4, y=10, color="#d62728"
    ).encode(x="x:Q", text="t:N")
    st.altair_chart((hist + vline + vtext).properties(height=360), width="stretch")
    st.caption("1% of simulations end below the red line.")

# --------------------------------------------------------------- drivers ----
st.subheader("What moves it most")
drivers = {
    "Premium": dict(prem=prem),
    "Claim frequency": dict(freq=freq),
    "Claim severity": dict(sevm=sevm),
    "Equity shock": dict(eq=eq),
}
rows = []
base_kw = dict(start=start, prem=0.0, freq=0.0, sevm=0.0, eq=0.0, sims=sims)
base_breach = rk.breach_probability(run(**base_kw), buffer)
for name, kw in drivers.items():
    stress = list(kw.values())[0]
    if stress == 0:
        rows.append({"Driver": name, "Stress": "0%", "Breach probability alone": base_breach})
        continue
    p = rk.breach_probability(run(**{**base_kw, **kw}), buffer)
    rows.append({"Driver": name, "Stress": f"{stress:+.0%}" if name != "Equity shock" else f"-{stress:.0%}",
                 "Breach probability alone": p})
rows.append({"Driver": "All together", "Stress": "as set", "Breach probability alone": breach})
tbl = pd.DataFrame(rows[:-1]).sort_values("Breach probability alone", ascending=False)
tbl = pd.concat([tbl, pd.DataFrame(rows[-1:])], ignore_index=True)
st.dataframe(
    tbl.style.format({"Breach probability alone": "{:.1%}"}),
    hide_index=True, width="stretch",
)
st.caption(
    f"Each row applies one stress on its own, everything else at base (base breach probability {base_breach:.1%}). "
    "The last row applies them all; it is usually far more than the sum because the stresses compound."
)

# ------------------------------------------------------------ how to read ----
with st.expander("How to read this"):
    st.markdown(
        f"""
- **The question:** over the next 12 months, how likely is the company's liquid cash to drop below the
  minimum it must keep (the buffer, {buffer:,.0f} bn)?
- **How it is answered:** the model plays out {sims:,} possible years. Each month premium comes in, expenses
  and claims go out. Claims are random in number and size, fitted from past claims. An equity shock, if set,
  cuts cash once in month 1.
- **Probability of breaching:** the share of those years in which cash fell below the buffer in at least one month.
- **Fan chart:** the line is the typical path, the band holds 9 in 10 outcomes. If the band touches the red
  line, a breach is a realistic outcome, not a remote one.
- **99% VaR:** in 1 year out of 100, cash ends at least this much lower than it started.
- **Extra starting cash:** how much more cash at the start would bring the breach probability under 5%.
- **What moves it most:** which single stress hurts most. Use it to decide what to hedge or watch first.
- **Limits:** synthetic data; months are independent; premium does not react to the market shock.
"""
    )
