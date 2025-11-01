
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from io import StringIO
from datetime import datetime

st.set_page_config(page_title="Portfolio Simulation Lab", layout="wide")

# ---------------- Sidebar: session setup ----------------
st.sidebar.header("Session setup")
uploaded = st.sidebar.file_uploader("Upload adjusted close CSV", type=["csv"])
sample_toggle = st.sidebar.checkbox("Use built-in sample (demo)", value=True)
trading_days = st.sidebar.number_input("Trading days/year", 200, 365, 252, 1)
rf = st.sidebar.number_input("Risk-free rate (annual)", 0.0, 1.0, 0.06, 0.0001, format="%.4f")
max_assets = st.sidebar.slider("Max assets to display", 5, 50, 15, 1)

st.title("Portfolio Simulation Lab-by Prof.Shalini Velappan, IIM Trichy")
st.caption("Pick weights, rebalance, and compete on Sharpe, CAGR, and drawdown.")

# ---------------- Data loading ----------------
@st.cache_data(show_spinner=True)
def load_prices_from_csv(file_or_buf):
    df = pd.read_csv(file_or_buf, index_col=0, parse_dates=True)
    df = df.dropna(axis=1, how="all")
    df.columns = df.columns.map(str)
    return df

if sample_toggle and uploaded is None:
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=600, freq="B")
    rng = np.random.default_rng(42)
    tickers = [f"ASSET{i:02d}" for i in range(1, 16)]
    R = rng.normal(0.0004, 0.01, size=(len(dates), len(tickers)))
    prices = pd.DataFrame(100 * (1 + pd.DataFrame(R, index=dates, columns=tickers)).cumprod(),
                          index=dates, columns=tickers)
else:
    if uploaded is None:
        st.info("Upload a CSV or toggle the demo sample.")
        st.stop()
    prices = load_prices_from_csv(uploaded)

# Clean and select universe
non_numeric = [c for c in prices.columns if not np.issubdtype(prices[c].dtype, np.number)]
if non_numeric:
    prices = prices.drop(columns=non_numeric)
prices = prices.dropna(how="all").dropna(axis=1, how="all")

if prices.shape[1] == 0:
    st.error("No numeric columns remain after cleaning.")
    st.stop()

universe = prices.columns.tolist()
if len(universe) > max_assets:
    sel_assets = prices.iloc[-1].sort_values(ascending=False).head(max_assets).index.tolist()
    prices = prices[sel_assets]
else:
    sel_assets = universe

returns = prices.pct_change().replace([np.inf, -np.inf], np.nan).dropna(how="all")
returns = returns.fillna(0.0)
tickers = prices.columns.tolist()

st.write(f"Data: {prices.shape[0]} dates × {prices.shape[1]} assets")
st.dataframe(prices.tail(3))

# ---------------- Game controls ----------------
st.subheader("Choose weights")
default_w = np.full(len(tickers), 1.0 / len(tickers))

with st.form("weights_form"):
    cols = st.columns(3)
    weight_inputs = []
    for i, t in enumerate(tickers):
        with cols[i % 3]:
            w_i = st.number_input(f"{t} weight", 0.0, 1.0, float(default_w[i]), 0.01, key=f"w_{t}")
            weight_inputs.append(w_i)
    rebalance_freq = st.selectbox("Rebalance frequency", ["None", "Monthly", "Quarterly", "Annually"], index=1)
    submitted = st.form_submit_button("Run simulation")

def rebalance_mask(idx, freq):
    if freq == "Monthly":
        return idx.to_period("M").to_timestamp("M").unique()
    if freq == "Quarterly":
        return idx.to_period("Q").to_timestamp("Q").unique()
    if freq == "Annually":
        return idx.to_period("A").to_timestamp("A").unique()
    return idx

if submitted:
    w = np.array(weight_inputs, dtype=float)
    if w.sum() <= 0:
        st.error("Sum of weights must be > 0.")
        st.stop()
    w = w / w.sum()

    idx = returns.index
    rebals = set(rebalance_mask(idx, rebalance_freq))

    port_ret = (returns.values @ w)
    eq = pd.Series(np.cumprod(1 + port_ret), index=returns.index)

    roll_max = eq.cummax()
    dd = eq / roll_max - 1.0

    ann_ret = float(np.mean(port_ret)) * trading_days
    ann_vol = float(np.std(port_ret)) * np.sqrt(trading_days)
    sharpe = (ann_ret - rf) / (ann_vol + 1e-16) if ann_vol > 0 else 0.0
    years = len(eq) / trading_days if trading_days > 0 else 1.0
    cagr = (eq.iloc[-1]) ** (1 / years) - 1 if len(eq) > 0 else 0.0
    max_dd = float(dd.min()) if len(dd) > 0 else 0.0

    met = st.columns(4)
    with met[0]: st.metric("CAGR", f"{cagr:.2%}")
    with met[1]: st.metric("Vol (ann.)", f"{ann_vol:.2%}")
    with met[2]: st.metric("Sharpe (ann.)", f"{sharpe:.3f}")
    with met[3]: st.metric("Max Drawdown", f"{max_dd:.2%}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=eq.index, y=eq.values, name="Equity (×)"))
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="Drawdown", yaxis="y2"))
    fig.update_layout(
        yaxis=dict(title="Equity (×)"),
        yaxis2=dict(title="Drawdown", overlaying="y", side="right"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
    )
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Portfolio exposures")
    st.dataframe(pd.DataFrame({"Ticker": tickers, "Weight": w}).sort_values("Weight", ascending=False))

    st.subheader("EDA aids")
    roll_win = st.slider("Rolling window (days)", 20, 252, 60, 5)
    rf_daily = rf / trading_days
    roll_vol = returns.rolling(roll_win).std() * np.sqrt(trading_days)
    roll_ret = returns.rolling(roll_win).mean() * trading_days
    roll_sh = (roll_ret - rf_daily) / roll_vol.replace(0, np.nan)

    tab1, tab2 = st.tabs(["Rolling volatility", "Rolling Sharpe"])
    with tab1:
        st.plotly_chart(px.line(roll_vol, x=roll_vol.index, y=roll_vol.columns), use_container_width=True)
    with tab2:
        st.plotly_chart(px.line(roll_sh, x=roll_sh.index, y=roll_sh.columns), use_container_width=True)

    st.subheader("Correlation heatmap")
    corr = returns.corr().round(2).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    heat = px.imshow(corr, text_auto=True, color_continuous_scale="RdBu", origin="lower", zmin=-1, zmax=1)
    st.plotly_chart(heat, use_container_width=True)

    st.subheader("Top movers (last N trading days)")
    lookback = st.slider("Lookback (days)", 20, 252, 60, 5, key="movers")
    r_tail = returns.tail(lookback)
    cum = (1 + r_tail).prod() - 1
    st.dataframe(cum.sort_values(ascending=False).to_frame("CumulativeReturn").head(15))

    st.subheader("Save your score")
    name = st.text_input("Your name or team", "")
    if name:
        row = pd.DataFrame([{
            "timestamp": datetime.utcnow().isoformat(),
            "name": name,
            "CAGR": cagr, "AnnVol": ann_vol, "Sharpe": sharpe, "MaxDD": max_dd
        }])
        csv_bytes = row.to_csv(index=False).encode()
        st.download_button("Download score row (CSV)", data=csv_bytes, file_name="score.csv", mime="text/csv")
else:
    st.info("Submit weights to run the simulation.")
