import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# ===== PAGE SETUP =====
st.set_page_config(page_title="Portfolio Optimiser", layout="wide", page_icon="🎯")

st.markdown("""
    <style>
    .main { background-color: #0e1117; }
    h1 { color: #00d4aa; }
    h2 { color: #ffffff; border-bottom: 2px solid #00d4aa; padding-bottom: 5px; }
    </style>
""", unsafe_allow_html=True)

# ===== SIDEBAR =====
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    tickers_input = st.text_input(
        "🔍 Enter Stock Tickers",
        value="AAPL, MSFT, GOOGL, NVDA",
        help="Minimum 2 stocks, maximum 10"
    )

    period = st.selectbox(
        "📅 Historical Data Period",
        ["6mo", "1y", "2y", "5y"],
        index=1
    )

    num_portfolios = st.slider(
        "🎲 Number of Random Portfolios",
        min_value=1000,
        max_value=10000,
        value=5000,
        step=1000
    )

    st.markdown("---")
    st.caption("Based on Markowitz Modern Portfolio Theory (1952)")

tickers = [t.strip().upper() for t in tickers_input.split(",")]

# ===== HEADER =====
st.title("🎯 Portfolio Optimiser")
st.markdown("##### Find the mathematically perfect mix of stocks using Nobel Prize winning theory")
st.markdown("---")

# ===== FETCH DATA =====
with st.spinner("⏳ Fetching stock data..."):
    close_prices = {}
    for ticker in tickers:
        try:
            data = yf.Ticker(ticker).history(period=period)
            if not data.empty:
                close_prices[ticker] = data["Close"]
            else:
                st.warning(f"⚠️ No data for {ticker} — skipping!")
        except:
            st.warning(f"⚠️ Could not fetch {ticker}")

if len(close_prices) < 2:
    st.error("❌ Need at least 2 valid stocks to optimise!")
    st.stop()

df = pd.DataFrame(close_prices).dropna()

# ===== CALCULATE DAILY RETURNS =====
returns = df.pct_change().dropna()
mean_returns = returns.mean() * 252        # Annualised (252 trading days)
cov_matrix = returns.cov() * 252           # Annualised covariance

num_assets = len(close_prices)

# ===== RUN SIMULATION =====
st.subheader("📊 Efficient Frontier — All Possible Portfolios")

with st.spinner(f"🎲 Simulating {num_portfolios:,} random portfolios..."):
    results = []

    for _ in range(num_portfolios):
        # Generate random weights that add up to 100%
        weights = np.random.random(num_assets)
        weights = weights / np.sum(weights)

        # Calculate portfolio return and risk
        port_return = np.dot(weights, mean_returns)
        port_risk = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

        # Sharpe ratio = return / risk (higher is better)
        sharpe = port_return / port_risk

        results.append({
            "Return": port_return,
            "Risk": port_risk,
            "Sharpe": sharpe,
            "Weights": weights
        })

results_df = pd.DataFrame(results)

# ===== FIND BEST PORTFOLIO =====
best_idx = results_df["Sharpe"].idxmax()
best = results_df.iloc[best_idx]

# ===== PLOT EFFICIENT FRONTIER =====
fig, ax = plt.subplots(figsize=(8, 5))
fig.patch.set_facecolor('#0e1117')
ax.set_facecolor('#0e1117')

# Plot all portfolios coloured by Sharpe ratio
scatter = ax.scatter(
    results_df["Risk"],
    results_df["Return"],
    c=results_df["Sharpe"],
    cmap="RdYlGn",
    alpha=0.5,
    s=10
)

# Highlight the best portfolio
ax.scatter(
    best["Risk"],
    best["Return"],
    color="#00d4aa",
    s=200,
    zorder=5,
    marker="*",
    label="⭐ Optimal Portfolio"
)

plt.colorbar(scatter, ax=ax, label="Sharpe Ratio").ax.yaxis.label.set_color('white')
ax.set_xlabel("Risk (Standard Deviation)", color='white')
ax.set_ylabel("Expected Annual Return", color='white')
ax.set_title("Efficient Frontier", color='white', fontsize=16)
ax.tick_params(colors='white')
ax.legend(facecolor='#1a1a2e', labelcolor='white', fontsize=12)
ax.grid(True, alpha=0.2)
ax.spines['bottom'].set_color('#444')
ax.spines['left'].set_color('#444')
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)

st.pyplot(fig)

# ===== OPTIMAL PORTFOLIO BREAKDOWN =====
st.markdown("---")
st.subheader("⭐ Your Optimal Portfolio")

col1, col2, col3 = st.columns(3)
with col1:
    st.metric("📈 Expected Annual Return", f"{best['Return']*100:.2f}%")
with col2:
    st.metric("📉 Expected Risk", f"{best['Risk']*100:.2f}%")
with col3:
    st.metric("⚡ Sharpe Ratio", f"{best['Sharpe']:.2f}")

st.markdown("### 💼 How to split your money")

weights_df = pd.DataFrame({
    "Stock": list(close_prices.keys()),
    "Allocation %": [round(w * 100, 2) for w in best["Weights"]]
}).sort_values("Allocation %", ascending=False)

# Plot allocation as pie chart
col_left, col_right = st.columns(2)

with col_left:
    st.dataframe(weights_df, use_container_width=True, hide_index=True)

with col_right:
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    fig2.patch.set_facecolor('#0e1117')
    colors = ['#00d4aa', '#4169e1', '#ff4b4b', '#ffd700', '#ff8c00']
    ax2.pie(
        weights_df["Allocation %"],
        labels=weights_df["Stock"],
        autopct='%1.1f%%',
        colors=colors[:len(weights_df)],
        textprops={'color': 'white'}
    )
    ax2.set_facecolor('#0e1117')
    st.pyplot(fig2)

st.markdown("---")
st.success("✅ Optimisation complete! Try changing stocks or increasing portfolios in the sidebar ☝️")