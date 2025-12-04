import streamlit as st
import pandas as pd
import numpy as np
import warnings
import time
from yahooquery import Ticker
from sklearn.ensemble import RandomForestRegressor
import plotly.graph_objects as go

# Suppress warnings
warnings.filterwarnings("ignore", category=FutureWarning)

# =========================
# Streamlit Page Setup
# =========================
st.set_page_config(
    page_title="Indian Stock Performance Dashboard",
    page_icon="📊",
    layout="wide",
)

st.title("📊 Real-Time Indian Stock Performance & Prediction Dashboard")
st.markdown(
    "Visualize **NSE-listed stocks**, analyze moving averages & valuation trends, and predict future prices using **Machine Learning (Random Forest)**. "
    "Hover over the chart to see the **Estimated Historical P/E ratio** and **Dynamic Market Cap** at that time."
)

# =========================
# Sidebar Input
# =========================
st.sidebar.header("Stock Selection")
ticker_input = st.sidebar.text_input(
    "Enter NSE Stock Symbol (e.g., RELIANCE, TCS, INFY, SBIN, HDFCBANK):", "RELIANCE"
).upper()

period = st.sidebar.selectbox(
    "Select period for analysis:",
    ["1mo", "3mo", "6mo", "1y", "5y"],
    index=3,
)

# =========================
# Fetch Data + Fundamentals (with retry + cache)
# =========================
@st.cache_data(ttl=600)
def fetch_stock_data_with_dynamic_valuation(ticker, period):
    """Fetch historical data and compute Estimated P/E & Dynamic Market Cap using shares outstanding."""
    yf_ticker = ticker if ticker.endswith(".NS") else f"{ticker}.NS"

    for attempt in range(3):
        try:
            t = Ticker(yf_ticker)
            hist = t.history(period=period)

            if not isinstance(hist, pd.DataFrame) or hist.empty:
                raise Exception("Empty data received")

            # Clean and format data
            hist = hist.reset_index()
            if "symbol" in hist.columns:
                hist = hist[hist["symbol"] == yf_ticker]
            hist["date"] = pd.to_datetime(hist["date"], utc=True).dt.tz_localize(None)
            hist = hist.rename(columns={"date": "Date", "close": "Close", "volume": "Volume"})
            hist = hist[["Date", "Close", "Volume"]].sort_values("Date")

            # Get fundamentals
            key_data = t.key_stats
            fundamentals = t.summary_detail
            eps_ttm = None
            market_cap_now = None
            pe_ratio = None
            shares_outstanding = None

            if key_data and yf_ticker in key_data:
                eps_ttm = key_data[yf_ticker].get("trailingEps", None)
                pe_ratio = key_data[yf_ticker].get("trailingPE", None)
                market_cap_now = key_data[yf_ticker].get("marketCap", None)
                shares_outstanding = key_data[yf_ticker].get("sharesOutstanding", None)

            if not market_cap_now and fundamentals and yf_ticker in fundamentals:
                market_cap_now = fundamentals[yf_ticker].get("marketCap", None)

            # Compute Estimated P/E per day (based on EPS TTM)
            if eps_ttm and eps_ttm > 0:
                hist["Estimated_PE"] = hist["Close"] / eps_ttm
            else:
                hist["Estimated_PE"] = np.nan

            # Compute Dynamic Market Cap (based on price × shares outstanding)
            if shares_outstanding and shares_outstanding > 0:
                hist["Market_Cap"] = hist["Close"] * shares_outstanding
            elif market_cap_now and hist["Close"].iloc[-1] > 0:
                # Estimate shares from current market cap if missing
                shares_est = market_cap_now / hist["Close"].iloc[-1]
                hist["Market_Cap"] = hist["Close"] * shares_est
            else:
                hist["Market_Cap"] = np.nan

            # Add Moving Averages
            hist["SMA_50"] = hist["Close"].rolling(window=50).mean()
            hist["EMA_50"] = hist["Close"].ewm(span=50, adjust=False).mean()

            return hist, eps_ttm, pe_ratio, market_cap_now, shares_outstanding

        except Exception as e:
            if "429" in str(e):
                st.warning(f"⚠️ Yahoo is limiting requests. Retrying in 5s... (Attempt {attempt+1}/3)")
                time.sleep(5)
                continue
            else:
                st.error(f"Error fetching {ticker}: {e}")
                return pd.DataFrame(), None, None, None, None

    st.error("🚫 Yahoo Finance is temporarily blocking data. Please refresh after a few minutes.")
    return pd.DataFrame(), None, None, None, None


# =========================
# Fetch Stock Data
# =========================
data, eps_ttm, pe_ratio, market_cap_now, shares_outstanding = fetch_stock_data_with_dynamic_valuation(ticker_input, period)

if data.empty:
    st.error("❌ No data found for this stock. Try another ticker or date range.")
    st.stop()

# =========================
# Sidebar Fundamentals
# =========================
st.sidebar.markdown("---")
st.sidebar.subheader("📊 Stock Fundamentals")

if eps_ttm:
    st.sidebar.metric("EPS (TTM)", f"₹{eps_ttm:.2f}")
else:
    st.sidebar.write("EPS (TTM): Data unavailable")

if pe_ratio:
    st.sidebar.metric("Current P/E", f"{pe_ratio:.2f}")
else:
    st.sidebar.write("Current P/E: Data unavailable")

if shares_outstanding:
    st.sidebar.metric("Shares Outstanding", f"{shares_outstanding/1e7:,.2f} Cr")
else:
    st.sidebar.write("Shares Outstanding: Data unavailable")

if market_cap_now:
    st.sidebar.metric("Current Market Cap", f"₹{market_cap_now/1e7:,.2f} Cr")
else:
    st.sidebar.write("Market Cap: Data unavailable")

# =========================
# Stock Price Chart + Dynamic Hover
# =========================
st.subheader(f"📈 {ticker_input.upper()} Price, P/E, and Dynamic Market Cap")

hover_text = []
for _, row in data.iterrows():
    pe_val = f"{row['Estimated_PE']:.2f}" if not np.isnan(row['Estimated_PE']) else "N/A"
    mcap_val = f"₹{row['Market_Cap']/1e7:,.2f} Cr" if not np.isnan(row['Market_Cap']) else "N/A"
    hover_text.append(
        f"Date: {row['Date'].strftime('%Y-%m-%d')}<br>"
        f"Price: ₹{row['Close']:.2f}<br>"
        f"Est. P/E: {pe_val}<br>"
        f"Market Cap: {mcap_val}"
    )

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=data["Date"], y=data["Close"], mode="lines", name="Close Price",
    line=dict(color="cyan"), hovertext=hover_text, hoverinfo="text"
))
fig.add_trace(go.Scatter(x=data["Date"], y=data["SMA_50"], mode="lines", name="SMA 50", line=dict(color="orange", dash="dot")))
fig.add_trace(go.Scatter(x=data["Date"], y=data["EMA_50"], mode="lines", name="EMA 50", line=dict(color="limegreen", dash="dash")))

fig.update_layout(
    xaxis_title="Date",
    yaxis_title="Price (INR)",
    template="plotly_dark",
    hovermode="x unified",
    height=500,
)
st.plotly_chart(fig, use_container_width=True)

# =========================
# Volume Chart
# =========================
st.subheader("📊 Volume Analysis")

fig_vol = go.Figure()
fig_vol.add_trace(go.Bar(x=data["Date"], y=data["Volume"], name="Volume", marker_color="steelblue"))
fig_vol.update_layout(
    xaxis_title="Date",
    yaxis_title="Volume (Shares)",
    template="plotly_dark",
    hovermode="x unified",
    height=400,
)
st.plotly_chart(fig_vol, use_container_width=True)

# =========================
# Random Forest Prediction
# =========================
st.subheader("🤖 30-Day Future Price Prediction (Random Forest)")

data["Days"] = np.arange(len(data))
X = data[["Days"]]
y = data["Close"]

model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X, y)

future_days = np.arange(len(data), len(data) + 30)
future_pred = model.predict(future_days.reshape(-1, 1))
future_dates = pd.date_range(data["Date"].iloc[-1], periods=31, freq="D")[1:]

fig_pred = go.Figure()
fig_pred.add_trace(go.Scatter(x=data["Date"], y=data["Close"], mode="lines", name="Historical", line=dict(color="skyblue")))
fig_pred.add_trace(go.Scatter(x=future_dates, y=future_pred, mode="lines", name="Predicted (30 Days)", line=dict(color="gold", dash="dot")))

fig_pred.update_layout(
    xaxis_title="Date",
    yaxis_title="Price (INR)",
    template="plotly_dark",
    hovermode="x unified",
    height=500,
)
st.plotly_chart(fig_pred, use_container_width=True)

st.success(f"✅ Data and prediction loaded successfully for **{ticker_input}.NS**!")

# =========================
# Download CSV Option
# =========================
csv = data.to_csv(index=False).encode('utf-8')
st.download_button(
    label="💾 Download Stock Data (CSV)",
    data=csv,
    file_name=f"{ticker_input}_stock_data.csv",
    mime="text/csv",
)
