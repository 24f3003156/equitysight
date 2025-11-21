
import numpy as np
import pandas as pd
import yfinance as yf
from keras.models import load_model
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
import math
import os
from datetime import date

st.set_page_config(
    page_title="EquitySight",
    page_icon="💹",
    layout="wide",
)

st.markdown(
    """
    <style>

    /* Main App Background */
    .stApp {
        background: radial-gradient(circle at top left, #022c22 0%, #020617 40%, #000000 100%);
        font-family: -apple-system, BlinkMacSystemFont, system-ui, sans-serif;
    }

    /* Branding Top Bar */
    .branding-bar {
        width: 100%;
        padding: 0.8rem 1.2rem;
        background: linear-gradient(90deg, #064e3b, #0f766e);
        color: #ecfdf5;
        font-size: 1.25rem;
        font-weight: 600;
        border-bottom: 1px solid rgba(255,255,255,0.1);
        margin-bottom: 1rem;
        border-radius: 0.5rem;
    }

    .branding-sub {
        font-size: 0.80rem;
        font-weight: 400;
        color: #d1fae5;
        margin-top: -4px;
    }

    /* KPI Cards */
    .kpi-card {
        border-radius: 0.9rem;
        padding: 1rem 1.2rem;
        box-shadow: 0 15px 30px rgba(0,0,0,0.30);
        border: 1px solid rgba(255,255,255,0.05);
    }

    /* Chart Boxes */
    .chart-card {
        background: rgba(2, 10, 10, 0.55);
        padding: 1rem;
        border-radius: 1rem;
        border: 1px solid rgba(255,255,255,0.05);
        box-shadow: 0 20px 40px rgba(0,0,0,0.35);
        margin-bottom: 1rem;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        border-radius: 999px !important;
        padding: 0.45rem 1rem !important;
        margin-right: 0.4rem !important;
        font-size: 0.9rem !important;
        font-weight: 500 !important;
        color: #cbd5e1 !important;
        background: rgba(15,23,42,0.4) !important;
        border: 1px solid rgba(148,163,184,0.25) !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: linear-gradient(135deg,#0f766e,#14b8a6) !important;
        color: #ecfeff !important;
        border-color: #14b8a6 !important;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="branding-bar">
        EquitySight
        <div class="branding-sub">AI-driven equity analysis & predictive insights</div>
    </div>
    """,
    unsafe_allow_html=True,
)

if "recent_searches" not in st.session_state:
    st.session_state.recent_searches = []

model_path = os.path.join(os.path.dirname(__file__), "Stock Prediction Mode.keras")
model = load_model(model_path)

with st.sidebar:
    st.markdown("## Stock Selection")

    stock = st.text_input("Enter Stock Symbol", "GOOG").upper()

    st.markdown("### Date Range")
    default_start = date(2015, 11, 2)
    default_end = date(2025, 11, 1)
    start = st.date_input("Start Date", default_start)
    end = st.date_input("End Date", default_end)

    st.markdown("---")
    st.markdown("### Recent Searches")

    if stock:
        if stock not in st.session_state.recent_searches:
            st.session_state.recent_searches.insert(0, stock)
        else:
            st.session_state.recent_searches.remove(stock)
            st.session_state.recent_searches.insert(0, stock)

        st.session_state.recent_searches = st.session_state.recent_searches[:5]

    if st.session_state.recent_searches:
        for item in st.session_state.recent_searches:
            st.write(f"- {item}")
    else:
        st.caption("No searches yet.")

st.markdown(
    f"""
    <h1 style="margin-bottom:0.2rem; color:#ecfdf5;">EquitySight Dashboard</h1>
    <p style="color:#9ca3af; font-size:0.95rem;">
        Deep learning based equity price prediction
    </p>
    """,
    unsafe_allow_html=True,
)

if not stock:
    st.info("Enter a stock symbol in the sidebar to begin.")
    st.stop()

try:
    data = yf.download(stock, start=start, end=end)
except:
    st.error(f"Error fetching data for {stock}.")
    st.stop()

if data.empty:
    st.error(f"No data found for '{stock}'. Try another symbol.")
    st.stop()

data_train = pd.DataFrame(data["Close"][0 : int(len(data) * 0.80)])
data_test = pd.DataFrame(data["Close"][int(len(data) * 0.80) :])

scaler = MinMaxScaler(feature_range=(0, 1))
past_100 = data_train.tail(100)
data_test_full = pd.concat([past_100, data_test])
data_test_scaled = scaler.fit_transform(data_test_full)

x, y = [], []
for i in range(100, len(data_test_scaled)):
    x.append(data_test_scaled[i - 100 : i, 0])
    y.append(data_test_scaled[i, 0])
x, y = np.array(x), np.array(y)

predict = model.predict(x)

scale_val = 1 / scaler.scale_
predict = predict * scale_val
y = y * scale_val

dates = data_test_full.index[100:]

rmse = math.sqrt(mean_squared_error(y, predict))
actual_latest = y[-1]
predicted_latest = predict[-1][0]

trend_arrow = "↑" if predicted_latest > actual_latest else "↓"
trend_text = (
    "Possible upward trend" if predicted_latest > actual_latest else "Possible downward trend"
)

c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(
        f"""
        <div class="kpi-card" style="background:linear-gradient(135deg,#064e3b,#059669);">
            <div style="color:#a7f3d0;">LATEST ACTUAL PRICE</div>
            <div style="font-size:1.7rem; font-weight:650; color:white;">${actual_latest:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:
    st.markdown(
        f"""
        <div class="kpi-card" style="background:linear-gradient(135deg,#0f766e,#14b8a6);">
            <div style="color:#ccfbf1;">LATEST PREDICTED PRICE</div>
            <div style="font-size:1.7rem; font-weight:650; color:white;">${predicted_latest:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c3:
    st.markdown(
        f"""
        <div class="kpi-card" style="background:linear-gradient(135deg,#0891b2,#06b6d4);">
            <div style="color:#ecfeff;">MODEL RMSE</div>
            <div style="font-size:1.7rem; font-weight:650; color:white;">{rmse:.2f}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    f"""
    <div style="margin-top:0.7rem; padding:0.7rem 1rem;
                border-radius:0.75rem; background-color:#ecfdf5;
                border:1px solid #6ee7b7;">
        <span style="color:#064e3b;">
            {trend_arrow} <strong>{trend_text}</strong>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

ma50 = data["Close"].rolling(50).mean()
ma100 = data["Close"].rolling(100).mean()
ma200 = data["Close"].rolling(200).mean()

def styled_chart(fig):
    st.markdown('<div class="chart-card">', unsafe_allow_html=True)
    st.pyplot(fig)
    st.markdown('</div>', unsafe_allow_html=True)

# Chart 1 — MA50
fig1 = plt.figure(figsize=(10, 5))
plt.plot(ma50, label="MA50")
plt.plot(data["Close"], label="Close")
plt.legend(); plt.title(f"{stock} — 50-Day Moving Average")
plt.xticks(rotation=45)

# Chart 2 — MA50 & MA100
fig2 = plt.figure(figsize=(10, 5))
plt.plot(ma50, label="MA50")
plt.plot(ma100, label="MA100")
plt.plot(data["Close"], label="Close")
plt.legend(); plt.title(f"{stock} — 50 & 100-Day Moving Averages")
plt.xticks(rotation=45)

# Chart 3 — MA100 & MA200
fig3 = plt.figure(figsize=(10, 5))
plt.plot(ma100, label="MA100")
plt.plot(ma200, label="MA200")
plt.plot(data["Close"], label="Close")
plt.legend(); plt.title(f"{stock} — 100 & 200-Day Moving Averages")
plt.xticks(rotation=45)

# Chart 4 — Actual vs Predicted
fig4 = plt.figure(figsize=(10, 5))
plt.plot(dates, y, label="Actual")
plt.plot(dates, predict, label="Predicted")
plt.legend(); plt.title(f"{stock} — Actual vs Predicted Prices")
plt.xticks(rotation=45)

# ---------------- Tabs ----------------
tab_over, tab_ma, tab_pred, tab_data = st.tabs(
    ["Overview", "Moving Averages", "Predictions", "Data"]
)

with tab_over:
    st.subheader("Price Overview")
    fig_over = plt.figure(figsize=(10, 5))
    plt.plot(data["Close"])
    plt.title(f"{stock} Closing Price")
    plt.xticks(rotation=45)
    styled_chart(fig_over)

with tab_ma:
    st.subheader("Moving Averages")
    cA, cB = st.columns(2)
    with cA: styled_chart(fig1)
    with cB: styled_chart(fig2)
    styled_chart(fig3)

with tab_pred:
    st.subheader("Predictions")
    styled_chart(fig4)
    st.write(f"RMSE: {rmse:.2f}")
    st.write(f"Latest Actual: ${actual_latest:.2f}")
    st.write(f"Latest Predicted: ${predicted_latest:.2f}")

with tab_data:
    st.subheader("Raw Stock Data")
    st.dataframe(data, use_container_width=True)
