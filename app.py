
# app.py

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime
import time

from src.data_loader import load_bitcoin_data
from src.feature_engineering import generate_features
from src.regime_model import load_hmm
from tensorflow.keras.models import load_model
from dashboards.fear_greed_dashboard import show_fear_greed_dashboard

# ==============================
# PAGE CONFIG
# ==============================
st.set_page_config(
    page_title="Crypto Market Intelligence",
    layout="wide"
)

st.title("📊 Crypto Market Intelligence Dashboard")
st.caption("Live risk prediction and market regime detection")

# ==============================
# LOAD DATA
# ==============================
df = load_bitcoin_data()
features_df, scaled_data, _ = generate_features(df)

# ==============================
# LOAD MODELS
# ==============================
lstm_model = load_model("models/lstm_risk_model.h5")
hmm_model = load_hmm("models/hmm_regime_model.pkl")

# ==============================
# DATE & LIVE TIME
# ==============================
market_date = df.index[-1].date()

time_placeholder = st.empty()
time_placeholder.markdown(
    f"""
     **Market Data Date:** `{market_date}`  
    ⏱️ **Live System Time:** `{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}`
    """
)

# ==============================
# COMPUTE MARKET REGIME (HMM)
# ==============================
states = hmm_model.predict(
    features_df[["return", "volatility"]].values
)
features_df["state"] = states

state_means = (
    features_df.groupby("state")["return"]
    .mean()
    .sort_values()
)

state_order = state_means.index.tolist()
regime_map = {
    state_order[0]: "Bear",
    state_order[1]: "Sideways",
    state_order[2]: "Bull"
}

features_df["regime"] = features_df["state"].map(regime_map)
current_regime = features_df["regime"].iloc[-1]

# ==============================
# COMPUTE RISK (LSTM)
# ==============================
TIME_STEPS = 30

if len(scaled_data) >= TIME_STEPS:
    X_input = np.expand_dims(scaled_data[-TIME_STEPS:], axis=0)
    prediction = lstm_model.predict(X_input, verbose=0)
    risk_class = int(np.argmax(prediction))
    risk_confidence = float(np.max(prediction)) * 100
else:
    risk_class = None
    risk_confidence = None

risk_map = {
    0: ("🟢 Low Risk", "green"),
    1: ("🟡 Medium Risk", "orange"),
    2: ("🔴 High Risk", "red")
}

risk_text, risk_color = risk_map.get(
    risk_class, ("N/A", "gray")
)

# ==============================
# TOP METRICS
# ==============================
col1, col2, col3, col4 = st.columns(4)

current_price = float(df["Close"].iloc[-1])
current_vol = float(features_df["volatility"].iloc[-1])

col1.metric(" BTC Price", f"${current_price:,.2f}")
col2.metric(" Volatility", f"{current_vol:.5f}")
col3.metric(" Risk Level", risk_text)
col4.metric(" Market Regime", current_regime)

# ==============================
# TABS
# ==============================
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Price Overview",
        "Volatility Analysis",
        "Risk Prediction",
        "Market Regime",
        "Fear & Greed"
    ]
)

# ==============================
# TAB 1: PRICE OVERVIEW
# ==============================
with tab1:
    st.subheader("Bitcoin Closing Price")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(df.index, df["Close"], color="green")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    st.pyplot(fig)

# ==============================
# TAB 2: VOLATILITY ANALYSIS
# ==============================
with tab2:
    st.subheader(" Recent Market Volatility (Last 20 Days)")

    st.write(
        "This graph shows the evolution of Bitcoin volatility over the "
        "most recent 14 days, helping assess current market instability."
    )

    # Select last 14 days
    recent_vol = features_df.tail(14)

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.plot(
        recent_vol.index,
        recent_vol["volatility"],
        color="red",
        marker="o",
        linewidth=2
    )

    ax.set_title("20-Day Volatility Trend (Recent)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Volatility")
    ax.grid(True)

    st.pyplot(fig)

    # Interpretation
    st.markdown("### 🔍 Interpretation")

    if recent_vol["volatility"].iloc[-1] > recent_vol["volatility"].mean():
        st.warning(" Volatility is increasing → Risk may be rising")
    else:
        st.success(" Volatility is stable or decreasing → Market is calming")

# ==============================
# TAB 3: RISK PREDICTION
# ==============================
with tab3:
    st.subheader("⚠️ Market Risk Prediction (LSTM)")

    st.markdown(
        f"<h2 style='color:{risk_color}'>{risk_text}</h2>",
        unsafe_allow_html=True
    )

    if risk_confidence:
        st.write(f"Prediction confidence: **{risk_confidence:.2f}%**")

    st.markdown("###  Interpretation")

    if risk_class == 2:
        st.write(
            "- High volatility detected\n"
            "- Large price fluctuations\n"
            "- Market conditions are risky"
        )
    elif risk_class == 1:
        st.write(
            "- Moderate volatility\n"
            "- Uncertain market behavior\n"
            "- Caution advised"
        )
    elif risk_class == 0:
        st.write(
            "- Stable market\n"
            "- Lower volatility\n"
            "- Favorable conditions"
        )

# ==============================
# TAB 4: MARKET REGIME
# ==============================
with tab4:
    st.subheader(" Recent Market Regime (Last 20 Days)")

    st.write(
        "This visualization shows how Bitcoin market regimes have evolved "
        "over the most recent 14 days, focusing on the current market phase."
    )

    # Select last 14 days
    recent_regime = features_df.tail(14)

    fig, ax = plt.subplots(figsize=(10, 4))

    colors = {
        "Bull": "green",
        "Bear": "red",
        "Sideways": "gray"
    }

    for regime, color in colors.items():
        subset = recent_regime[recent_regime["regime"] == regime]
        ax.scatter(
            subset.index,
            subset["Close"],
            label=regime,
            color=color,
            s=80,
            alpha=0.8
        )

    ax.plot(
        recent_regime.index,
        recent_regime["Close"],
        color="black",
        alpha=0.3,
        linewidth=1
    )

    ax.set_title("Market Regime Evolution – Last 20 Days")
    ax.set_xlabel("Date")
    ax.set_ylabel("Price (USD)")
    ax.legend()
    ax.grid(True)

    st.pyplot(fig)

    # Current regime summary
    st.markdown("### 📌 Current Market Regime")

    current_regime = recent_regime["regime"].iloc[-1]

    if current_regime == "Bull":
        st.success("🟢 Bull Market – Uptrend momentum")
    elif current_regime == "Bear":
        st.error("🔴 Bear Market – Downtrend pressure")
    else:
        st.warning("⚪ Sideways Market – Consolidation phase")

with tab5:
    show_fear_greed_dashboard(features_df)

# ==============================
# LIVE TIME REFRESH (1 second)
# ==============================
time.sleep(1)
st.rerun()
