import streamlit as st
import numpy as np
import matplotlib.pyplot as plt

def show_fear_greed_dashboard(features_df):
    """
    Displays the Fear & Greed dashboard section.
    """

    st.subheader("Fear & Greed Sentiment Dashboard")

    # ==============================
    # COMPUTE FEAR & GREED SCORE
    # ==============================
    recent = features_df.tail(14)

    avg_vol = recent["volatility"].mean()
    avg_ret = recent["return"].mean()

    score = 50
    score -= avg_vol * 100      # volatility → fear
    score += avg_ret * 200      # returns → greed

    fear_greed = int(np.clip(score, 0, 100))

    # ==============================
    # TOP METRICS
    # ==============================
    col1, col2 = st.columns(2)

    with col1:
        st.metric("Fear & Greed Index", fear_greed)

    with col2:
        if fear_greed < 25:
            st.error("🔴 Extreme Fear")
        elif fear_greed < 50:
            st.warning("🟠 Fear")
        elif fear_greed < 75:
            st.success("🟢 Greed")
        else:
            st.success("🟢 Extreme Greed")

    st.markdown("---")

    # ==============================
    # TREND GRAPH (LAST 14 DAYS)
    # ==============================
    st.subheader("📈 Sentiment Trend (Last 20 Days)")

    trend = []
    for i in range(14):
        window = features_df.iloc[-14+i : -i if i != 0 else None]
        vol = window["volatility"].mean()
        ret = window["return"].mean()
        s = np.clip(50 - vol*100 + ret*200, 0, 100)
        trend.append(s)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(recent.index, trend, marker="o", color="orange")
    ax.set_ylabel("Fear & Greed Index")
    ax.set_xlabel("Date")
    ax.set_title("Fear & Greed Index – Recent Evolution")
    ax.grid(True)

    st.pyplot(fig)

    # ==============================
    # INTERPRETATION
    # ==============================
    st.subheader(" Interpretation")
    st.write(
        """
        - Fear reflects panic-driven selling and risk aversion  
        - Greed reflects optimism and aggressive buying  
        - Extreme values may indicate potential market reversals  
        """
    )
