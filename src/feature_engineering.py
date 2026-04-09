# src/feature_engineering.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def generate_features(
    df: pd.DataFrame,
    volatility_window: int = 14
):
    """
    Generates ML-ready features from raw crypto price data.

    Input:
        df with columns: Open, High, Low, Close, Volume

    Returns:
        feature_df  -> DataFrame with engineered features
        scaled_data -> numpy array scaled for ML
        scaler      -> fitted MinMaxScaler
    """

    feature_df = df.copy()

    # 1️⃣ Percentage return
    feature_df["return"] = feature_df["Close"].pct_change()

    # 2️⃣ Log return (finance standard)
    feature_df["log_return"] = np.log(
        feature_df["Close"] / feature_df["Close"].shift(1)
    )

    # 3️⃣ Volatility (rolling std)
    feature_df["volatility"] = (
        feature_df["return"].rolling(volatility_window).std()
    )

    # Drop initial NaNs
    feature_df.dropna(inplace=True)

    # 4️⃣ Select ML features
    ml_features = feature_df[
        ["Close", "volatility", "Volume"]
    ]

    # 5️⃣ Scale features
    scaler = MinMaxScaler()
    scaled_data = scaler.fit_transform(ml_features)

    return feature_df, scaled_data, scaler
