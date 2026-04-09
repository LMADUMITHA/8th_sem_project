# src/regime_model.py

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
import joblib


def train_hmm(feature_df, n_states=3):
    """
    Trains an HMM for market regime detection.

    Input:
        feature_df with columns: return, volatility

    Returns:
        trained HMM model
        regime labels
        regime name mapping
    """

    data = feature_df[["return", "volatility"]].values

    model = GaussianHMM(
        n_components=n_states,
        covariance_type="full",
        n_iter=1000,
        random_state=42
    )

    model.fit(data)

    hidden_states = model.predict(data)

    feature_df = feature_df.copy()
    feature_df["state"] = hidden_states

    # Label states based on average return
    state_means = (
        feature_df.groupby("state")["return"]
        .mean()
        .sort_values()
    )

    regime_map = {}
    sorted_states = state_means.index.tolist()

    regime_map[sorted_states[0]] = "Bear"
    regime_map[sorted_states[1]] = "Sideways"
    regime_map[sorted_states[2]] = "Bull"

    feature_df["regime"] = feature_df["state"].map(regime_map)

    return model, feature_df, regime_map


def save_hmm(model, path):
    joblib.dump(model, path)


def load_hmm(path):
    return joblib.load(path)
