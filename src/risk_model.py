# src/risk_model.py

import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import load_model


# ==============================
# RISK LABELING
# ==============================
def create_risk_labels(volatility):
    low = volatility.quantile(0.33)
    high = volatility.quantile(0.66)

    labels = []
    for v in volatility:
        if v < low:
            labels.append(0)      # Low risk
        elif v < high:
            labels.append(1)     # Medium risk
        else:
            labels.append(2)     # High risk
    return np.array(labels)


# ==============================
# SEQUENCE CREATION
# ==============================
def create_sequences(X, y, time_steps=30):
    Xs, ys = [], []
    for i in range(len(X) - time_steps):
        Xs.append(X[i:i + time_steps])
        ys.append(y[i + time_steps])
    return np.array(Xs), np.array(ys)


# ==============================
# LSTM MODEL
# ==============================
def build_lstm(input_shape):
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=input_shape),
        Dropout(0.2),
        LSTM(32),
        Dropout(0.2),
        Dense(3, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


# ==============================
# TRAINING
# ==============================
def train_lstm(X, y, epochs=15, batch_size=32):
    y_cat = to_categorical(y, num_classes=3)

    model = build_lstm(input_shape=(X.shape[1], X.shape[2]))

    model.fit(
        X, y_cat,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.2,
        verbose=1
    )

    return model


# ==============================
# LOAD MODEL
# ==============================
def load_lstm_model(path):
    return load_model(path)
