# src/data_loader.py

import yfinance as yf
import pandas as pd
from pathlib import Path


DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / "bitcoin.csv"


def load_bitcoin_data(
    symbol: str = "BTC-USD",
    start_date: str = "2018-01-01",
    save_csv: bool = True
) -> pd.DataFrame:
    """
    Fetches Bitcoin market data and optionally saves to CSV.
    """

    df = yf.download(
        symbol,
        start=start_date,
        progress=False
    )

    if df.empty:
        raise ValueError("No data fetched from Yahoo Finance")

    # Keep required columns
    df = df[["Open", "High", "Low", "Close", "Volume"]]
    df.dropna(inplace=True)
    df.index = pd.to_datetime(df.index)

    # ✅ Save to CSV
    if save_csv:
        df.to_csv(CSV_PATH)
    
    return df
