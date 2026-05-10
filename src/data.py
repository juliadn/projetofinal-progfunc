from pathlib import Path

import numpy as np
import pandas as pd

DOW30 = [
    "AAPL", "AMGN", "AMZN", "AXP", "BA", "CAT", "CRM", "CSCO",
    "CVX", "DIS", "GS", "HD", "HON", "IBM", "JNJ", "JPM", "KO",
    "MCD", "MMM", "MRK", "MSFT", "NKE", "NVDA", "PG", "SHW",
    "TRV", "UNH", "V", "VZ", "WMT",
]

H2_2025_START = "2025-07-01"
H2_2025_END   = "2025-12-31"
Q1_2025_START = "2025-01-01"
Q1_2025_END   = "2025-03-31"


def _fetch_returns(start: str, end: str) -> tuple[np.ndarray, list[str]]:
    import yfinance as yf
    prices = yf.download(DOW30, start=start, end=end, auto_adjust=True, progress=False)["Close"]
    prices = prices[DOW30]
    returns = prices.pct_change().dropna()
    return returns.values.astype(float), DOW30


def _load_csv(path: Path) -> tuple[np.ndarray, list[str]]:
    df = pd.read_csv(path)
    tickers = df.columns.tolist()
    return df.values.astype(float), tickers


def load_training_data(use_local: bool = False, csv_path: Path | None = None) -> tuple[np.ndarray, list[str]]:
    """Returns (returns_matrix [days x assets], tickers) for H2 2025."""
    if use_local:
        if csv_path is None:
            raise ValueError("csv_path required when use_local=True")
        return _load_csv(csv_path)
    try:
        print(f"Fetching H2 2025 data from Yahoo Finance ({H2_2025_START} → {H2_2025_END})...")
        data = _fetch_returns(H2_2025_START, H2_2025_END)
        print(f"  {data[0].shape[0]} trading days, {data[0].shape[1]} assets loaded.")
        return data
    except Exception as exc:
        print(f"API failed ({exc}), falling back to local CSV.")
        if csv_path is None:
            raise
        return _load_csv(csv_path)


def load_validation_data() -> tuple[np.ndarray, list[str]]:
    """Returns (returns_matrix, tickers) for Q1 2025 (backtest period)."""
    print(f"Fetching Q1 2025 data from Yahoo Finance ({Q1_2025_START} → {Q1_2025_END})...")
    data = _fetch_returns(Q1_2025_START, Q1_2025_END)
    print(f"  {data[0].shape[0]} trading days, {data[0].shape[1]} assets loaded.")
    return data
