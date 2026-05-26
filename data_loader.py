"""
Data loader for Nifty 50 intraday data.

Primary source: yfinance (^NSEI, free but limited to ~60 days of 5-min data).
Fallback: user-supplied CSV with columns [datetime, open, high, low, close, volume].
"""

from __future__ import annotations

import pandas as pd
import yfinance as yf


IST = "Asia/Kolkata"


def load_from_yfinance(
    ticker: str = "^NSEI",
    period: str = "60d",
    interval: str = "5m",
) -> pd.DataFrame:
    """Fetch intraday OHLCV from Yahoo Finance.

    Tickers:
      - ^NSEI    : Nifty 50
      - ^BSESN   : BSE Sensex
      - ^NSEBANK : Bank Nifty

    yfinance limits:
      - 1m interval: last 7 days
      - 5m / 15m / 30m / 60m / 90m: last 60 days
      - 1d: 50+ years
    """
    df = yf.download(
        ticker,
        period=period,
        interval=interval,
        auto_adjust=False,
        progress=False,
    )

    if df.empty:
        raise RuntimeError(
            "yfinance returned no data. Possible reasons: weekend/holiday, "
            "rate limit, or interval/period combination not supported."
        )

    # yfinance returns MultiIndex columns when downloading - flatten them
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.rename(columns=str.lower)
    df.index.name = "datetime"

    # Convert to IST so 9:15-15:30 NSE session times work cleanly
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC").tz_convert(IST)
    else:
        df.index = df.index.tz_convert(IST)

    df = df[["open", "high", "low", "close", "volume"]].copy()
    df = df.dropna()
    return df


def load_from_csv(path: str) -> pd.DataFrame:
    """Load OHLCV from a CSV file.

    Expected columns: datetime, open, high, low, close, volume
    The datetime column should be IST or include timezone info.
    """
    df = pd.read_csv(path, parse_dates=["datetime"])
    df = df.set_index("datetime")

    if df.index.tz is None:
        df.index = df.index.tz_localize(IST)
    else:
        df.index = df.index.tz_convert(IST)

    df.columns = [c.lower() for c in df.columns]
    required = {"open", "high", "low", "close", "volume"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")

    return df[["open", "high", "low", "close", "volume"]].dropna()


def filter_market_hours(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only NSE regular session: 09:15 to 15:30 IST."""
    return df.between_time("09:15", "15:30")
