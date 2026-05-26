"""
Indicators and signal generation for the ORB + Supertrend strategy.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Indicators
# ---------------------------------------------------------------------------

def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index using Wilder's smoothing."""
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    avg_gain = gain.ewm(alpha=1 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, adjust=False).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def atr(df: pd.DataFrame, period: int = 10) -> pd.Series:
    """Average True Range using Wilder's smoothing."""
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1 / period, adjust=False).mean()


def adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average Directional Index. Measures trend strength regardless of direction.

    ADX > 25 typically means trending market (good for breakout strategies).
    ADX < 20 means choppy/ranging market (avoid breakout entries).
    """
    high, low, close = df["high"], df["low"], df["close"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_val = tr.ewm(alpha=1 / period, adjust=False).mean()
    plus_di = 100 * plus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_val.replace(0, np.nan)
    minus_di = 100 * minus_dm.ewm(alpha=1 / period, adjust=False).mean() / atr_val.replace(0, np.nan)

    dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.ewm(alpha=1 / period, adjust=False).mean()


def supertrend(df: pd.DataFrame, period: int = 10, multiplier: float = 3.0) -> pd.DataFrame:
    """Supertrend indicator.

    Returns a DataFrame with columns:
      - supertrend: the line value
      - direction: +1 for bullish (price above), -1 for bearish
    """
    hl2 = (df["high"] + df["low"]) / 2
    atr_val = atr(df, period)

    upper = hl2 + multiplier * atr_val
    lower = hl2 - multiplier * atr_val

    n = len(df)
    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    direction = np.full(n, 1)
    st = np.full(n, np.nan)
    close = df["close"].values

    for i in range(n):
        if i == 0:
            final_upper[i] = upper.iloc[i]
            final_lower[i] = lower.iloc[i]
            direction[i] = 1
            st[i] = final_lower[i]
            continue

        # Trailing upper band
        if upper.iloc[i] < final_upper[i - 1] or close[i - 1] > final_upper[i - 1]:
            final_upper[i] = upper.iloc[i]
        else:
            final_upper[i] = final_upper[i - 1]

        # Trailing lower band
        if lower.iloc[i] > final_lower[i - 1] or close[i - 1] < final_lower[i - 1]:
            final_lower[i] = lower.iloc[i]
        else:
            final_lower[i] = final_lower[i - 1]

        # Direction flip rules
        prev_dir = direction[i - 1]
        if prev_dir == 1 and close[i] < final_lower[i]:
            direction[i] = -1
        elif prev_dir == -1 and close[i] > final_upper[i]:
            direction[i] = 1
        else:
            direction[i] = prev_dir

        st[i] = final_lower[i] if direction[i] == 1 else final_upper[i]

    return pd.DataFrame(
        {"supertrend": st, "direction": direction},
        index=df.index,
    )


# ---------------------------------------------------------------------------
# Opening Range
# ---------------------------------------------------------------------------

def compute_opening_range(df: pd.DataFrame, n_candles: int = 3) -> pd.DataFrame:
    """For each trading day, compute the opening range high/low.

    Opening range = first `n_candles` of the session.
    Returns the input df augmented with `or_high`, `or_low`, `or_ready` columns.
    `or_ready` is True only AFTER the opening range is fully formed.
    """
    df = df.copy()
    df["date"] = df.index.date

    or_high_map = {}
    or_low_map = {}

    for date, day_df in df.groupby("date"):
        if len(day_df) < n_candles:
            continue
        first_n = day_df.iloc[:n_candles]
        or_high_map[date] = first_n["high"].max()
        or_low_map[date] = first_n["low"].min()

    df["or_high"] = df["date"].map(or_high_map)
    df["or_low"] = df["date"].map(or_low_map)

    # or_ready: True for candles AFTER the n-th candle of the day
    df["bar_of_day"] = df.groupby("date").cumcount()
    df["or_ready"] = df["bar_of_day"] >= n_candles

    return df


# ---------------------------------------------------------------------------
# Signal generation
# ---------------------------------------------------------------------------

def generate_signals(
    df: pd.DataFrame,
    or_candles: int = 3,
    st_period: int = 10,
    st_mult: float = 3.0,
    rsi_period: int = 14,
    rsi_long: float = 55.0,
    rsi_short: float = 45.0,
    use_adx_filter: bool = True,
    adx_period: int = 14,
    adx_threshold: float = 25.0,
    use_volume_filter: bool = True,
    volume_ma_period: int = 20,
    volume_mult: float = 1.2,
) -> pd.DataFrame:
    """Generate entry signals.

    Strict mode (default): requires ALL of:
      - ORB break
      - Supertrend agreement
      - RSI confirmation
      - ADX > threshold (trending market)
      - Volume > volume_mult * 20-bar volume MA (genuine breakout, not noise)

    Returns df with added columns:
      - rsi, supertrend, st_dir, adx, vol_ma, or_high, or_low, or_ready
      - signal: +1 (buy CE), -1 (buy PE), 0 (no signal)
    """
    df = compute_opening_range(df, or_candles)
    df["rsi"] = rsi(df["close"], rsi_period)

    st = supertrend(df, st_period, st_mult)
    df["supertrend"] = st["supertrend"]
    df["st_dir"] = st["direction"]

    df["adx"] = adx(df, adx_period) if use_adx_filter else 100.0

    # Auto-disable volume filter if data has no volume (e.g., yfinance indices)
    has_volume = (df["volume"].sum() > 0)
    effective_volume_filter = use_volume_filter and has_volume

    df["vol_ma"] = (
        df["volume"].rolling(volume_ma_period, min_periods=1).mean()
        if effective_volume_filter else 0.0
    )

    base_long = (
        df["or_ready"]
        & (df["close"] > df["or_high"])
        & (df["st_dir"] == 1)
        & (df["rsi"] > rsi_long)
    )
    base_short = (
        df["or_ready"]
        & (df["close"] < df["or_low"])
        & (df["st_dir"] == -1)
        & (df["rsi"] < rsi_short)
    )

    if use_adx_filter:
        base_long &= df["adx"] > adx_threshold
        base_short &= df["adx"] > adx_threshold

    if effective_volume_filter:
        base_long &= df["volume"] > volume_mult * df["vol_ma"]
        base_short &= df["volume"] > volume_mult * df["vol_ma"]

    df["signal"] = 0
    df.loc[base_long, "signal"] = 1
    df.loc[base_short, "signal"] = -1

    return df
