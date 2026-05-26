"""
Backtest engine for the ORB + Supertrend option buying strategy on Nifty.

Run:
    python backtest.py                      # use yfinance (last 60 days, 5m)
    python backtest.py --csv my_data.csv    # use a CSV
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

import data_loader
import option_pricer as op
import reporting
import strategy


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    starting_capital: float = 100_000.0
    lot_size: int = 75                    # Nifty lot size as of 2024-25
    lots_per_trade: int = 1
    iv: float = 0.15                      # 15% IV for ATM weekly Nifty (rough)
    sl_pct: float = 0.30                  # 30% SL on premium
    target_pct: float = 0.60              # 60% target on premium
    square_off_time: str = "15:15"
    slippage_per_leg: float = 0.5         # Rs per option contract (round trip = 1.0)
    brokerage_round_trip: float = 40.0    # Zerodha/Dhan flat
    other_charges_pct: float = 0.0005     # 0.05% turnover (STT+GST+exchange combined, rough)
    max_trades_per_day: int = 1           # 1 long + 1 short max per day
    or_candles: int = 3
    st_period: int = 10
    st_mult: float = 3.0
    rsi_period: int = 14
    rsi_long: float = 55.0
    rsi_short: float = 45.0


@dataclass
class Trade:
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    option_type: str
    strike: float
    spot_at_entry: float
    spot_at_exit: float
    entry_premium: float
    exit_premium: float
    qty: int
    pnl: float
    exit_reason: str


# ---------------------------------------------------------------------------
# Single-trade simulation
# ---------------------------------------------------------------------------

def simulate_trade(
    df: pd.DataFrame,
    entry_idx: int,
    direction: int,
    cfg: BacktestConfig,
) -> Optional[Trade]:
    """Walk forward from entry_idx until SL, target, or square-off."""
    entry_row = df.iloc[entry_idx]
    entry_time = df.index[entry_idx]
    spot_entry = float(entry_row["close"])

    option_type = "CE" if direction == 1 else "PE"
    strike = op.atm_strike(spot_entry)
    expiry = op.next_weekly_expiry(entry_time)

    t_entry = op.time_to_expiry_years(entry_time.to_pydatetime(), expiry)
    entry_prem = op.bs_price(spot_entry, strike, t_entry, cfg.iv, option_type)

    # Apply entry slippage (pay slightly more than mid)
    entry_prem += cfg.slippage_per_leg

    sl_prem = entry_prem * (1 - cfg.sl_pct)
    tgt_prem = entry_prem * (1 + cfg.target_pct)

    # Walk forward bar-by-bar
    for j in range(entry_idx + 1, len(df)):
        bar = df.iloc[j]
        bar_time = df.index[j]

        # Mandatory square-off
        if bar_time.strftime("%H:%M") >= cfg.square_off_time:
            spot_exit = float(bar["open"])
            t_exit = op.time_to_expiry_years(bar_time.to_pydatetime(), expiry)
            exit_prem = op.bs_price(spot_exit, strike, t_exit, cfg.iv, option_type)
            exit_prem -= cfg.slippage_per_leg
            return _build_trade(entry_time, bar_time, option_type, strike,
                                spot_entry, spot_exit, entry_prem, exit_prem, cfg, "TIME")

        # Check intra-bar SL / target using high-low range
        spot_hi = float(bar["high"])
        spot_lo = float(bar["low"])
        t_bar = op.time_to_expiry_years(bar_time.to_pydatetime(), expiry)

        # For a CE, premium moves WITH spot. For PE, INVERSE.
        # Worst-spot for the buyer = lo for CE, hi for PE
        # Best-spot for the buyer  = hi for CE, lo for PE
        worst_spot = spot_lo if option_type == "CE" else spot_hi
        best_spot = spot_hi if option_type == "CE" else spot_lo

        worst_prem = op.bs_price(worst_spot, strike, t_bar, cfg.iv, option_type)
        best_prem = op.bs_price(best_spot, strike, t_bar, cfg.iv, option_type)

        # Stop loss hit?
        if worst_prem <= sl_prem:
            exit_prem = sl_prem - cfg.slippage_per_leg
            return _build_trade(entry_time, bar_time, option_type, strike,
                                spot_entry, worst_spot, entry_prem, exit_prem, cfg, "SL")

        # Target hit?
        if best_prem >= tgt_prem:
            exit_prem = tgt_prem - cfg.slippage_per_leg
            return _build_trade(entry_time, bar_time, option_type, strike,
                                spot_entry, best_spot, entry_prem, exit_prem, cfg, "TARGET")

    # Ran off end of data without exit
    last = df.iloc[-1]
    last_time = df.index[-1]
    spot_exit = float(last["close"])
    t_exit = op.time_to_expiry_years(last_time.to_pydatetime(), expiry)
    exit_prem = op.bs_price(spot_exit, strike, t_exit, cfg.iv, option_type)
    exit_prem -= cfg.slippage_per_leg
    return _build_trade(entry_time, last_time, option_type, strike,
                        spot_entry, spot_exit, entry_prem, exit_prem, cfg, "EOD")


def _build_trade(
    entry_time, exit_time, option_type, strike,
    spot_entry, spot_exit, entry_prem, exit_prem, cfg, reason,
) -> Trade:
    qty = cfg.lot_size * cfg.lots_per_trade
    gross_pnl = (exit_prem - entry_prem) * qty

    turnover = (entry_prem + exit_prem) * qty
    charges = cfg.brokerage_round_trip + turnover * cfg.other_charges_pct
    net_pnl = gross_pnl - charges

    return Trade(
        entry_time=entry_time,
        exit_time=exit_time,
        option_type=option_type,
        strike=strike,
        spot_at_entry=spot_entry,
        spot_at_exit=spot_exit,
        entry_premium=round(entry_prem, 2),
        exit_premium=round(exit_prem, 2),
        qty=qty,
        pnl=round(net_pnl, 2),
        exit_reason=reason,
    )


# ---------------------------------------------------------------------------
# Backtest loop
# ---------------------------------------------------------------------------

def run_backtest(df: pd.DataFrame, cfg: BacktestConfig) -> pd.DataFrame:
    """Run the full backtest, returning a DataFrame of trades."""
    df = df.copy()
    df["date"] = df.index.date

    df = strategy.generate_signals(
        df,
        or_candles=cfg.or_candles,
        st_period=cfg.st_period,
        st_mult=cfg.st_mult,
        rsi_period=cfg.rsi_period,
        rsi_long=cfg.rsi_long,
        rsi_short=cfg.rsi_short,
    )

    trades: list[Trade] = []
    # Track daily trade counts per direction to enforce no-re-entry rule
    daily_long_taken: set = set()
    daily_short_taken: set = set()

    i = 0
    while i < len(df):
        row = df.iloc[i]
        sig = int(row["signal"])
        date = df.index[i].date()

        if sig != 0:
            already_taken = (
                (sig == 1 and date in daily_long_taken)
                or (sig == -1 and date in daily_short_taken)
            )
            if not already_taken:
                trade = simulate_trade(df, i, sig, cfg)
                if trade is not None:
                    trades.append(trade)
                    if sig == 1:
                        daily_long_taken.add(date)
                    else:
                        daily_short_taken.add(date)
                    # Skip ahead to bar after exit to avoid overlapping signals
                    while i < len(df) and df.index[i] < trade.exit_time:
                        i += 1
                    continue
        i += 1

    if not trades:
        return pd.DataFrame()

    return pd.DataFrame([t.__dict__ for t in trades])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Nifty ORB+Supertrend option buying backtest")
    parser.add_argument("--csv", help="Path to OHLCV CSV file (datetime,open,high,low,close,volume)")
    parser.add_argument("--period", default="60d", help="yfinance period (default 60d)")
    parser.add_argument("--interval", default="5m", help="yfinance interval (default 5m)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Starting capital")
    parser.add_argument("--iv", type=float, default=0.15, help="Assumed IV (default 0.15 = 15%%)")
    args = parser.parse_args()

    print("Loading data...")
    if args.csv:
        df = data_loader.load_from_csv(args.csv)
        print(f"  Loaded {len(df)} rows from {args.csv}")
    else:
        df = data_loader.load_from_yfinance(period=args.period, interval=args.interval)
        print(f"  Downloaded {len(df)} rows of Nifty {args.interval} data ({args.period})")

    df = data_loader.filter_market_hours(df)
    print(f"  After market-hours filter: {len(df)} rows")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")

    cfg = BacktestConfig(starting_capital=args.capital, iv=args.iv)
    print("\nRunning backtest...")
    trades = run_backtest(df, cfg)

    if trades.empty:
        print("\nNo trades generated. The strategy filters may be too strict for this data.")
        return

    print(f"\n{len(trades)} trades generated")
    print("\nFirst 5 trades:")
    print(trades.head().to_string(index=False))
    print("\nLast 5 trades:")
    print(trades.tail().to_string(index=False))

    stats = reporting.compute_stats(trades, cfg.starting_capital)
    reporting.print_stats(stats, cfg.starting_capital)

    reporting.plot_equity_curve(trades, cfg.starting_capital, "equity_curve.png")

    # Save trades for inspection
    trades.to_csv("trades.csv", index=False)
    print("Trade log saved to trades.csv")


if __name__ == "__main__":
    main()
