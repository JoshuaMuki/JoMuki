"""
Backtest engine for the ORB + Supertrend option buying strategy.

Designed for small-capital, capital-preservation-focused option buying.
Includes circuit breakers (daily loss limit, drawdown halt) and a hard
per-trade risk cap.

Run:
    python backtest.py                              # Sensex defaults, Rs 25k
    python backtest.py --instrument nifty           # Nifty (needs more capital)
    python backtest.py --csv my_data.csv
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
# Instrument profiles
# ---------------------------------------------------------------------------

INSTRUMENTS = {
    "sensex": {
        "ticker": "^BSESN",
        "lot_size": 20,
        "strike_step": 100.0,
        "expiry_weekday": 4,   # Friday
        "iv": 0.14,
    },
    "nifty": {
        "ticker": "^NSEI",
        "lot_size": 75,
        "strike_step": 50.0,
        "expiry_weekday": 3,   # Thursday
        "iv": 0.15,
    },
    "banknifty": {
        "ticker": "^NSEBANK",
        "lot_size": 30,
        "strike_step": 100.0,
        "expiry_weekday": 2,   # Wednesday (monthly only as of Nov 2024, but kept for backtest)
        "iv": 0.18,
    },
}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class BacktestConfig:
    # Capital and instrument
    starting_capital: float = 25_000.0
    instrument: str = "sensex"
    lot_size: int = 20
    strike_step: float = 100.0
    expiry_weekday: int = 4
    iv: float = 0.14
    lots_per_trade: int = 1

    # Trade rules
    sl_pct: float = 0.30
    target_pct: float = 0.60
    square_off_time: str = "15:15"

    # Costs
    slippage_per_leg: float = 0.5
    brokerage_round_trip: float = 40.0
    other_charges_pct: float = 0.0005

    # Circuit breakers (capital preservation - the most important section)
    max_risk_per_trade_pct: float = 0.03      # Skip trade if SL risk > 3% of equity
    daily_loss_limit_pct: float = 0.03        # Stop for the day if down 3%
    max_drawdown_halt_pct: float = 0.15       # Stop strategy entirely at -15% DD
    max_trades_per_day: int = 1               # 1 long + 1 short max per day

    # Strategy parameters (strict mode)
    or_candles: int = 3
    st_period: int = 10
    st_mult: float = 3.0
    rsi_period: int = 14
    rsi_long: float = 55.0
    rsi_short: float = 45.0
    use_adx_filter: bool = True
    adx_threshold: float = 25.0
    use_volume_filter: bool = True
    volume_mult: float = 1.2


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
    equity_before: float
    equity_after: float


# ---------------------------------------------------------------------------
# Single-trade simulation
# ---------------------------------------------------------------------------

def simulate_trade(
    df: pd.DataFrame,
    entry_idx: int,
    direction: int,
    cfg: BacktestConfig,
    current_equity: float,
) -> tuple[Optional[Trade], str]:
    """Walk forward from entry_idx until SL, target, or square-off.

    Returns (trade, status). status is one of:
      "OK"        - trade taken
      "RISK_CAP"  - skipped because per-trade risk would exceed cap
    """
    entry_row = df.iloc[entry_idx]
    entry_time = df.index[entry_idx]
    spot_entry = float(entry_row["close"])

    option_type = "CE" if direction == 1 else "PE"
    strike = op.atm_strike(spot_entry, step=cfg.strike_step)
    expiry = op.next_weekly_expiry(entry_time, weekday_int=cfg.expiry_weekday)

    t_entry = op.time_to_expiry_years(entry_time.to_pydatetime(), expiry)
    entry_prem = op.bs_price(spot_entry, strike, t_entry, cfg.iv, option_type)
    entry_prem += cfg.slippage_per_leg

    qty = cfg.lot_size * cfg.lots_per_trade
    sl_prem = entry_prem * (1 - cfg.sl_pct)
    risk_per_trade = (entry_prem - sl_prem) * qty + cfg.brokerage_round_trip

    # PER-TRADE RISK CAP - the most important defensive check
    if risk_per_trade > current_equity * cfg.max_risk_per_trade_pct:
        return None, "RISK_CAP"

    tgt_prem = entry_prem * (1 + cfg.target_pct)

    for j in range(entry_idx + 1, len(df)):
        bar = df.iloc[j]
        bar_time = df.index[j]

        # Mandatory time-based square-off
        if bar_time.strftime("%H:%M") >= cfg.square_off_time:
            spot_exit = float(bar["open"])
            t_exit = op.time_to_expiry_years(bar_time.to_pydatetime(), expiry)
            exit_prem = op.bs_price(spot_exit, strike, t_exit, cfg.iv, option_type)
            exit_prem -= cfg.slippage_per_leg
            return _build_trade(entry_time, bar_time, option_type, strike,
                                spot_entry, spot_exit, entry_prem, exit_prem,
                                cfg, "TIME", current_equity), "OK"

        spot_hi = float(bar["high"])
        spot_lo = float(bar["low"])
        t_bar = op.time_to_expiry_years(bar_time.to_pydatetime(), expiry)

        worst_spot = spot_lo if option_type == "CE" else spot_hi
        best_spot = spot_hi if option_type == "CE" else spot_lo

        worst_prem = op.bs_price(worst_spot, strike, t_bar, cfg.iv, option_type)
        best_prem = op.bs_price(best_spot, strike, t_bar, cfg.iv, option_type)

        if worst_prem <= sl_prem:
            exit_prem = sl_prem - cfg.slippage_per_leg
            return _build_trade(entry_time, bar_time, option_type, strike,
                                spot_entry, worst_spot, entry_prem, exit_prem,
                                cfg, "SL", current_equity), "OK"

        if best_prem >= tgt_prem:
            exit_prem = tgt_prem - cfg.slippage_per_leg
            return _build_trade(entry_time, bar_time, option_type, strike,
                                spot_entry, best_spot, entry_prem, exit_prem,
                                cfg, "TARGET", current_equity), "OK"

    # End of data
    last = df.iloc[-1]
    last_time = df.index[-1]
    spot_exit = float(last["close"])
    t_exit = op.time_to_expiry_years(last_time.to_pydatetime(), expiry)
    exit_prem = op.bs_price(spot_exit, strike, t_exit, cfg.iv, option_type)
    exit_prem -= cfg.slippage_per_leg
    return _build_trade(entry_time, last_time, option_type, strike,
                        spot_entry, spot_exit, entry_prem, exit_prem,
                        cfg, "EOD", current_equity), "OK"


def _build_trade(
    entry_time, exit_time, option_type, strike,
    spot_entry, spot_exit, entry_prem, exit_prem, cfg, reason, equity_before,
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
        equity_before=round(equity_before, 2),
        equity_after=round(equity_before + net_pnl, 2),
    )


# ---------------------------------------------------------------------------
# Backtest loop with circuit breakers
# ---------------------------------------------------------------------------

def run_backtest(df: pd.DataFrame, cfg: BacktestConfig) -> tuple[pd.DataFrame, dict]:
    """Run the full backtest with all defensive controls.

    Returns (trades_df, summary_dict). summary_dict tracks events like
    skipped trades, daily-loss-limit triggers, and DD halt.
    """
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
        use_adx_filter=cfg.use_adx_filter,
        adx_threshold=cfg.adx_threshold,
        use_volume_filter=cfg.use_volume_filter,
        volume_mult=cfg.volume_mult,
    )

    trades: list[Trade] = []
    daily_long_taken: set = set()
    daily_short_taken: set = set()
    daily_pnl: dict = {}
    skipped_risk_cap = 0
    skipped_daily_limit = 0
    halted = False
    halt_date = None

    equity = cfg.starting_capital
    peak_equity = cfg.starting_capital

    i = 0
    while i < len(df):
        if halted:
            break

        row = df.iloc[i]
        sig = int(row["signal"])
        date = df.index[i].date()

        if sig != 0:
            already_taken = (
                (sig == 1 and date in daily_long_taken)
                or (sig == -1 and date in daily_short_taken)
            )
            day_pnl = daily_pnl.get(date, 0.0)
            day_loss_limit_hit = day_pnl <= -cfg.daily_loss_limit_pct * cfg.starting_capital

            if already_taken:
                pass
            elif day_loss_limit_hit:
                skipped_daily_limit += 1
            else:
                trade, status = simulate_trade(df, i, sig, cfg, equity)
                if status == "RISK_CAP":
                    skipped_risk_cap += 1
                elif trade is not None:
                    trades.append(trade)
                    equity += trade.pnl
                    peak_equity = max(peak_equity, equity)
                    daily_pnl[date] = day_pnl + trade.pnl
                    if sig == 1:
                        daily_long_taken.add(date)
                    else:
                        daily_short_taken.add(date)

                    # DRAWDOWN HALT - the most important defensive check
                    drawdown_pct = (peak_equity - equity) / peak_equity
                    if drawdown_pct >= cfg.max_drawdown_halt_pct:
                        halted = True
                        halt_date = date
                        # Skip ahead past this trade
                        while i < len(df) and df.index[i] < trade.exit_time:
                            i += 1
                        continue

                    while i < len(df) and df.index[i] < trade.exit_time:
                        i += 1
                    continue
        i += 1

    summary = {
        "skipped_risk_cap": skipped_risk_cap,
        "skipped_daily_limit": skipped_daily_limit,
        "halted": halted,
        "halt_date": halt_date,
        "final_equity": equity,
        "peak_equity": peak_equity,
    }

    if not trades:
        return pd.DataFrame(), summary

    return pd.DataFrame([t.__dict__ for t in trades]), summary


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="ORB+Supertrend option buying backtest")
    parser.add_argument("--csv", help="Path to OHLCV CSV file")
    parser.add_argument("--instrument", default="sensex",
                        choices=list(INSTRUMENTS.keys()),
                        help="Instrument: sensex (default), nifty, banknifty")
    parser.add_argument("--period", default="60d", help="yfinance period (default 60d)")
    parser.add_argument("--interval", default="5m", help="yfinance interval (default 5m)")
    parser.add_argument("--capital", type=float, default=25_000.0,
                        help="Starting capital (default 25000)")
    args = parser.parse_args()

    profile = INSTRUMENTS[args.instrument]
    cfg = BacktestConfig(
        starting_capital=args.capital,
        instrument=args.instrument,
        lot_size=profile["lot_size"],
        strike_step=profile["strike_step"],
        expiry_weekday=profile["expiry_weekday"],
        iv=profile["iv"],
    )

    print("=" * 60)
    print(f"INSTRUMENT: {args.instrument.upper()}")
    print(f"  Ticker:        {profile['ticker']}")
    print(f"  Lot size:      {profile['lot_size']}")
    print(f"  Strike step:   {profile['strike_step']}")
    print(f"  Capital:       Rs. {args.capital:,.0f}")
    print(f"  Max DD halt:   {cfg.max_drawdown_halt_pct*100:.0f}%")
    print(f"  Daily loss:    {cfg.daily_loss_limit_pct*100:.0f}%")
    print(f"  Per-trade cap: {cfg.max_risk_per_trade_pct*100:.0f}%")
    print("=" * 60)

    print("\nLoading data...")
    if args.csv:
        df = data_loader.load_from_csv(args.csv)
        print(f"  Loaded {len(df)} rows from {args.csv}")
    else:
        df = data_loader.load_from_yfinance(
            ticker=profile["ticker"],
            period=args.period,
            interval=args.interval,
        )
        print(f"  Downloaded {len(df)} rows of {profile['ticker']} {args.interval} data")

    df = data_loader.filter_market_hours(df)
    print(f"  After market-hours filter: {len(df)} rows")
    print(f"  Date range: {df.index.min()} to {df.index.max()}")

    print("\nRunning backtest...")
    trades, summary = run_backtest(df, cfg)

    print(f"\nDefensive controls triggered:")
    print(f"  Trades skipped (risk cap):    {summary['skipped_risk_cap']}")
    print(f"  Trades skipped (daily limit): {summary['skipped_daily_limit']}")
    if summary["halted"]:
        print(f"  *** STRATEGY HALTED on {summary['halt_date']} (drawdown limit reached) ***")

    if trades.empty:
        print("\nNo trades executed.")
        return

    print(f"\n{len(trades)} trades executed")
    print("\nFirst 5 trades:")
    print(trades.head().to_string(index=False))
    print("\nLast 5 trades:")
    print(trades.tail().to_string(index=False))

    stats = reporting.compute_stats(trades, cfg.starting_capital)
    reporting.print_stats(stats, cfg.starting_capital)

    reporting.plot_equity_curve(trades, cfg.starting_capital, "equity_curve.png")
    trades.to_csv("trades.csv", index=False)
    print("Trade log saved to trades.csv")


if __name__ == "__main__":
    main()
