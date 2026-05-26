"""
Backtest reporting: stats summary + equity curve plot.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


@dataclass
class TradeStats:
    total_trades: int
    wins: int
    losses: int
    win_rate: float
    avg_win: float
    avg_loss: float
    profit_factor: float
    total_pnl: float
    max_drawdown: float
    max_drawdown_pct: float
    sharpe: float
    final_capital: float
    return_pct: float


def compute_stats(trades: pd.DataFrame, starting_capital: float) -> TradeStats:
    if trades.empty:
        return TradeStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, starting_capital, 0)

    wins = trades[trades["pnl"] > 0]
    losses = trades[trades["pnl"] <= 0]

    avg_win = wins["pnl"].mean() if len(wins) else 0.0
    avg_loss = losses["pnl"].mean() if len(losses) else 0.0

    gross_profit = wins["pnl"].sum() if len(wins) else 0.0
    gross_loss = abs(losses["pnl"].sum()) if len(losses) else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float("inf")

    equity = starting_capital + trades["pnl"].cumsum()
    running_max = equity.cummax()
    drawdown = equity - running_max
    max_dd = drawdown.min()
    max_dd_pct = (drawdown / running_max).min() * 100

    # Sharpe on per-trade returns (rough, not annualized properly without trade frequency)
    returns = trades["pnl"] / starting_capital
    sharpe = (returns.mean() / returns.std()) * np.sqrt(252) if returns.std() > 0 else 0.0

    total_pnl = trades["pnl"].sum()
    final_cap = starting_capital + total_pnl

    return TradeStats(
        total_trades=len(trades),
        wins=len(wins),
        losses=len(losses),
        win_rate=len(wins) / len(trades) * 100,
        avg_win=avg_win,
        avg_loss=avg_loss,
        profit_factor=profit_factor,
        total_pnl=total_pnl,
        max_drawdown=max_dd,
        max_drawdown_pct=max_dd_pct,
        sharpe=sharpe,
        final_capital=final_cap,
        return_pct=(total_pnl / starting_capital) * 100,
    )


def print_stats(stats: TradeStats, starting_capital: float) -> None:
    print("\n" + "=" * 60)
    print("BACKTEST RESULTS")
    print("=" * 60)
    print(f"Starting capital:    Rs. {starting_capital:>12,.2f}")
    print(f"Final capital:       Rs. {stats.final_capital:>12,.2f}")
    print(f"Total P&L:           Rs. {stats.total_pnl:>12,.2f}")
    print(f"Return:              {stats.return_pct:>12.2f} %")
    print("-" * 60)
    print(f"Total trades:        {stats.total_trades:>12d}")
    print(f"Wins / Losses:       {stats.wins:>5d} / {stats.losses:<5d}")
    print(f"Win rate:            {stats.win_rate:>12.2f} %")
    print(f"Avg win:             Rs. {stats.avg_win:>12,.2f}")
    print(f"Avg loss:            Rs. {stats.avg_loss:>12,.2f}")
    print(f"Profit factor:       {stats.profit_factor:>12.2f}")
    print("-" * 60)
    print(f"Max drawdown:        Rs. {stats.max_drawdown:>12,.2f}")
    print(f"Max drawdown %:      {stats.max_drawdown_pct:>12.2f} %")
    print(f"Sharpe (annualized): {stats.sharpe:>12.2f}")
    print("=" * 60)


def plot_equity_curve(
    trades: pd.DataFrame,
    starting_capital: float,
    output_path: str = "equity_curve.png",
) -> None:
    if trades.empty:
        print("No trades to plot.")
        return

    equity = starting_capital + trades["pnl"].cumsum()
    running_max = equity.cummax()
    drawdown = equity - running_max

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True,
                                    gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(trades["exit_time"], equity, linewidth=1.5, color="steelblue", label="Equity")
    ax1.axhline(starting_capital, color="gray", linestyle="--", linewidth=0.8, label="Starting capital")
    ax1.fill_between(trades["exit_time"], equity, starting_capital,
                     where=equity >= starting_capital, alpha=0.15, color="green")
    ax1.fill_between(trades["exit_time"], equity, starting_capital,
                     where=equity < starting_capital, alpha=0.15, color="red")
    ax1.set_ylabel("Equity (Rs.)")
    ax1.set_title("ORB + Supertrend Option Buying - Equity Curve")
    ax1.legend(loc="upper left")
    ax1.grid(alpha=0.3)

    ax2.fill_between(trades["exit_time"], drawdown, 0, color="red", alpha=0.4)
    ax2.set_ylabel("Drawdown (Rs.)")
    ax2.set_xlabel("Date")
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close()
    print(f"\nEquity curve saved to {output_path}")
