# Nifty ORB + Supertrend Option Buying Backtest

A Python backtest scaffold for an Opening Range Breakout (ORB) + Supertrend
option-buying strategy on Nifty 50, designed to validate the edge before
deploying on Quantman or any live broker.

## Strategy Logic

1. **Opening Range** = High & Low of first 15 minutes (9:15 - 9:30 IST), built from 3x 5-min candles.
2. **Long entry (Buy ATM CE)** when:
   - Close > Opening Range High
   - Supertrend(10, 3) is bullish
   - RSI(14) > 55
3. **Short entry (Buy ATM PE)** when:
   - Close < Opening Range Low
   - Supertrend(10, 3) is bearish
   - RSI(14) < 45
4. **Exits**:
   - Stop loss: -30% of premium paid
   - Target: +60% of premium paid
   - Time exit: 15:15 IST
5. **Max 1 trade per side per day** (no re-entries)

## Project Structure

```
.
├── backtest.py          # Main entry point - run the backtest
├── strategy.py          # Indicators + signal generation (ORB, Supertrend, RSI)
├── option_pricer.py     # Simplified Black-Scholes for ATM options
├── data_loader.py       # Fetches Nifty 5-min data via yfinance
├── reporting.py         # Stats table + equity curve plot
├── requirements.txt
└── README.md
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python backtest.py
```

This downloads the most recent ~60 days of 5-min Nifty data (yfinance limit),
runs the strategy, and produces:
- `equity_curve.png` - cumulative P&L plot
- Console output - trade-by-trade log + summary stats

## Important Caveats (read this)

### 1. Data limitation
`yfinance` only provides ~60 days of 5-min intraday data for free.
For multi-year backtests you need paid data:
- **NSE Bhavcopy** (free, end-of-day only - no intraday)
- **GDFL / TrueData / Global Datafeeds** (paid, intraday)
- **Quantman's own backtest engine** (uses real options data)

If you have a CSV with columns `[datetime, open, high, low, close, volume]`,
pass it via `--csv path/to/file.csv`.

### 2. Option pricing is approximated
Real options have liquidity issues, IV skew, and bid-ask spreads.
This backtest uses Black-Scholes with assumed IV (default 15%) for ATM weekly
Nifty options. Actual fills will be **worse** than backtest by 2-5%.

### 3. Costs modeled
- Slippage: 1 tick (0.05) on entry + exit
- Brokerage: Rs. 40 per round-trip (Zerodha/Dhan flat-fee model)
- STT, GST, exchange fees: ~0.05% of turnover combined

### 4. This is NOT a guarantee
A backtest with positive results does not mean live profits. Common reasons
backtests overstate returns: lookahead bias, survivorship bias, regime change,
liquidity assumptions, and emotional execution issues. Paper trade for at
least 1 month before deploying capital.

## Calibrating to Quantman

Once the Python backtest shows an edge, plug the same rules into Quantman's
no-code Strategy Builder using the configuration in the chat conversation.
Compare backtest results between the two - if they diverge significantly,
inspect entry/exit timing differences.
