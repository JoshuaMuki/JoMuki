"""
Simplified Black-Scholes pricing for ATM weekly Nifty options.

Real options have IV skew, bid-ask spread, and liquidity gaps.
This module gives a defensible approximation good enough to validate
strategy edge - NOT good enough for live order pricing.
"""

from __future__ import annotations

import math

from scipy.stats import norm


# Indian risk-free rate proxy (10Y G-Sec yield, approx)
RISK_FREE_RATE = 0.07


def _d1_d2(spot: float, strike: float, t_years: float, iv: float, r: float):
    if t_years <= 0 or iv <= 0:
        return None, None
    d1 = (math.log(spot / strike) + (r + 0.5 * iv * iv) * t_years) / (iv * math.sqrt(t_years))
    d2 = d1 - iv * math.sqrt(t_years)
    return d1, d2


def bs_price(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str = "CE",
    r: float = RISK_FREE_RATE,
) -> float:
    """Black-Scholes price for a European option.

    Returns intrinsic value if t_years <= 0.
    """
    if t_years <= 0:
        if option_type == "CE":
            return max(spot - strike, 0.0)
        return max(strike - spot, 0.0)

    d1, d2 = _d1_d2(spot, strike, t_years, iv, r)
    if option_type == "CE":
        price = spot * norm.cdf(d1) - strike * math.exp(-r * t_years) * norm.cdf(d2)
    else:
        price = strike * math.exp(-r * t_years) * norm.cdf(-d2) - spot * norm.cdf(-d1)
    return max(price, 0.05)  # NSE tick floor


def bs_delta(
    spot: float,
    strike: float,
    t_years: float,
    iv: float,
    option_type: str = "CE",
    r: float = RISK_FREE_RATE,
) -> float:
    """Black-Scholes delta. Useful for sanity-checking strategy assumptions."""
    if t_years <= 0:
        if option_type == "CE":
            return 1.0 if spot > strike else 0.0
        return -1.0 if spot < strike else 0.0
    d1, _ = _d1_d2(spot, strike, t_years, iv, r)
    return norm.cdf(d1) if option_type == "CE" else norm.cdf(d1) - 1


def atm_strike(spot: float, step: float = 50.0) -> float:
    """Round spot to nearest strike interval.

    Default step=50 for Nifty. Use step=100 for Sensex, step=100 for BankNifty.
    """
    return round(spot / step) * step


def time_to_expiry_years(now, expiry) -> float:
    """Convert a (now, expiry) datetime pair to fraction of a year (365-day basis)."""
    seconds = (expiry - now).total_seconds()
    return max(seconds, 0) / (365 * 24 * 3600)


def next_weekly_expiry(now, weekday_int: int = 3):
    """Next weekly expiry at 15:30 IST.

    NSE Nifty weekly expiry: Thursday (weekday_int=3, Mon=0)
    BSE Sensex weekly expiry: Friday (weekday_int=4)

    If today is the expiry day before 15:30, expiry is today.
    If after 15:30, expiry rolls to next week.
    """
    import datetime as dt

    now_date = now.date() if hasattr(now, "date") else now
    weekday = now_date.weekday()
    days_ahead = (weekday_int - weekday) % 7
    expiry_date = now_date + dt.timedelta(days=days_ahead)
    expiry_dt = dt.datetime.combine(expiry_date, dt.time(15, 30))

    if hasattr(now, "tzinfo") and now.tzinfo is not None:
        expiry_dt = expiry_dt.replace(tzinfo=now.tzinfo)

    if expiry_dt <= now:
        expiry_dt += dt.timedelta(days=7)

    return expiry_dt
