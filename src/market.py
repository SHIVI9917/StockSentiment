"""Prices, event-date alignment and the market model."""
import numpy as np
import pandas as pd

from config import EST_WINDOW, EVENT_WINDOW, MARKET_CLOSE, MAX_ABS_RETURN, MIN_EST_OBS, RAW


def load_close(name: str) -> pd.Series:
    p = pd.read_csv(RAW / "prices" / "daily" / f"{name.lower()}.csv",
                    usecols=["Date", "Close"], parse_dates=["Date"])
    return p.drop_duplicates("Date").set_index("Date").Close.sort_index()


def daily_returns(close: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """Simple returns on the benchmark's trading calendar; no forward-filling."""
    r = close.reindex(calendar).pct_change(fill_method=None)
    return r.where(r.abs() <= MAX_ABS_RETURN)


def event_day(timestamps: pd.Series, calendar: pd.DatetimeIndex) -> pd.Series:
    """First session whose CLOSE comes after the news.

    Published before 15:30 on a trading day -> that day.
    Published after the close, on a weekend or holiday -> next trading day.
    """
    day = timestamps.dt.normalize()
    after_close = timestamps.dt.strftime("%H:%M") > MARKET_CLOSE
    day = day + pd.to_timedelta(after_close.astype(int), unit="D")
    idx = calendar.searchsorted(day)           # next date >= day
    out = pd.Series(pd.NaT, index=timestamps.index, dtype="datetime64[ns]")
    ok = idx < len(calendar)
    out[ok] = calendar[idx[ok]]
    return out


def abnormal_returns(stock: np.ndarray, market: np.ndarray, i: int):
    """AR around position i using r = alpha + beta * r_market fitted BEFORE the event."""
    lo, hi = i + EST_WINDOW[0], i + EST_WINDOW[1] + 1
    start, end = i + EVENT_WINDOW[0], i + EVENT_WINDOW[1] + 1
    if lo < 0 or end > len(stock):
        return None
    x, y = market[lo:hi], stock[lo:hi]
    m = ~(np.isnan(x) | np.isnan(y))
    if m.sum() < MIN_EST_OBS:
        return None
    beta, alpha = np.polyfit(x[m], y[m], 1)
    ar = stock[start:end] - (alpha + beta * market[start:end])
    if np.isnan(ar).any():
        return None
    return ar, alpha, beta
