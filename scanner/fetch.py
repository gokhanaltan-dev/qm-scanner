"""Daily bars from Yahoo (via yfinance), downloaded in batches.

Prices are split-adjusted but not dividend-adjusted, so levels match a default
TradingView chart. One failed batch never stops the run: it is retried, and whatever
is still missing is recorded in `health`.
"""
from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pandas as pd

FIELDS = ("Open", "High", "Low", "Close", "Volume")


def _log(msg: str) -> None:
    print(f"[fetch] {msg}", flush=True)


def _batch(tickers: list[str], start: str, interval: str = "1d") -> dict[str, pd.DataFrame]:
    import yfinance as yf

    df = yf.download(
        tickers, start=start, interval=interval, auto_adjust=False, progress=False,
        threads=True, group_by="column", multi_level_index=True, timeout=30,
    )
    if df is None or df.empty or not isinstance(df.columns, pd.MultiIndex):
        return {}
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    out = {}
    for f in FIELDS:
        if f in df.columns.get_level_values(0):
            out[f] = df[f].dropna(how="all", axis=1)
    return out


def fetch_bars(tickers: list[str], days: int, chunk: int = 200, pause: float = 1.0,
               interval: str = "1d", min_bars: int = 30):
    """Return ({field: DataFrame[dates x tickers]}, health)."""
    start = (datetime.now(timezone.utc) - timedelta(days=days)).strftime("%Y-%m-%d")
    parts: dict[str, list[pd.DataFrame]] = {f: [] for f in FIELDS}
    missing: list[str] = []
    chunks = [tickers[i:i + chunk] for i in range(0, len(tickers), chunk)]
    for n, group in enumerate(chunks, 1):
        want = list(group)
        for attempt in range(3):
            try:
                got = _batch(want, start, interval)
            except Exception as e:  # network / rate limit
                _log(f"batch {n}/{len(chunks)} attempt {attempt + 1} failed: {e}")
                got = {}
            if got and "Close" in got:
                ok = [t for t in got["Close"].columns if got["Close"][t].notna().sum() >= min_bars]
                for f in FIELDS:
                    if f in got:
                        parts[f].append(got[f].reindex(columns=ok))
                want = [t for t in want if t not in ok]
            # Tickers Yahoo simply does not have are not worth retrying at length
            if not want or (attempt >= 1 and len(want) < 0.2 * len(group)):
                break
            time.sleep(4 * (attempt + 1))
        missing.extend(want)
        if n % 5 == 0 or n == len(chunks):
            _log(f"{n}/{len(chunks)} batches done")
        time.sleep(pause)

    bars = {}
    for f in FIELDS:
        if parts[f]:
            df = pd.concat(parts[f], axis=1)
            bars[f] = df.loc[:, ~df.columns.duplicated()].sort_index()
    health = {"requested": len(tickers), "received": int(bars["Close"].shape[1]) if bars else 0,
              "missing": len(missing)}
    return bars, health


def align(bars: dict[str, pd.DataFrame], benchmark: str = "QQQ") -> dict[str, pd.DataFrame]:
    """Use the benchmark's sessions as the calendar, and drop today's bar if the US
    market has not closed yet (a half-finished bar would fake tight ranges and low volume)."""
    sessions = bars["Close"][benchmark].dropna().index
    now_et = datetime.now(ZoneInfo("America/New_York"))
    if len(sessions) and sessions[-1].date() == now_et.date() and now_et.hour * 60 + now_et.minute < 16 * 60 + 10:
        _log("US market still open: ignoring today's unfinished bar")
        sessions = sessions[:-1]
    return {f: df.reindex(sessions) for f, df in bars.items()}


def fetch_weekly(tickers: list[str], days: int, chunk: int = 200, pause: float = 1.0):
    """Weekly bars, one row per week (dated the Monday). Yahoo sometimes adds an extra
    row for a dividend inside a week; those are folded into their week."""
    bars, health = fetch_bars(tickers, days, chunk, pause, interval="1wk", min_bars=20)
    if not bars:
        return bars, health
    out = {}
    how = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "max"}
    for f, df in bars.items():
        wk = df.index - pd.to_timedelta(df.index.weekday, unit="D")
        out[f] = df.groupby(wk).agg(how[f])
    return out, health


def finished_weeks(bars: dict[str, pd.DataFrame], benchmark: str = "SPY") -> dict[str, pd.DataFrame]:
    """Use the benchmark's weeks as the calendar and drop the current week until the
    Friday close (a half-built weekly bar would fake tight ranges and low volume)."""
    weeks = bars["Close"][benchmark].dropna().index
    now_et = datetime.now(ZoneInfo("America/New_York"))
    if len(weeks):
        friday_close = (pd.Timestamp(weeks[-1]) + pd.Timedelta(days=4, hours=16, minutes=10))
        if pd.Timestamp(now_et.replace(tzinfo=None)) < friday_close:
            _log("this week is not finished: judging the weeks up to last Friday")
            weeks = weeks[:-1]
    return {f: df.reindex(weeks) for f, df in bars.items()}
