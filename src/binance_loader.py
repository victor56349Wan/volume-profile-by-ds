"""Binance public REST API data loader (no auth required)."""

import time
from datetime import datetime, timezone

import pandas as pd
import requests

BASE_URL = "https://api.binance.com/api/v3"

TIMEFRAME_MAP = {
    "1h": 3_600_000,
    "4h": 14_400_000,
    "24h": 86_400_000,
    "3d": 259_200_000,
    "7d": 604_800_000,
}

KLINE_INTERVALS = {"1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h"}

MAX_TRADES = 50_000  # safety cap per symbol


def get_timeframe_ms(label: str) -> int:
    return TIMEFRAME_MAP[label]


def fetch_klines(symbol: str, interval: str, limit: int) -> pd.DataFrame:
    """Fetch OHLCV candles from Binance.

    Args:
        symbol: e.g. 'BTCUSDT'
        interval: kline interval string e.g. '1h', '5m'
        limit: max 1000
    """
    params = {"symbol": symbol, "interval": interval, "limit": min(limit, 1000)}
    resp = requests.get(f"{BASE_URL}/klines", params=params, timeout=30)
    resp.raise_for_status()
    data = resp.json()

    if not data:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    df = pd.DataFrame(
        data,
        columns=[
            "open_time", "Open", "High", "Low", "Close", "Volume",
            "close_time", "quote_vol", "trades", "taker_buy_base",
            "taker_buy_quote", "ignore",
        ],
    )
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    return df[["open_time", "Open", "High", "Low", "Close", "Volume"]]


def fetch_agg_trades_window(
    symbol: str, start_ms: int, end_ms: int
) -> pd.DataFrame:
    """Fetch aggregated trades within a time window, paginating as needed.

    Capped at MAX_TRADES to avoid excessive API calls for liquid pairs.
    """
    all_rows = []
    from_id = None
    session = requests.Session()

    while len(all_rows) < MAX_TRADES:
        params = {
            "symbol": symbol,
            "limit": 1000,
        }
        if from_id is not None:
            params["fromId"] = from_id
        else:
            params["startTime"] = start_ms
            params["endTime"] = end_ms

        resp = session.get(f"{BASE_URL}/aggTrades", params=params, timeout=30)
        resp.raise_for_status()
        trades = resp.json()

        if not trades:
            break

        # Filter to our time window
        for t in trades:
            ts = t["T"]
            if start_ms <= ts <= end_ms:
                all_rows.append(t)
            elif ts > end_ms:
                # Past our window, stop
                break

        if len(trades) < 1000:
            break

        from_id = trades[-1]["a"] + 1

    if not all_rows:
        return pd.DataFrame(columns=["price", "volume", "timestamp"])

    # Binance aggTrades returns objects with keys: a, p, q, f, l, T, m, M
    records = [
        {"price": float(t["p"]), "volume": float(t["q"]), "timestamp": t["T"]}
        for t in all_rows
    ]
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df


def load_data(
    symbol: str,
    source: str,
    timeframe: str,
    kline_interval: str = "1h",
) -> pd.DataFrame:
    """Unified loader: returns a DataFrame suitable for the selected source.

    For 'kline': returns OHLCV DataFrame.
    For 'tick': returns price/volume/timestamp DataFrame.
    """
    end_ms = int(time.time() * 1000)
    window_ms = get_timeframe_ms(timeframe)
    start_ms = end_ms - window_ms

    if source == "kline":
        interval = KLINE_INTERVALS.get(kline_interval, "1h")
        n_candles = max(1, window_ms // _interval_ms(interval))
        df = fetch_klines(symbol, interval, min(n_candles, 1000))
        # Trim to actual window
        cutoff = pd.Timestamp(start_ms, unit="ms")
        return df[df["open_time"] >= cutoff].reset_index(drop=True)

    else:  # tick
        return fetch_agg_trades_window(symbol, start_ms, end_ms)


def _interval_ms(interval: str) -> int:
    """Convert kline interval string to milliseconds."""
    unit = interval[-1]
    val = int(interval[:-1])
    if unit == "m":
        return val * 60_000
    elif unit == "h":
        return val * 3_600_000
    elif unit == "d":
        return val * 86_400_000
    return 3_600_000  # default 1h
