"""Yahoo Finance loader — US stock OHLCV data for volume profile analysis.

Yahoo's intraday intervals have unreliable volume data (1m/2m can be inflated ~4x,
5m+ can under-report ~70%).  Daily (1d) volume matches the Yahoo Finance website.
We fetch the requested intraday interval for OHLC precision, then cross-check
against 1d reference and scale volumes to match.
"""

import time
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

YAHOO_INTRADAY_INTERVALS = ["1m", "2m", "5m", "15m", "30m", "1h"]
YAHOO_DAILY_INTERVALS = ["1d", "1wk"]

YAHOO_TIMEFRAME_MAP = {
    "1d": 86_400_000,
    "5d": 432_000_000,
    "1mo": 2_592_000_000,
    "3mo": 7_776_000_000,
}

_EMPTY_COLS = ["open_time", "Open", "High", "Low", "Close", "Volume"]

# Pandas resample frequencies for intraday intervals (1m is the source).
_RESAMPLE_FREQ = {"2m": "2min", "5m": "5min", "15m": "15min", "30m": "30min", "1h": "1h"}

# 1m data from Yahoo is limited to ~7 days; beyond that resampling from 1m
# would produce incomplete data.
_1M_MAX_WINDOW_MS = 7 * 86_400_000

# Volume discrepancy threshold: if intraday total differs from 1d reference
# by more than this fraction, scale to match.
_VOL_DISCREPANCY_THRESHOLD = 0.15


def get_yahoo_timeframe_ms(label: str) -> int:
    return YAHOO_TIMEFRAME_MAP[label]


def _fetch_raw(
    symbol: str, interval: str, start_ms: int, end_ms: int
) -> pd.DataFrame:
    """Low-level yfinance call — returns raw DataFrame with DatetimeIndex."""
    start_dt = datetime.fromtimestamp(start_ms / 1000.0, tz=timezone.utc)
    end_dt = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc)

    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=start_dt,
            end=end_dt,
            interval=interval,
            prepost=False,
            actions=False,
        )
    except Exception as exc:
        raise RuntimeError(f"Yahoo Finance request failed for {symbol}: {exc}") from exc

    return df


def _normalize(df: pd.DataFrame | None) -> pd.DataFrame:
    """Convert raw yfinance DataFrame to canonical schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=_EMPTY_COLS)

    df = df.reset_index()
    date_col = df.columns[0]
    df.rename(columns={date_col: "open_time"}, inplace=True)

    if hasattr(df["open_time"].dtype, "tz") and df["open_time"].dtype.tz is not None:
        df["open_time"] = df["open_time"].dt.tz_localize(None)

    keep_cols = [c for c in _EMPTY_COLS if c in df.columns]
    df = df[keep_cols]

    for col in ["Open", "High", "Low", "Close", "Volume"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def _resample_to(df_1m: pd.DataFrame, target_interval: str) -> pd.DataFrame:
    """Resample 1m OHLCV data to a coarser intraday interval."""
    freq = _RESAMPLE_FREQ[target_interval]
    df = df_1m.set_index("open_time")
    resampled = df.resample(freq).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    })
    resampled = resampled.dropna()
    return resampled.reset_index()


def _cross_check_volume(df: pd.DataFrame, symbol: str, start_ms: int, end_ms: int) -> pd.DataFrame:
    """Validate intraday volume against 1d reference and scale if needed.

    Yahoo's 1d interval is known to match the website.  Intraday intervals
    can be off by 3-4x, so we use the 1d total as ground truth.
    """
    if df.empty:
        return df

    ref = _fetch_raw(symbol, "1d", start_ms, end_ms)
    ref = _normalize(ref)
    if ref.empty:
        return df

    ref_vol = ref["Volume"].sum()
    df_vol = df["Volume"].sum()

    if ref_vol <= 0 or df_vol <= 0:
        return df

    ratio = df_vol / ref_vol
    if abs(ratio - 1.0) <= _VOL_DISCREPANCY_THRESHOLD:
        # Within threshold — no scaling needed, just store reference
        df.attrs["daily_reference_vol"] = ref_vol
        return df

    # Scale volumes to match daily reference
    scale = ref_vol / df_vol
    df["Volume"] = df["Volume"] * scale
    df.attrs["volume_scaled"] = True
    df.attrs["daily_reference_vol"] = ref_vol
    df.attrs["volume_scale_factor"] = scale

    return df


def fetch_yahoo_klines(
    symbol: str, interval: str, start_ms: int, end_ms: int
) -> pd.DataFrame:
    """Fetch OHLCV data for a single US stock ticker.

    Returns DataFrame with columns: [open_time, Open, High, Low, Close, Volume]
    matching the Binance kline schema so ``calc_from_klines`` works unchanged.

    Strategy:
    - For 1m: fetch directly and cross-check volume against 1d reference.
    - For 2m/5m/15m/30m/1h with window ≤ 7d: fetch 1m, resample, cross-check.
      (1m → resample gives better OHLC granularity than direct fetch.)
    - For daily+ or windows > 7d: fetch directly.
    """
    window_ms = end_ms - start_ms

    if interval in _RESAMPLE_FREQ and window_ms <= _1M_MAX_WINDOW_MS:
        # Fetch 1m for resampling (better OHLC granularity)
        df_1m = _fetch_raw(symbol, "1m", start_ms, end_ms)
        df_1m = _normalize(df_1m)
        if not df_1m.empty:
            df = _resample_to(df_1m, interval)
        else:
            # 1m unavailable — fall back to direct fetch
            raw = _fetch_raw(symbol, interval, start_ms, end_ms)
            df = _normalize(raw)

        # Cross-check volume against 1d reference (handles both inflation and under-reporting)
        if not df.empty:
            df = _cross_check_volume(df, symbol, start_ms, end_ms)
        return df

    # Direct fetch for 1m (no resample needed), daily+, or large windows
    raw = _fetch_raw(symbol, interval, start_ms, end_ms)
    df = _normalize(raw)

    # Cross-check intraday volume against 1d reference
    if not df.empty and interval in ("1m", "2m", "5m", "15m", "30m", "1h"):
        df = _cross_check_volume(df, symbol, start_ms, end_ms)

    return df


def load_data(
    symbol: str,
    source: str,
    timeframe: str,
    kline_interval: str = "1h",
    tick_max_trades: int | None = None,
    anchor_end_ms: int | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Unified loader — same signature as binance_loader.load_data."""
    end_ms = anchor_end_ms if anchor_end_ms is not None else int(time.time() * 1000)
    window_ms = get_yahoo_timeframe_ms(timeframe)
    start_ms = end_ms - window_ms

    return fetch_yahoo_klines(symbol, kline_interval, start_ms, end_ms)
