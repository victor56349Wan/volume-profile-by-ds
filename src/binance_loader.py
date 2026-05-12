"""Binance public REST API data loader (no auth required)."""

from __future__ import annotations

import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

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

KLINE_INTERVALS = {"1s": "1s", "1m": "1m", "5m": "5m", "15m": "15m", "1h": "1h"}

KLINE_MAX_LIMIT = 1000
TICK_MAX_LIMIT = 1000
TICK_RATE_PER_SEC = 20
TICK_PARALLEL_SLICES = 18

_TICK_DEFAULT_MAX = 500_000

_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / ".cache"

# One-time cleanup: remove old-format cache files (no cap suffix).
if _CACHE_DIR.exists():
    for _old in _CACHE_DIR.glob("*_tick.pkl"):
        _stem = _old.stem
        if not any(
            tag in _stem
            for tag in (
                "_nolimit", "_100000", "_200000", "_500000",
                "_1000000", "_2000000", "_5000000",
            )
        ):
            _old.unlink(missing_ok=True)
            _meta = _old.with_suffix(".meta.json")
            _meta.unlink(missing_ok=True)

_COLUMNS = [
    "open_time", "Open", "High", "Low", "Close", "Volume",
    "close_time", "quote_vol", "trades", "taker_buy_base",
    "taker_buy_quote", "ignore",
]


def get_timeframe_ms(label: str) -> int:
    return TIMEFRAME_MAP[label]


# ═══════════════════════════════════════════════════════════════════
# K-line fetching
# ═══════════════════════════════════════════════════════════════════

def fetch_klines(
    symbol: str, interval: str, start_ms: int, end_ms: int
) -> pd.DataFrame:
    """Fetch all OHLCV candles within [start_ms, end_ms], paginating backward."""
    all_rows = []
    batch_end = end_ms
    session = requests.Session()

    while True:
        params: dict = {
            "symbol": symbol,
            "interval": interval,
            "limit": KLINE_MAX_LIMIT,
        }
        if batch_end is not None:
            params["endTime"] = batch_end

        resp = session.get(f"{BASE_URL}/klines", params=params, timeout=30)
        resp.raise_for_status()
        data = resp.json()

        if not data:
            break

        all_rows.extend(data)

        if len(data) < KLINE_MAX_LIMIT:
            break

        earliest_ts = data[0][0]
        if earliest_ts <= start_ms:
            break

        batch_end = earliest_ts - 1

    session.close()

    seen: set[int] = set()
    window_rows = []
    for row in all_rows:
        ot = row[0]
        if ot not in seen and start_ms <= ot <= end_ms:
            seen.add(ot)
            window_rows.append(row)

    window_rows.sort(key=lambda r: r[0])

    empty_cols = ["open_time", "Open", "High", "Low", "Close", "Volume", "trades"]
    if not window_rows:
        return pd.DataFrame(columns=empty_cols)

    df = pd.DataFrame(window_rows, columns=_COLUMNS)
    for col in ["Open", "High", "Low", "Close", "Volume", "trades"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["open_time"] = pd.to_datetime(df["open_time"], unit="ms")
    return df[empty_cols]


def estimate_tick_count(symbol: str, start_ms: int, end_ms: int) -> int:
    """Estimate the number of aggTrades in [start_ms, end_ms] using 1m klines.

    The kline ``trades`` field counts the number of trades per candle.
    Summing across the window gives a reasonable upper-bound estimate.
    """
    df = fetch_klines(symbol, "1m", start_ms, end_ms)
    if df.empty:
        return 0
    return int(df["trades"].sum())


# ═══════════════════════════════════════════════════════════════════
# Rate limiter
# ═══════════════════════════════════════════════════════════════════

class _RateLimiter:
    """Token-bucket rate limiter shared across threads."""

    def __init__(self, max_per_second: float = TICK_RATE_PER_SEC):
        self._interval = 1.0 / max_per_second
        self._lock = threading.Lock()
        self._next = time.monotonic()

    def acquire(self) -> None:
        with self._lock:
            now = time.monotonic()
            wait = self._next - now if now < self._next else 0.0
            self._next = max(now, self._next) + self._interval
        if wait > 0:
            time.sleep(wait)


# Module-level shared rate limiter — all concurrent fetches share this.
_rate_limiter = _RateLimiter()

# ═══════════════════════════════════════════════════════════════════
# Tick / aggTrades fetching
# ═══════════════════════════════════════════════════════════════════

def _fetch_slice(
    symbol: str,
    start_ms: int,
    end_ms: int,
    max_trades: int | None,
    limiter: _RateLimiter,
    *,
    resume_from_id: int | None = None,
) -> tuple[list[dict], bool, int | None]:
    """Fetch one time slice.  Returns (rows, truncated, last_agg_id).

    If *resume_from_id* is given, pagination starts from that aggTradeId
    instead of a fresh time-based query.
    """
    rows: list[dict] = []
    from_id = resume_from_id
    session = requests.Session()
    past_window = False
    last_agg: int | None = None

    while max_trades is None or len(rows) < max_trades:
        params: dict = {"symbol": symbol, "limit": TICK_MAX_LIMIT}
        if from_id is not None:
            params["fromId"] = from_id
        else:
            params["startTime"] = start_ms
            params["endTime"] = end_ms

        limiter.acquire()
        resp = session.get(f"{BASE_URL}/aggTrades", params=params, timeout=30)
        resp.raise_for_status()
        trades = resp.json()

        if not trades:
            break

        for t in trades:
            ts = t["T"]
            if start_ms <= ts <= end_ms:
                rows.append(t)
                last_agg = t["a"]
            elif ts > end_ms:
                past_window = True
                break

        if past_window or len(trades) < TICK_MAX_LIMIT:
            break

        from_id = trades[-1]["a"] + 1

    session.close()
    truncated = max_trades is not None and len(rows) >= max_trades
    return rows, truncated, last_agg


def _trades_to_df(trades: list[dict]) -> pd.DataFrame:
    """Convert raw aggTrade dicts to a DataFrame (keeps agg_id for cache logic)."""
    if not trades:
        return pd.DataFrame(columns=["price", "volume", "timestamp", "agg_id"])
    records = [
        {
            "price": float(t["p"]),
            "volume": float(t["q"]),
            "timestamp": t["T"],
            "agg_id": t["a"],
        }
        for t in trades
    ]
    df = pd.DataFrame(records)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


# ═══════════════════════════════════════════════════════════════════
# Cache helpers
# ═══════════════════════════════════════════════════════════════════

def _cache_path(
    symbol: str, start_ms: int, end_ms: int, max_trades: int | None
) -> Path:
    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cap_tag = f"_{max_trades}" if max_trades is not None else "_nolimit"
    return _CACHE_DIR / f"{symbol}_{start_ms}_{end_ms}{cap_tag}_tick.pkl"


def _meta_path(pkl_path: Path) -> Path:
    return pkl_path.with_suffix(".meta.json")


def _read_meta(pkl_path: Path) -> dict | None:
    mp = _meta_path(pkl_path)
    if mp.exists():
        try:
            return json.loads(mp.read_text())
        except Exception:
            pass
    return None


def _write_meta(pkl_path: Path, meta: dict) -> None:
    mp = _meta_path(pkl_path)
    try:
        mp.write_text(json.dumps(meta))
    except Exception:
        pass


def _find_best_cache(
    symbol: str, start_ms: int, end_ms: int
) -> tuple[pd.DataFrame | None, Path | None, dict | None]:
    """Return the cached DataFrame with the most trades for this exact window,
    together with its path and metadata.  Returns (None, None, None) on miss."""
    best_df = None
    best_path = None
    best_count = 0
    for path in sorted(_CACHE_DIR.glob(f"{symbol}_{start_ms}_{end_ms}_*_tick.pkl")):
        try:
            df = pd.read_pickle(path)
            n = len(df)
            if n > best_count:
                best_df = df
                best_path = path
                best_count = n
        except Exception:
            continue
    meta = _read_meta(best_path) if best_path else None
    return best_df, best_path, meta


def _parse_cache_filename(path: Path) -> tuple[str, int, int, str] | None:
    """Parse {symbol}_{start_ms}_{end_ms}_{cap}_tick.pkl into (symbol, start_ms, end_ms, cap)."""
    m = re.match(r"^(.+)_(\d+)_(\d+)_(.+)_tick\.pkl$", path.name)
    if not m:
        return None
    return m.group(1), int(m.group(2)), int(m.group(3)), m.group(4)


def _find_superset_cache(
    symbol: str, start_ms: int, end_ms: int
) -> tuple[pd.DataFrame | None, Path | None, dict | None]:
    """Find a cached DataFrame whose time window fully contains [start_ms, end_ms].

    Prefers non-truncated caches, then those with the most trades.
    Returns (None, None, None) if no usable superset found.
    """
    if not _CACHE_DIR.exists():
        return None, None, None

    req_start = pd.to_datetime(start_ms, unit="ms")
    req_end = pd.to_datetime(end_ms, unit="ms")

    best_df = None
    best_path = None
    best_meta = None
    best_score = (-1, 0)  # (complete_boost, trade_count)

    for path in sorted(_CACHE_DIR.glob(f"{symbol}_*_tick.pkl")):
        parsed = _parse_cache_filename(path)
        if parsed is None:
            continue
        _sym, cache_start, cache_end, _cap = parsed
        if _sym != symbol:
            continue
        if not (cache_start <= start_ms and cache_end >= end_ms):
            continue
        try:
            df = pd.read_pickle(path)
            ts_min = df["timestamp"].min()
            ts_max = df["timestamp"].max()
            # Allow 60s boundary tolerance — real trades rarely land exactly on window edges.
            if not (
                ts_min <= req_start + pd.Timedelta(seconds=60)
                and ts_max >= req_end - pd.Timedelta(seconds=60)
            ):
                continue

            meta = _read_meta(path)
            n = len(df)
            complete = not (meta.get("truncated", False) if meta else False)
            score = (1 if complete else 0, n)
            if score > best_score:
                best_score = score
                best_df = df
                best_path = path
                best_meta = meta
        except Exception:
            continue

    return best_df, best_path, best_meta


def _find_overlapping_cache(
    symbol: str, start_ms: int, end_ms: int
) -> tuple[pd.DataFrame | None, dict | None, int, int]:
    """Find the best *complete* cache that partially overlaps with [start_ms, end_ms].

    Excludes exact matches and supersets (handled earlier).
    Returns (df, meta, cache_start_ms, cache_end_ms) or (None, None, 0, 0).
    """
    if not _CACHE_DIR.exists():
        return None, None, 0, 0

    best_df = None
    best_meta = None
    best_cache_start = 0
    best_cache_end = 0
    best_overlap_ms = 0
    best_score = (-1, 0, 0)

    for path in sorted(_CACHE_DIR.glob(f"{symbol}_*_tick.pkl")):
        parsed = _parse_cache_filename(path)
        if parsed is None:
            continue
        _sym, cache_start, cache_end, cap_str = parsed
        if _sym != symbol:
            continue
        # Must overlap
        if not (cache_start < end_ms and cache_end > start_ms):
            continue
        # Skip exact matches and supersets — handled by steps 2 / 2.5
        if cache_start <= start_ms and cache_end >= end_ms:
            continue

        overlap_ms = min(cache_end, end_ms) - max(cache_start, start_ms)
        if overlap_ms <= 0:
            continue

        try:
            df = pd.read_pickle(path)
            meta = _read_meta(path)

            # Only use complete caches so the overlap portion is trustworthy.
            complete = False
            if meta is not None:
                complete = not meta.get("truncated", True)
            else:
                complete = cap_str == "nolimit" or len(df) < int(cap_str)
            if not complete:
                continue

            # Verify actual data covers the overlap range.
            ts_min = df["timestamp"].min()
            ts_max = df["timestamp"].max()
            ov_start_ts = pd.to_datetime(max(cache_start, start_ms), unit="ms")
            ov_end_ts = pd.to_datetime(min(cache_end, end_ms), unit="ms")
            if not (
                ts_min <= ov_start_ts + pd.Timedelta(seconds=60)
                and ts_max >= ov_end_ts - pd.Timedelta(seconds=60)
            ):
                continue

            # Reject caches with large internal gaps in the overlap region
            # (overlap-created caches can have hidden gaps invisible to
            # boundary checks).
            ov_mask = (df["timestamp"] >= ov_start_ts) & (
                df["timestamp"] <= ov_end_ts
            )
            ov_slice = df.loc[ov_mask]
            if len(ov_slice) > 1:
                ov_diffs = ov_slice["timestamp"].diff().dropna()
                if ov_diffs.max() > pd.Timedelta(hours=2):
                    continue

            # Prefer non-overlap sources, then more overlap, then more trades.
            src_boost = 0 if (meta or {}).get("source") == "overlap" else 1
            score = (src_boost, overlap_ms, len(df))
            if score > best_score:
                best_score = score
                best_overlap_ms = overlap_ms
                best_df = df
                best_meta = meta
                best_cache_start = cache_start
                best_cache_end = cache_end
        except Exception:
            continue

    return best_df, best_meta, best_cache_start, best_cache_end


def _load_cache(
    symbol: str, start_ms: int, end_ms: int, max_trades: int | None
) -> pd.DataFrame | None:
    path = _cache_path(symbol, start_ms, end_ms, max_trades)
    if path.exists():
        try:
            df = pd.read_pickle(path)
            if not df.empty:
                return df
        except Exception:
            path.unlink(missing_ok=True)
            _meta_path(path).unlink(missing_ok=True)
    return None


def _save_cache(
    symbol: str,
    start_ms: int,
    end_ms: int,
    df: pd.DataFrame,
    max_trades: int | None,
    meta: dict | None = None,
) -> None:
    if df is None or df.empty:
        return
    # Purge old-style cache
    old_path = _CACHE_DIR / f"{symbol}_{start_ms}_{end_ms}_tick.pkl"
    old_path.unlink(missing_ok=True)
    old_path.with_suffix(".meta.json").unlink(missing_ok=True)

    path = _cache_path(symbol, start_ms, end_ms, max_trades)
    try:
        df.to_pickle(path)
        if meta:
            _write_meta(path, meta)
    except Exception:
        path.unlink(missing_ok=True)
        _meta_path(path).unlink(missing_ok=True)


# ═══════════════════════════════════════════════════════════════════
# Main tick fetcher (with cache promotion + timing)
# ═══════════════════════════════════════════════════════════════════

def fetch_agg_trades_window(
    symbol: str,
    start_ms: int,
    end_ms: int,
    max_trades: int | None = None,
    *,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Fetch aggregated trades within [start_ms, end_ms].

    - Exact cache hit → instant return.
    - Cache from a *smaller* cap for the same window → resume each
      truncated slice from its last aggTradeId, avoiding re-download.
    - Otherwise → parallel sliced fetch with rate limiting.
    """
    t0 = time.monotonic()

    # ── 1. exact cache hit ──
    if use_cache:
        df = _load_cache(symbol, start_ms, end_ms, max_trades)
        if df is not None:
            df.attrs["cache_hit"] = "exact"
            df.attrs["elapsed_s"] = round(time.monotonic() - t0, 1)
            return df

    # ── 2. cache promotion (same window, different cap) ──
    cached_df: pd.DataFrame | None = None
    cached_path: Path | None = None
    cached_meta: dict | None = None
    if use_cache:
        cached_df, cached_path, cached_meta = _find_best_cache(
            symbol, start_ms, end_ms
        )
        if cached_df is not None:
            # Validate actual time coverage — must span the requested window
            # (some caches are incomplete due to prior truncated overlap stitches).
            _ts_min = cached_df["timestamp"].min()
            _ts_max = cached_df["timestamp"].max()
            _req_start = pd.to_datetime(start_ms, unit="ms")
            _req_end = pd.to_datetime(end_ms, unit="ms")
            if not (
                _ts_min <= _req_start + pd.Timedelta(minutes=5)
                and _ts_max >= _req_end - pd.Timedelta(minutes=5)
            ):
                cached_df = None
                cached_path = None
                cached_meta = None

        if cached_df is not None:
            # Determine if the cached data is complete (not truncated).
            cached_complete = False
            if cached_meta is not None:
                cached_complete = not cached_meta.get("truncated", True)
            elif cached_path is not None:
                parsed = _parse_cache_filename(cached_path)
                if parsed is not None:
                    cap_str = parsed[3]
                    cached_complete = (
                        cap_str == "nolimit" or len(cached_df) < int(cap_str)
                    )
            # Return early if complete, or if cached rows already satisfy the cap.
            if cached_complete or (
                max_trades is not None and len(cached_df) >= max_trades
            ):
                cached_df.attrs["cache_hit"] = "promoted_complete"
                cached_df.attrs["elapsed_s"] = round(time.monotonic() - t0, 1)
                return cached_df
            # Metadata missing and incomplete — can't resume without per-slice info.
            if cached_meta is None:
                cached_df = None

    # ── 2.5. superset cache (larger window fully contains our window) ──
    if use_cache:
        super_df, super_path, super_meta = _find_superset_cache(
            symbol, start_ms, end_ms
        )
        if super_df is not None:
            req_start = pd.to_datetime(start_ms, unit="ms")
            req_end = pd.to_datetime(end_ms, unit="ms")
            mask = (super_df["timestamp"] >= req_start) & (
                super_df["timestamp"] <= req_end
            )
            sliced = super_df.loc[mask].copy()
            sliced.attrs["tick_truncated"] = super_meta.get(
                "truncated", False
            ) if super_meta else False
            sliced.attrs["elapsed_s"] = round(time.monotonic() - t0, 1)
            sliced.attrs["cache_hit"] = "superset"
            if use_cache:
                _save_cache(symbol, start_ms, end_ms, sliced, max_trades)
            return sliced

    # ── 2.6. overlapping cache (partial overlap — stitch cached + fresh) ──
    if use_cache:
        overlap_df, overlap_meta, ov_cache_start, ov_cache_end = (
            _find_overlapping_cache(symbol, start_ms, end_ms)
        )
        if overlap_df is not None:
            ov_actual_start = max(ov_cache_start, start_ms)
            ov_actual_end = min(ov_cache_end, end_ms)
            ov_start_ts = pd.to_datetime(ov_actual_start, unit="ms")
            ov_end_ts = pd.to_datetime(ov_actual_end, unit="ms")

            mask = (overlap_df["timestamp"] >= ov_start_ts) & (
                overlap_df["timestamp"] <= ov_end_ts
            )
            ov_data = overlap_df.loc[mask].copy()
            parts = [ov_data]
            any_trunc = False

            # Recalculate missing ranges from actual data coverage, not file
            # timestamps.  File timestamps can drift from real coverage when a
            # cache was itself overlap-created, leading to under-sized gaps.
            if len(ov_data) > 0:
                actual_ov_start = ov_data["timestamp"].min()
                actual_ov_end = ov_data["timestamp"].max()
                ov_start_ms = int(actual_ov_start.timestamp() * 1000)
                ov_end_ms = int(actual_ov_end.timestamp() * 1000)
            else:
                ov_start_ms = ov_actual_start
                ov_end_ms = ov_actual_end

            total_window_ms = end_ms - start_ms
            missing_ranges: list[tuple[int, int]] = []
            if start_ms < ov_start_ms:
                missing_ranges.append((start_ms, ov_start_ms - 1))
            if ov_end_ms < end_ms:
                missing_ranges.append((ov_end_ms + 1, end_ms))

            for miss_start, miss_end in missing_ranges:
                miss_ms = miss_end - miss_start + 1
                miss_cap = (
                    None
                    if max_trades is None
                    else max(1000, int(max_trades * miss_ms / total_window_ms))
                )
                miss_df = fetch_agg_trades_window(
                    symbol,
                    miss_start,
                    miss_end,
                    max_trades=miss_cap,
                    use_cache=False,
                )
                if not miss_df.empty:
                    parts.append(miss_df)
                    if miss_df.attrs.get("tick_truncated", False):
                        any_trunc = True

            result = pd.concat(parts, ignore_index=True)
            result.sort_values("timestamp", inplace=True)
            result.reset_index(drop=True, inplace=True)

            # Post-stitch validation: reject results with large internal gaps
            # (indicates the overlap source had hidden corruption).
            valid = True
            if len(result) > 1:
                _diffs = result["timestamp"].diff().dropna()
                if _diffs.max() > pd.Timedelta(hours=2):
                    valid = False

            if valid:
                result.attrs["tick_truncated"] = any_trunc
                result.attrs["elapsed_s"] = round(time.monotonic() - t0, 1)
                result.attrs["cache_hit"] = "overlap"
                if use_cache:
                    slice_entries: list[dict] = []
                    # Overlap portion from cache
                    if len(ov_data) > 0:
                        slice_entries.append({
                            "start_ms": ov_start_ms,
                            "end_ms": ov_end_ms,
                            "trade_count": len(ov_data),
                            "truncated": False,
                            "source": "cached",
                        })
                    # Gap fetches
                    for i, (ms, me) in enumerate(missing_ranges):
                        pi = 1 + i
                        if pi < len(parts) and len(parts[pi]) > 0:
                            slice_entries.append({
                                "start_ms": ms,
                                "end_ms": me,
                                "trade_count": len(parts[pi]),
                                "truncated": parts[pi].attrs.get("tick_truncated", False),
                                "source": "fetched",
                            })
                    meta = {
                        "total_trades": len(result),
                        "truncated": any_trunc,
                        "elapsed_s": result.attrs["elapsed_s"],
                        "source": "overlap",
                        "slices": slice_entries,
                    }
                    _save_cache(symbol, start_ms, end_ms, result, max_trades, meta)
                return result
            # Validation failed → fall through to fresh download (step 3).

    # ── 3. build slice plan ──
    window_ms = end_ms - start_ms
    n_slices = min(TICK_PARALLEL_SLICES, max(1, window_ms // 3_600_000))
    slice_ms = window_ms // n_slices

    slices: list[tuple[int, int]] = []
    for i in range(n_slices):
        s = start_ms + i * slice_ms
        e = (s + slice_ms - 1) if i < n_slices - 1 else end_ms
        slices.append((s, e))

    cap_per_slice = (
        None if max_trades is None else max(1000, max_trades // n_slices)
    )

    # ── 4. build resume map from cached metadata ──
    resume_map: dict[tuple[int, int], int] = {}  # (s, e) → resume_from_id
    if cached_df is not None and cached_meta is not None:
        cached_total = cached_meta.get("total_trades", len(cached_df))
        new_cap_is_larger = (
            max_trades is None or max_trades > cached_total
        )
        if new_cap_is_larger:
            for sm in cached_meta.get("slices", []):
                key = (sm["start_ms"], sm["end_ms"])
                if sm.get("truncated") and sm.get("last_agg_id") is not None:
                    resume_map[key] = sm["last_agg_id"] + 1

    limiter = _rate_limiter

    all_rows: list[dict] = []
    slice_meta: list[dict] = []
    any_truncated = False

    # Include cached data for slices we won't re-fetch
    if cached_df is not None and resume_map:
        all_rows.extend(_df_to_rows(cached_df))

    with ThreadPoolExecutor(max_workers=n_slices) as pool:
        futs: dict = {}
        for s, e in slices:
            cap = cap_per_slice
            resume_id = resume_map.get((s, e))
            if resume_id is not None:
                # For resumed slices, cap only the NEW trades
                if cap is not None:
                    existing = sum(
                        1
                        for r in all_rows
                        if s <= r["T"] <= e
                    )
                    cap = max(1000, cap - existing)
            futs[
                pool.submit(
                    _fetch_slice, symbol, s, e, cap, limiter,
                    resume_from_id=resume_id,
                )
            ] = (s, e)

        for fut in as_completed(futs):
            s, e = futs[fut]
            try:
                rows, truncated, last_agg = fut.result()
                all_rows.extend(rows)
                if truncated:
                    any_truncated = True
                slice_meta.append({
                    "start_ms": s,
                    "end_ms": e,
                    "last_agg_id": last_agg,
                    "trade_count": len(rows),
                    "truncated": truncated,
                })
            except Exception as exc:
                for f in futs:
                    f.cancel()
                raise exc

    df = _trades_to_df(all_rows)
    elapsed = round(time.monotonic() - t0, 1)
    df.attrs["tick_truncated"] = any_truncated
    df.attrs["elapsed_s"] = elapsed
    if cached_df is not None:
        df.attrs["cache_hit"] = "promoted_partial" if resume_map else "promoted_complete"
    else:
        df.attrs["cache_hit"] = "miss"

    # ── save cache + metadata ──
    if use_cache:
        meta = {
            "total_trades": len(df),
            "truncated": any_truncated,
            "elapsed_s": elapsed,
            "slices": slice_meta,
        }
        _save_cache(symbol, start_ms, end_ms, df, max_trades, meta)
    return df


def _df_to_rows(df: pd.DataFrame) -> list[dict]:
    """Reverse _trades_to_df: convert cached DataFrame back to raw dicts."""
    rows: list[dict] = []
    for _, row in df.iterrows():
        rows.append({
            "p": str(row["price"]),
            "q": str(row["volume"]),
            "T": int(row["timestamp"].timestamp() * 1000),
            "a": int(row["agg_id"]),
        })
    return rows


# ═══════════════════════════════════════════════════════════════════
# Unified loader
# ═══════════════════════════════════════════════════════════════════

def load_data(
    symbol: str,
    source: str,
    timeframe: str,
    kline_interval: str = "1h",
    tick_max_trades: int | None = None,
    anchor_end_ms: int | None = None,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Unified loader.

    For 'kline': returns OHLCV DataFrame.
    For 'tick': returns price/volume/timestamp/agg_id DataFrame.

    *tick_max_trades*: ``None`` → default 500k, ``0`` → no limit,
    positive int → explicit cap.
    *anchor_end_ms*: explicit window end; ``None`` = now.
    *use_cache*: enables disk cache (only for anchored / historical queries).
    """
    end_ms = anchor_end_ms if anchor_end_ms is not None else int(time.time() * 1000)
    window_ms = get_timeframe_ms(timeframe)
    start_ms = end_ms - window_ms

    if source == "kline":
        interval = KLINE_INTERVALS.get(kline_interval, "1h")
        return fetch_klines(symbol, interval, start_ms, end_ms)

    # tick
    if tick_max_trades is None:
        cap = _TICK_DEFAULT_MAX
    elif tick_max_trades == 0:
        cap = None
    else:
        cap = tick_max_trades
    do_cache = use_cache and anchor_end_ms is not None
    return fetch_agg_trades_window(
        symbol, start_ms, end_ms, max_trades=cap, use_cache=do_cache
    )
