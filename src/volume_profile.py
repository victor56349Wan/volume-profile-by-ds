"""Volume Profile calculation — supports both kline and tick data sources."""

import numpy as np
import pandas as pd


def calc_from_klines(
    df: pd.DataFrame, num_bins: int = 100, value_area_pct: float = 0.70
) -> dict:
    """Compute volume profile from OHLCV data.

    Distributes each candle's volume across its high-low range proportionally
    to the overlap with each price bin.
    """
    high = df["High"].values
    low = df["Low"].values
    volume = df["Volume"].values

    global_low = np.min(low)
    global_high = np.max(high)

    if global_high == global_low:
        global_high += 1.0

    bin_edges = np.linspace(global_low, global_high, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    profile = np.zeros(num_bins)

    bin_low = bin_edges[:-1]
    bin_high = bin_edges[1:]

    for i in range(len(df)):
        h, l, vol = high[i], low[i], volume[i]

        if h == l:
            idx = np.searchsorted(bin_edges, h, side="right") - 1
            if 0 <= idx < num_bins:
                profile[idx] += vol
            continue

        overlap_low = np.maximum(l, bin_low)
        overlap_high = np.minimum(h, bin_high)
        overlap_len = np.maximum(0.0, overlap_high - overlap_low)
        weights = overlap_len / (h - l)
        profile += vol * weights

    if profile.sum() == 0:
        raise ValueError("Total volume is zero — check input data.")

    return _build_result(profile, bin_edges, bin_centers, value_area_pct)


def calc_from_ticks(
    df: pd.DataFrame, num_bins: int = 100, value_area_pct: float = 0.70
) -> dict:
    """Compute volume profile from tick/aggTrades data.

    Each trade is binned directly at its execution price.
    """
    prices = df["price"].values
    volumes = df["volume"].values

    global_low = np.min(prices)
    global_high = np.max(prices)

    if global_high == global_low:
        global_high += 1.0

    bin_edges = np.linspace(global_low, global_high, num_bins + 1)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

    # np.digitize returns 1..len(edges)-1; subtract 1 for 0-indexed bins
    bin_indices = np.digitize(prices, bin_edges) - 1
    bin_indices = np.clip(bin_indices, 0, num_bins - 1)

    profile = np.zeros(num_bins)
    for idx, vol in zip(bin_indices, volumes):
        profile[idx] += vol

    if profile.sum() == 0:
        raise ValueError("Total volume is zero — check input data.")

    return _build_result(profile, bin_edges, bin_centers, value_area_pct)


def _build_result(
    profile: np.ndarray,
    bin_edges: np.ndarray,
    bin_centers: np.ndarray,
    value_area_pct: float,
) -> dict:
    """Attach POC and Value Area to the profile."""
    num_bins = len(profile)
    total_volume = profile.sum()

    # --- POC ---
    poc_index = int(np.argmax(profile))
    poc_price = float(bin_centers[poc_index])

    # --- Value Area (expand from POC outward) ---
    target_vol = total_volume * value_area_pct
    lower_idx = upper_idx = poc_index
    accumulated = profile[poc_index]

    while accumulated < target_vol:
        vol_below = profile[lower_idx - 1] if lower_idx > 0 else -1.0
        vol_above = profile[upper_idx + 1] if upper_idx < num_bins - 1 else -1.0

        if vol_below < 0 and vol_above < 0:
            break

        if vol_below > vol_above:
            lower_idx -= 1
            accumulated += profile[lower_idx]
        else:
            upper_idx += 1
            accumulated += profile[upper_idx]

    val_price = float(bin_edges[lower_idx])
    vah_price = float(bin_edges[upper_idx + 1])

    return {
        "bin_edges": bin_edges,
        "bin_centers": bin_centers,
        "volume_profile": profile,
        "poc_index": poc_index,
        "poc_price": poc_price,
        "vah_price": vah_price,
        "val_price": val_price,
        "total_volume": total_volume,
    }


def calculate(
    df: pd.DataFrame,
    source: str,
    num_bins: int = 100,
    value_area_pct: float = 0.70,
) -> dict:
    """Dispatcher: pick calc_from_klines or calc_from_ticks based on source."""
    if source == "kline":
        return calc_from_klines(df, num_bins, value_area_pct)
    return calc_from_ticks(df, num_bins, value_area_pct)
