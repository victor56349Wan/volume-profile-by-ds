"""Volume Profile Dashboard — BTCUSDT & ETHUSDT comparison with kline/tick toggle."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import time

import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.binance_loader import (
    TICK_PARALLEL_SLICES,
    estimate_tick_count,
    get_timeframe_ms,
    load_data,
    TIMEFRAME_MAP,
)
from src.volume_profile import calculate

st.set_page_config(
    page_title="Volume Profile — BTC & ETH",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.1rem; }
[data-testid="stMetricLabel"] { font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)

SYMBOLS = ["BTCUSDT", "ETHUSDT"]
COLORS = {"BTCUSDT": "#F7931A", "ETHUSDT": "#627EEA"}

# ── Sidebar Controls ──────────────────────────────────────────────

st.sidebar.title("Controls")

source = st.sidebar.radio(
    "Data Source",
    options=["kline", "tick"],
    format_func=lambda x: "K-line (OHLCV)" if x == "kline" else "Tick (aggTrades)",
    help="K-line distributes candle volume across its high-low range. "
    "Tick bins each trade at its exact execution price.",
)

timeframe = st.sidebar.selectbox(
    "Time Window",
    options=list(TIMEFRAME_MAP.keys()),
    index=2,  # default 24h
    help="Analysis lookback period.",
)

# ── Date anchor ──
today = date.today()
anchor_date = st.sidebar.date_input(
    "Anchor date (UTC)",
    value=today,
    max_value=today,
    help="Window ends at 23:59:59 UTC on this date. "
    "Choose today for live / relative-to-now data.",
)
if anchor_date == today:
    anchor_end_ms = None  # "now"
else:
    # End of selected day in UTC (inclusive): start of next day minus 1ms
    anchor_end_ms = int(
        pd.Timestamp(anchor_date, tz="UTC").timestamp() * 1000
        + 86_400_000 - 1
    )

_end_ms = anchor_end_ms if anchor_end_ms is not None else int(time.time() * 1000)
_start_ms = _end_ms - get_timeframe_ms(timeframe)

if source == "kline":
    kline_interval = st.sidebar.selectbox(
        "K-line Interval",
        options=["1s", "1m", "5m", "15m", "1h"],
        index=1,  # default 1m
        key="kline_interval_select",
        help="Candle interval for kline-based profile.",
    )
    tick_max_trades = None   # not used
    tick_use_cache = False   # not used
else:
    kline_interval = "1h"  # not used

    _LIMIT_OPTIONS = [100_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 0]
    _LIMIT_LABELS = {0: "No limit"}
    tick_limit_val = st.sidebar.selectbox(
        "Tick trade limit",
        options=_LIMIT_OPTIONS,
        format_func=lambda x: _LIMIT_LABELS.get(x, f"{x:,}"),
        index=len(_LIMIT_OPTIONS) - 1,  # default No limit
        key="tick_limit_select",
        help="Max aggTrades to fetch per symbol. "
        "Higher = more coverage but slower. "
        "'No limit' fetches every trade in the window.",
    )
    tick_max_trades = tick_limit_val  # 0 = no limit, >0 = specific cap

    tick_use_cache = st.sidebar.checkbox(
        "Cache tick data locally",
        value=True,
        help="Save fetched tick data to .cache/ so repeat queries "
        "on the same historical date load instantly.",
    )

    # Time estimate
    no_limit = (tick_max_trades == 0)
    if no_limit:
        est_pages_str = "?"
        est_sec = "? (depends on volume)"
    else:
        est_pages = tick_max_trades // 1000
        est_pages_str = str(est_pages)
        est_sec = f"~{est_pages / 15:.0f}s"
    st.sidebar.caption(
        f"≈ {est_pages_str} API calls, {est_sec} "
        f"(parallel, {TICK_PARALLEL_SLICES} slices)"
    )

    # Guidance for large windows
    if timeframe in ("3d", "7d"):
        if no_limit and anchor_date == today:
            st.sidebar.warning(
                "**No limit + live data** will re-fetch every 60s. "
                "Pick a specific historical date to enable caching."
            )
        elif not no_limit:
            st.sidebar.info(
                "For 3d/7d windows, **K-line** loads in seconds and covers "
                "the full window. Use Tick for precision on shorter windows, "
                "or select 'No limit' + a historical date for cached full coverage."
            )

    st.sidebar.divider()
    if st.sidebar.button(
        "Estimate trade count",
        help="Use 1m klines to estimate how many aggTrades exist in this window.",
    ):
        with st.spinner("Estimating trade count..."):
            try:
                est_btc = estimate_tick_count("BTCUSDT", _start_ms, _end_ms)
                est_eth = estimate_tick_count("ETHUSDT", _start_ms, _end_ms)
                st.sidebar.success(
                    f"BTC: ≈{est_btc:,}  |  ETH: ≈{est_eth:,} trades"
                )
                suggested = max(est_btc, est_eth)
                if suggested > 0:
                    st.sidebar.caption(
                        f"Suggested tick limit: ≥{suggested:,} for full coverage"
                    )
            except Exception as exc:
                st.sidebar.error(f"Estimation failed: {exc}")

num_bins = st.sidebar.slider(
    "Price Bins",
    min_value=30,
    max_value=200,
    value=100,
    step=10,
    help="Number of equal-width price buckets.",
)

va_pct = st.sidebar.slider(
    "Value Area %",
    min_value=50,
    max_value=90,
    value=70,
    step=5,
    help="Percentage of total volume considered the 'value area'.",
) / 100.0

# ── Data Loading ──────────────────────────────────────────────────

st.title("Volume Profile: BTCUSDT vs ETHUSDT")
if anchor_date == today:
    window_desc = f"last **{timeframe}** (from now)"
else:
    window_desc = f"**{timeframe}** ending **{anchor_date}**"
st.caption(
    f"Source: **{source.upper()}** · Window: {window_desc}"
    + (f" · Interval: **{kline_interval}**" if source == "kline" else "")
    + f" · Bins: **{num_bins}** · VA: **{int(va_pct*100)}%**"
)

st.divider()


@st.cache_data(ttl=60, show_spinner=False)
def _load(symbol, src, tf, interval, tick_cap, anchor_ms, cache_enabled):
    return load_data(symbol, src, tf, interval,
                     tick_max_trades=tick_cap, anchor_end_ms=anchor_ms,
                     use_cache=cache_enabled)


col1, col2 = st.columns(2)

results = {}
dataframes = {}

# Load both symbols concurrently with a shared rate limiter.
_load_msg = f"Loading BTCUSDT & ETHUSDT {source} data..."
if source == "tick":
    if tick_max_trades == 0:
        _load_msg += " (no limit)"
    elif tick_max_trades >= 1_000_000:
        _load_msg += f" (up to {tick_max_trades:,} trades)"
    elif tick_max_trades >= 500_000:
        _load_msg += f" (up to {tick_max_trades:,} trades)"

with st.spinner(_load_msg):
    with ThreadPoolExecutor(max_workers=2) as _pool:
        _futs = {
            _pool.submit(
                _load, sym, source, timeframe, kline_interval,
                tick_max_trades, anchor_end_ms, tick_use_cache,
            ): sym
            for sym in SYMBOLS
        }
        _loaded: dict = {}
        for _fut in as_completed(_futs):
            _sym = _futs[_fut]
            try:
                _loaded[_sym] = _fut.result()
            except Exception as _exc:
                _loaded[_sym] = _exc

for col, sym in zip([col1, col2], SYMBOLS):
    with col:
        try:
            df_or_err = _loaded[sym]
            if isinstance(df_or_err, Exception):
                raise df_or_err
            df = df_or_err
            if df.empty:
                st.error(f"No {sym} data returned from Binance. Try a shorter window.")
                results[sym] = None
                continue

            dataframes[sym] = df
            result = calculate(df, source=source, num_bins=num_bins, value_area_pct=va_pct)
            results[sym] = result

            # Data coverage display
            ts_col = "open_time" if source == "kline" else "timestamp"
            actual_start = df[ts_col].min()
            actual_end = df[ts_col].max()
            row_count = len(df)

            if source == "tick":
                truncated = bool(df.attrs.get("tick_truncated", False))
                covered_h = (actual_end - actual_start).total_seconds() / 3600
                cap_str = "∞" if tick_max_trades == 0 else f"{tick_max_trades:,}"

                if truncated:
                    st.warning(
                        f"**Data truncated** — at least one time slice hit its cap. "
                        f"Fetched {row_count:,} / {cap_str} trades; "
                        f"total volume is **underestimated**.\n\n"
                        f"Time span: {actual_start.strftime('%m-%d %H:%M')} → "
                        f"{actual_end.strftime('%m-%d %H:%M')} "
                        f"({covered_h:.1f}h, with gaps between parallel slices).\n\n"
                        f"↳ Increase 'Tick trade limit' or switch to K-line for complete coverage."
                    )
                else:
                    st.caption(
                        f"Complete · {row_count:,} / {cap_str} trades · "
                        f"{actual_start.strftime('%m-%d %H:%M')} → "
                        f"{actual_end.strftime('%m-%d %H:%M')}"
                    )
            else:
                # kline — always complete thanks to pagination
                st.caption(
                    f"Full window · {row_count:,} candles · "
                    f"{actual_start.strftime('%m-%d %H:%M')} → "
                    f"{actual_end.strftime('%m-%d %H:%M')}"
                )

            elapsed = df.attrs.get("elapsed_s")
            if elapsed is not None and elapsed > 0:
                speed = row_count / elapsed
                cache_hit = df.attrs.get("cache_hit", "miss")
                cache_labels = {
                    "exact": "exact cache hit",
                    "promoted_complete": "promoted (complete from smaller cap)",
                    "promoted_partial": "promoted (partial, resumed from last ID)",
                    "superset": "superset (sliced from larger cached window)",
                    "overlap": "overlap (stitched: cached + fetched gap)",
                    "miss": "fresh download",
                }
                cache_label = cache_labels.get(cache_hit, cache_hit)
                st.caption(
                    f"{cache_label} · {elapsed:.1f}s · {speed:,.0f} rows/s"
                )

        except Exception as e:
            st.error(f"Failed to load {sym}: {e}")
            results[sym] = None

# ── Charts ────────────────────────────────────────────────────────

for col, sym in zip([col1, col2], SYMBOLS):
    result = results.get(sym)
    if result is None:
        continue

    with col:
        st.subheader(sym)

        # Metrics row
        m1, m2, m3, m4 = st.columns(4)
        price_fmt = ".2f" if sym == "ETHUSDT" else ".2f"
        m1.metric("POC", f"${result['poc_price']:{price_fmt}}")
        m2.metric("VAH", f"${result['vah_price']:{price_fmt}}")
        m3.metric("VAL", f"${result['val_price']:{price_fmt}}")
        m4.metric("Total Vol", f"{result['total_volume']:,.0f}")

        # Volume profile chart
        fig = go.Figure()

        bin_centers = result["bin_centers"]
        profile = result["volume_profile"]
        bar_height = bin_centers[1] - bin_centers[0]

        fig.add_trace(
            go.Bar(
                x=profile,
                y=bin_centers,
                orientation="h",
                marker_color=COLORS[sym],
                marker_opacity=0.75,
                name="Volume",
                hovertemplate="Price: %{y:,.2f}<br>Volume: %{x:,.0f}<extra></extra>",
            )
        )

        # POC line
        poc = result["poc_price"]
        fig.add_hline(
            y=poc,
            line_dash="dash",
            line_color="red",
            line_width=1.5,
            annotation_text=f" POC {poc:{price_fmt}}",
            annotation_position="top right",
            annotation_font_color="red",
        )

        # Value Area band
        fig.add_hrect(
            y0=result["val_price"],
            y1=result["vah_price"],
            fillcolor="orange",
            opacity=0.15,
            line_width=0,
            name="Value Area",
        )

        # Annotate VA boundaries
        for label, y_pos in [
            (f"VAH {result['vah_price']:{price_fmt}}", result["vah_price"]),
            (f"VAL {result['val_price']:{price_fmt}}", result["val_price"]),
        ]:
            fig.add_hline(
                y=y_pos,
                line_dash="dot",
                line_color="orange",
                line_width=1,
                annotation_text=label,
                annotation_position="right",
                annotation_font_size=9,
                annotation_font_color="orange",
            )

        fig.update_layout(
            height=500,
            margin=dict(l=10, r=10, t=10, b=10),
            xaxis_title="Volume",
            yaxis_title="Price (USDT)",
            showlegend=False,
            bargap=0,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )

        st.plotly_chart(fig, use_container_width=True, key=f"chart_{sym}")

# ── Cross-source comparison (always load kline for reference) ──

kline_profiles: dict = {}
if source == "tick":
    # Load kline data for comparison (fast, ~1-2s, sequential to avoid
    # Streamlit ScriptRunContext warnings from ThreadPoolExecutor).
    _comp_interval = "1m"
    with st.spinner("Loading kline data for cross-source comparison..."):
        for sym in SYMBOLS:
            try:
                kdf = _load(sym, "kline", timeframe, _comp_interval,
                            None, anchor_end_ms, False)
                if not kdf.empty:
                    kline_profiles[sym] = calculate(
                        kdf, source="kline", num_bins=num_bins,
                        value_area_pct=va_pct,
                    )
            except Exception:
                kline_profiles[sym] = None
else:
    # Primary is kline — results already hold the kline profiles.
    kline_profiles = {sym: results.get(sym) for sym in SYMBOLS}

# ── Comparison Summary ──────────────────────────────────────────

tick_profiles = results if source == "tick" else None

if all(r is not None for r in results.values()):
    st.divider()
    st.subheader("Comparison Summary")

    r_btc = results["BTCUSDT"]
    r_eth = results["ETHUSDT"]

    # ── Cross-source POC/VAH/VAL table ──
    if tick_profiles is not None:
        st.markdown("**Tick vs K-line — POC / VAH / VAL**")
        for sym in SYMBOLS:
            tp = tick_profiles.get(sym)
            kp = kline_profiles.get(sym)
            if tp is None or kp is None:
                st.write(f"**{sym}**: N/A")
                continue
            price_fmt = ".2f" if sym == "ETHUSDT" else ".2f"
            rows = []
            for label, key in [("POC", "poc_price"), ("VAH", "vah_price"), ("VAL", "val_price")]:
                tv = tp[key]
                kv = kp[key]
                diff = tv - kv
                diff_pct = (tv / kv - 1) * 100 if kv != 0 else 0.0
                rows.append({
                    "": label,
                    "Tick": f"${tv:{price_fmt}}",
                    "K-line": f"${kv:{price_fmt}}",
                    "Diff": f"${diff:+,{price_fmt}}",
                    "Diff%": f"{diff_pct:+.2f}%",
                })
            st.write(f"**{sym}**")
            st.dataframe(
                rows, use_container_width=True, hide_index=True,
            )
    else:
        st.markdown("**POC / VAH / VAL**")
        kp_btc = kline_profiles.get("BTCUSDT")
        kp_eth = kline_profiles.get("ETHUSDT")
        if kp_btc and kp_eth:
            st.write(f"BTC: POC ${kp_btc['poc_price']:,.2f}  |  "
                     f"VAH ${kp_btc['vah_price']:,.2f}  |  "
                     f"VAL ${kp_btc['val_price']:,.2f}")
            st.write(f"ETH: POC ${kp_eth['poc_price']:,.2f}  |  "
                     f"VAH ${kp_eth['vah_price']:,.2f}  |  "
                     f"VAL ${kp_eth['val_price']:,.2f}")

    # ── Metrics row ──
    comp_col1, comp_col2, comp_col3, comp_col4 = st.columns(4)

    with comp_col1:
        st.markdown("**POC (Point of Control)**")
        st.write(f"BTC: ${r_btc['poc_price']:,.2f}")
        st.write(f"ETH: ${r_eth['poc_price']:,.2f}")

    with comp_col2:
        st.markdown("**Value Area Width**")
        btc_va_w = r_btc["vah_price"] - r_btc["val_price"]
        eth_va_w = r_eth["vah_price"] - r_eth["val_price"]
        st.write(f"BTC: ${btc_va_w:,.2f} ({btc_va_w/r_btc['poc_price']*100:.3f}%)")
        st.write(f"ETH: ${eth_va_w:,.2f} ({eth_va_w/r_eth['poc_price']*100:.3f}%)")

    with comp_col3:
        st.markdown("**Total Volume**")
        st.write(f"BTC: {r_btc['total_volume']:,.0f}")
        st.write(f"ETH: {r_eth['total_volume']:,.0f}")

    with comp_col4:
        st.markdown("**Rows / Cap**")
        for sym, df in dataframes.items():
            if df is not None and not df.empty:
                n = len(df)
                if source == "tick":
                    cap_str = "∞" if tick_max_trades == 0 else f"{tick_max_trades:,}"
                    st.write(f"{sym[:3]}: {n:,} / {cap_str}")
                else:
                    st.write(f"{sym[:3]}: {n:,} candles")
            else:
                st.write(f"{sym[:3]}: N/A")
