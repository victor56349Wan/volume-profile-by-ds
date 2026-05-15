"""Volume Profile Analysis — multi-source comparison with kline/tick/yahoo toggle."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import time

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from src.binance_loader import (
    TICK_PARALLEL_SLICES,
    estimate_tick_count,
    get_timeframe_ms,
    load_data as binance_load,
    TIMEFRAME_MAP,
)
from src.yahoo_loader import (
    get_yahoo_timeframe_ms,
    load_data as yahoo_load,
    YAHOO_TIMEFRAME_MAP,
    YAHOO_INTRADAY_INTERVALS,
    YAHOO_DAILY_INTERVALS,
)
from src.volume_profile import calculate

st.set_page_config(
    page_title="Volume Profile Analysis",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.1rem; }
[data-testid="stMetricLabel"] { font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)

BINANCE_SYMBOLS = ["BTCUSDT", "ETHUSDT"]
COLORS = {"BTCUSDT": "#F7931A", "ETHUSDT": "#627EEA", "yahoo": "#5DADE2"}
YAHOO_ALL_INTERVALS = YAHOO_INTRADAY_INTERVALS + YAHOO_DAILY_INTERVALS


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def build_vp_chart(result, base_hex, source_label):
    """Build a color-coded volume profile chart for a single symbol."""
    bin_centers = result["bin_centers"]
    profile = result["volume_profile"]
    bin_edges = result["bin_edges"]
    num_bins_actual = len(profile)
    poc_index = result["poc_index"]

    val_price = result["val_price"]
    vah_price = result["vah_price"]
    val_bin = int(np.searchsorted(bin_edges, val_price, side="right") - 1)
    vah_bin = int(np.searchsorted(bin_edges, vah_price, side="right") - 1)
    val_bin = max(0, min(val_bin, num_bins_actual - 1))
    vah_bin = max(0, min(vah_bin, num_bins_actual - 1))

    poc_color = hex_to_rgba(base_hex, 0.90)
    va_color = hex_to_rgba(base_hex, 0.45)
    outside_color = hex_to_rgba(base_hex, 0.10)

    bar_colors = np.array([outside_color] * num_bins_actual, dtype=object)
    if val_bin <= vah_bin:
        va_mask = np.zeros(num_bins_actual, dtype=bool)
        va_mask[val_bin : vah_bin + 1] = True
        bar_colors[va_mask] = va_color
    bar_colors[poc_index] = poc_color

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            x=profile,
            y=bin_centers,
            orientation="h",
            marker_color=bar_colors,
            marker_opacity=1.0,
            name="Volume",
            hovertemplate="Price: %{y:,.2f}<br>Volume: %{x:,.0f}<extra></extra>",
        )
    )

    price_fmt = ".2f"
    poc = result["poc_price"]
    fig.add_hline(
        y=poc,
        line_dash="dash",
        line_color="red",
        line_width=1.5,
        annotation_text=f" POC {poc:{price_fmt}}",
        annotation_position="top right",
        annotation_font_color="red",
        annotation_font_size=10,
    )

    fig.add_hrect(
        y0=result["val_price"],
        y1=result["vah_price"],
        fillcolor="orange",
        opacity=0.10,
        line_width=0,
        name="Value Area",
    )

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
        yaxis_title="Price",
        showlegend=False,
        bargap=0,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    return fig


# ── Sidebar Controls ──────────────────────────────────────────────

st.sidebar.title("Controls")

source = st.sidebar.radio(
    "Data Source",
    options=["kline", "tick", "yahoo"],
    format_func=lambda x: {
        "kline": "Binance K-line (OHLCV)",
        "tick": "Binance Tick (aggTrades)",
        "yahoo": "Yahoo Finance (US Stock)",
    }[x],
    help="Binance for crypto, Yahoo Finance for US stocks.",
)

# ── Source-specific controls ──
if source == "yahoo":
    ticker_raw = st.sidebar.text_input(
        "Ticker Symbols (comma-separated)",
        value="AAPL, MSFT",
        help="US stock tickers, e.g. AAPL, MSFT, TSLA, GOOGL.",
    )
    tickers = [
        t.strip().upper()
        for t in ticker_raw.split(",")
        if t.strip()
    ]
    if not tickers:
        tickers = ["AAPL", "MSFT"]

    timeframe = st.sidebar.selectbox(
        "Time Window",
        options=list(YAHOO_TIMEFRAME_MAP.keys()),
        index=1,
        help="Analysis lookback period.",
    )

    kline_interval = st.sidebar.selectbox(
        "Candle Interval",
        options=YAHOO_ALL_INTERVALS,
        index=0,
        help="Candle interval for volume profile calculation.",
    )

    today = date.today()
    anchor_date = st.sidebar.date_input(
        "Anchor date (UTC)",
        value=today,
        max_value=today,
    )
    if anchor_date == today:
        anchor_end_ms = None
    else:
        anchor_end_ms = int(
            pd.Timestamp(anchor_date, tz="UTC").timestamp() * 1000 + 86_400_000 - 1
        )

    _end_ms = anchor_end_ms if anchor_end_ms is not None else int(time.time() * 1000)
    _start_ms = _end_ms - get_yahoo_timeframe_ms(timeframe)
    tick_max_trades = None
    tick_use_cache = False

else:
    # Binance specific
    timeframe = st.sidebar.selectbox(
        "Time Window",
        options=list(TIMEFRAME_MAP.keys()),
        index=2,
        help="Analysis lookback period.",
    )

    today = date.today()
    anchor_date = st.sidebar.date_input(
        "Anchor date (UTC)",
        value=today,
        max_value=today,
        help="Window ends at 23:59:59 UTC on this date.",
    )
    if anchor_date == today:
        anchor_end_ms = None
    else:
        anchor_end_ms = int(
            pd.Timestamp(anchor_date, tz="UTC").timestamp() * 1000 + 86_400_000 - 1
        )

    _end_ms = anchor_end_ms if anchor_end_ms is not None else int(time.time() * 1000)
    _start_ms = _end_ms - get_timeframe_ms(timeframe)

    if source == "kline":
        kline_interval = st.sidebar.selectbox(
            "K-line Interval",
            options=["1m", "5m", "15m", "1h"],
            index=0,
            key="vp_kline_interval_select",
            help="Candle interval for kline-based profile.",
        )
        tick_max_trades = None
        tick_use_cache = False
    else:
        kline_interval = "1h"

        _LIMIT_OPTIONS = [100_000, 200_000, 500_000, 1_000_000, 2_000_000, 5_000_000, 0]
        _LIMIT_LABELS = {0: "No limit"}
        tick_limit_val = st.sidebar.selectbox(
            "Tick trade limit",
            options=_LIMIT_OPTIONS,
            format_func=lambda x: _LIMIT_LABELS.get(x, f"{x:,}"),
            index=len(_LIMIT_OPTIONS) - 1,
            key="vp_tick_limit_select",
        )
        tick_max_trades = tick_limit_val

        tick_use_cache = st.sidebar.checkbox(
            "Cache tick data locally",
            value=True,
            help="Save fetched tick data to .cache/ so repeat queries "
            "on the same historical date load instantly.",
        )

        no_limit = (tick_max_trades == 0)
        if no_limit:
            est_sec = "? (depends on volume)"
        else:
            est_sec = f"~{tick_max_trades // 1000 / 15:.0f}s"
        st.sidebar.caption(
            f"≈ {tick_max_trades // 1000 if not no_limit else '?'} API calls, "
            f"{est_sec} (parallel, {TICK_PARALLEL_SLICES} slices)"
        )

        if timeframe in ("3d", "7d"):
            if no_limit and anchor_date == today:
                st.sidebar.warning(
                    "**No limit + live data** will re-fetch every 60s. "
                    "Pick a specific historical date to enable caching."
                )
            elif not no_limit:
                st.sidebar.info(
                    "For 3d/7d windows, **K-line** loads in seconds. "
                    "Use Tick for precision on shorter windows."
                )

        st.sidebar.divider()
        if st.sidebar.button(
            "Estimate trade count",
            help="Use 1m klines to estimate how many aggTrades exist.",
        ):
            with st.spinner("Estimating..."):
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

# ── Title ─────────────────────────────────────────────────────────

if source == "yahoo":
    title_symbols = " vs ".join(tickers[:4])
    if len(tickers) > 4:
        title_symbols += f" +{len(tickers) - 4} more"
    display_symbols = tickers
    y_label = "Price (USD)"
else:
    title_symbols = "BTCUSDT vs ETHUSDT"
    display_symbols = BINANCE_SYMBOLS
    y_label = "Price (USDT)"

st.title(f"Volume Profile: {title_symbols}")

if anchor_date == today:
    window_desc = f"last **{timeframe}** (from now)"
else:
    window_desc = f"**{timeframe}** ending **{anchor_date}**"
st.caption(
    f"Source: **{source.upper()}** · Window: {window_desc}"
    + (f" · Interval: **{kline_interval}**" if source != "tick" else "")
    + f" · Bins: **{num_bins}** · VA: **{int(va_pct*100)}%**"
)

st.divider()

# ── Data Loading ──────────────────────────────────────────────────


@st.cache_data(ttl=60, show_spinner=False)
def _load_binance(sym, src, tf, interval, tick_cap, anchor_ms, cache_enabled):
    return binance_load(sym, src, tf, interval,
                        tick_max_trades=tick_cap, anchor_end_ms=anchor_ms,
                        use_cache=cache_enabled)


@st.cache_data(ttl=60, show_spinner=False)
def _load_yahoo(sym, interval, tf, anchor_ms):
    return yahoo_load(sym, "yahoo", tf, interval, anchor_end_ms=anchor_ms)


results = {}
dataframes = {}
n_symbols = len(display_symbols)

if source == "yahoo":
    _load_msg = f"Loading {', '.join(display_symbols[:3])}... from Yahoo Finance"
    with st.spinner(_load_msg):
        for sym in display_symbols:
            try:
                df = _load_yahoo(sym, kline_interval, timeframe, anchor_end_ms)
                if df.empty:
                    st.warning(f"No data for {sym}")
                    continue
                dataframes[sym] = df
                results[sym] = calculate(df, source="kline",
                                         num_bins=num_bins, value_area_pct=va_pct)
            except Exception as e:
                st.error(f"Failed to load {sym}: {e}")
else:
    _load_msg = f"Loading {', '.join(display_symbols)} {source} data..."
    if source == "tick":
        if tick_max_trades == 0:
            _load_msg += " (no limit)"
        elif tick_max_trades >= 1_000_000:
            _load_msg += f" (up to {tick_max_trades:,} trades)"

    with st.spinner(_load_msg):
        with ThreadPoolExecutor(max_workers=len(display_symbols)) as _pool:
            _futs = {
                _pool.submit(
                    _load_binance, sym, source, timeframe, kline_interval,
                    tick_max_trades, anchor_end_ms, tick_use_cache,
                ): sym
                for sym in display_symbols
            }
            _loaded: dict = {}
            for _fut in as_completed(_futs):
                _sym = _futs[_fut]
                try:
                    _loaded[_sym] = _fut.result()
                except Exception as _exc:
                    _loaded[_sym] = _exc

        for sym in display_symbols:
            try:
                df_or_err = _loaded[sym]
                if isinstance(df_or_err, Exception):
                    raise df_or_err
                df = df_or_err
                if df.empty:
                    st.error(f"No {sym} data. Try a shorter window.")
                    continue
                dataframes[sym] = df
                calc_source = source
                results[sym] = calculate(df, source=calc_source,
                                         num_bins=num_bins, value_area_pct=va_pct)
            except Exception as e:
                st.error(f"Failed to load {sym}: {e}")

# ── Charts ────────────────────────────────────────────────────────

loaded_syms = [s for s in display_symbols if s in results and results[s] is not None]
n_loaded = len(loaded_syms)

if n_loaded == 0:
    st.error("No data loaded for any symbol.")
    st.stop()

cols = st.columns(min(n_loaded, 3))

for col, sym in zip(cols, loaded_syms):
    result = results[sym]
    df = dataframes[sym]

    with col:
        st.subheader(sym)

        # Metrics
        m1, m2, m3, m4 = st.columns(4)
        price_fmt = ".2f"
        m1.metric("POC", f"${result['poc_price']:{price_fmt}}")
        m2.metric("VAH", f"${result['vah_price']:{price_fmt}}")
        m3.metric("VAL", f"${result['val_price']:{price_fmt}}")
        m4.metric("Total Vol", f"{result['total_volume']:,.0f}")

        # Coverage info
        ts_col = "open_time" if source != "tick" else "timestamp"
        if ts_col in df.columns:
            actual_start = df[ts_col].min()
            actual_end = df[ts_col].max()
            row_count = len(df)
            st.caption(
                f"{actual_start.strftime('%m-%d %H:%M')} → "
                f"{actual_end.strftime('%m-%d %H:%M')} · "
                f"{row_count:,} rows"
            )

        # Color-coded volume profile chart
        if source == "yahoo":
            base_hex = COLORS["yahoo"]
        else:
            base_hex = COLORS.get(sym, "#888888")

        fig = build_vp_chart(result, base_hex, sym)
        st.plotly_chart(fig, use_container_width=True, key=f"vp_chart_{sym}")

        # Legend hint
        st.caption(
            f"■ POC ({base_hex}, full)  "
            f"■ Value Area ({base_hex}, medium)  "
            f"■ Outside VA ({base_hex}, faint)"
        )

# ── Comparison Summary ────────────────────────────────────────────

if n_loaded >= 2:
    st.divider()
    st.subheader("Comparison Summary")

    # Build comparison columns dynamically
    comp_syms = loaded_syms[:4]  # max 4 symbols in comparison

    comp_col1, comp_col2, comp_col3, comp_col4 = st.columns(4)

    with comp_col1:
        st.markdown("**POC (Point of Control)**")
        for sym in comp_syms:
            r = results[sym]
            st.write(f"{sym}: ${r['poc_price']:,.2f}")

    with comp_col2:
        st.markdown("**Value Area Width**")
        for sym in comp_syms:
            r = results[sym]
            va_w = r["vah_price"] - r["val_price"]
            pct = va_w / r["poc_price"] * 100 if r["poc_price"] else 0
            st.write(f"{sym}: ${va_w:,.2f} ({pct:.3f}%)")

    with comp_col3:
        st.markdown("**Total Volume**")
        for sym in comp_syms:
            r = results[sym]
            st.write(f"{sym}: {r['total_volume']:,.0f}")

    with comp_col4:
        st.markdown("**Rows**")
        for sym in comp_syms:
            df = dataframes.get(sym)
            if df is not None and not df.empty:
                n = len(df)
                st.write(f"{sym}: {n:,} rows")
            else:
                st.write(f"{sym}: N/A")
