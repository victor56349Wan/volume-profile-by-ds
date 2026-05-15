"""Volume Profile Dashboard — BTCUSDT/ETHUSDT + US Stocks."""

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import json
import time

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import plotly.graph_objects as go
import plotly.io as pio

from src.binance_loader import (
    TICK_PARALLEL_SLICES,
    estimate_tick_count,
    get_timeframe_ms,
    load_data,
    TIMEFRAME_MAP,
)
from src.yahoo_loader import (
    YAHOO_DAILY_INTERVALS,
    YAHOO_INTRADAY_INTERVALS,
    YAHOO_TIMEFRAME_MAP,
    get_yahoo_timeframe_ms,
    load_data as load_yahoo_data,
)
from src.volume_profile import calculate

st.set_page_config(
    page_title="Volume Profile",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
[data-testid="stMetricValue"] { font-size: 1.1rem; }
[data-testid="stMetricLabel"] { font-size: 0.75rem; }
</style>
""", unsafe_allow_html=True)

COLOR_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def build_chart_figure(chart_df, result, base_hex, yaxis_title, vp_position, show_volume_bars, vp_opacity=1.0):
    n_candles = len(chart_df)
    x_indices = np.arange(n_candles)
    x_labels = chart_df["open_time"].dt.strftime("%m-%d %H:%M").values

    tick_step = max(1, n_candles // 10)
    tick_indices = x_indices[::tick_step]
    tick_texts = x_labels[::tick_step]

    candle_up = np.where(
        chart_df["Close"].values >= chart_df["Open"].values, "#26a69a", "#ef5350"
    )

    _dt_fmt = chart_df["open_time"].dt.strftime("%Y-%m-%d %H:%M").values

    # Hover text: row 1 = O/H/L/C, row 2 = Volume
    _cs_hover = [
        (
            f"<b>{dt}</b><br>"
            f"<span style='color:#888'>O</span> {o:,.2f}  "
            f"<span style='color:#888'>H</span> {h:,.2f}  "
            f"<span style='color:#888'>L</span> {l:,.2f}  "
            f"<span style='color:#888'>C</span> {c:,.2f}<br>"
            f"<span style='color:#888'>Vol</span> {v:,.0f}"
        )
        for dt, o, h, l, c, v in zip(
            _dt_fmt,
            chart_df["Open"].values,
            chart_df["High"].values,
            chart_df["Low"].values,
            chart_df["Close"].values,
            chart_df["Volume"].values,
        )
    ]

    fig = go.Figure()

    fig.add_trace(
        go.Candlestick(
            x=x_indices,
            open=chart_df["Open"],
            high=chart_df["High"],
            low=chart_df["Low"],
            close=chart_df["Close"],
            name="Price",
            xaxis="x",
            yaxis="y",
            increasing_line_color="#26a69a",
            decreasing_line_color="#ef5350",
            showlegend=False,
            text=_cs_hover,
            hoverinfo="text",
            hoverlabel=dict(
                bgcolor="rgba(20,20,30,0.92)",
                bordercolor="rgba(128,128,128,0.3)",
                font=dict(color="#ddd", size=12, family="monospace"),
                align="left",
            ),
        )
    )

    if show_volume_bars:
        fig.add_trace(
            go.Bar(
                x=x_indices,
                y=chart_df["Volume"],
                marker_color=candle_up,
                marker_opacity=0.5,
                name="Volume",
                xaxis="x",
                yaxis="y2",
                showlegend=False,
                customdata=_dt_fmt,
                hovertemplate="%{customdata}<br>Vol: %{y:,.0f}<extra></extra>",
            )
        )

    if vp_position != "off" and result is not None:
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

        poc_color = hex_to_rgba(base_hex, min(1.0, 0.90 * vp_opacity))
        va_color = hex_to_rgba(base_hex, min(1.0, 0.45 * vp_opacity))
        outside_color = hex_to_rgba(base_hex, min(1.0, 0.20 * vp_opacity))

        bar_colors = np.array([outside_color] * num_bins_actual, dtype=object)
        if val_bin <= vah_bin:
            va_mask = np.zeros(num_bins_actual, dtype=bool)
            va_mask[val_bin : vah_bin + 1] = True
            bar_colors[va_mask] = va_color
        bar_colors[poc_index] = poc_color

        vp_x = -profile.astype(float) if vp_position == "right" else profile.astype(float)

        fig.add_trace(
            go.Bar(
                x=vp_x,
                y=bin_centers,
                orientation="h",
                marker_color=bar_colors,
                marker_opacity=1.0,
                name="Volume Profile",
                xaxis="x2",
                yaxis="y",
                showlegend=False,
                hovertemplate="Price: %{y:,.2f}<br>Vol: %{customdata:,.0f}<extra></extra>",
                customdata=profile,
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

    main_y_domain = [0.30, 1.0] if show_volume_bars else [0.0, 1.0]

    # Crosshair spike style — x snaps to candle, y follows cursor
    x_spike = dict(
        showspikes=True, spikemode="across", spikesnap="data",
        spikecolor="rgba(180,180,180,0.55)", spikethickness=1.5, spikedash="solid",
    )
    y_spike = dict(
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikecolor="rgba(180,180,180,0.55)", spikethickness=1.5, spikedash="solid",
    )

    axis_config = dict(
        xaxis=dict(
            domain=[0.0, 1.0],
            anchor="y",
            rangeslider_visible=False,
            showgrid=True,
            gridcolor="rgba(128,128,128,0.15)",
            title="",
            tickvals=tick_indices.tolist(),
            ticktext=tick_texts.tolist(),
            **x_spike,
        ),
        yaxis=dict(
            domain=main_y_domain,
            anchor="x",
            title=yaxis_title,
            showgrid=True,
            gridcolor="rgba(128,128,128,0.15)",
            side="right",
            **y_spike,
        ),
    )

    if vp_position != "off" and result is not None:
        max_p = float(result["volume_profile"].max())
        if max_p <= 0:
            max_p = 1.0
        vp_range_max = max_p * 4.0
        vp_x_range = [-vp_range_max, 0.0] if vp_position == "right" else [0.0, vp_range_max]

        axis_config["xaxis2"] = dict(
            domain=[0.0, 1.0],
            overlaying="x",
            anchor="y",
            range=vp_x_range,
            showgrid=False,
            zeroline=False,
            showticklabels=False,
            title="",
        )

    if show_volume_bars:
        axis_config["yaxis2"] = dict(
            domain=[0.0, 0.27],
            anchor="x",
            title="",
            showgrid=False,
            showticklabels=False,
        )

    fig.update_layout(axis_config)
    fig.update_layout(
        height=600,
        margin=dict(l=10, r=10, t=10, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
        bargap=0,
        xaxis_rangeslider_visible=False,
    )

    return fig


def render_interactive_chart(fig, chart_df, height=620, key="chart"):
    """Render chart with fixed corner info panel, crosshair, arrow-key nav."""
    # Prepare per-candle data for JS
    _dt = chart_df["open_time"].dt.strftime("%Y-%m-%d %H:%M")
    candles = []
    for i in range(len(chart_df)):
        candles.append({
            "dt": _dt.iloc[i],
            "o": round(float(chart_df["Open"].iloc[i]), 2),
            "h": round(float(chart_df["High"].iloc[i]), 2),
            "l": round(float(chart_df["Low"].iloc[i]), 2),
            "c": round(float(chart_df["Close"].iloc[i]), 2),
            "v": int(chart_df["Volume"].iloc[i]),
        })

    html = (r"""
    <!DOCTYPE html>
    <html>
    <head>
    <script src="https://cdn.plot.ly/plotly-2.32.0.min.js"></script>
    <style>
    #chart-wrap-""" + key + r""" {
        position: relative; width: 100%; height: """ + str(height) + r"""px;
    }
    #chart-""" + key + r""" {
        width: 100%; height: 100%;
    }
    #info-panel-""" + key + r""" {
        position: absolute; top: 14px; left: 14px; display: none;
        background: rgba(20,20,30,0.90); color: #ddd;
        font-family: 'Courier New', monospace; font-size: 13px;
        padding: 8px 14px; border-radius: 6px;
        border: 1px solid rgba(128,128,128,0.3);
        z-index: 10; pointer-events: none; line-height: 1.55;
        min-width: 230px;
    }
    #info-panel-""" + key + r""" .label { color: #999; }
    #info-panel-""" + key + r""" .dt   { font-size: 14px; font-weight: bold; color: #fff; }
    </style>
    </head>
    <body style="margin:0;padding:0;background:transparent;outline:none;" tabindex="0">
    <div id="chart-wrap-""" + key + r"""">
        <div id="chart-""" + key + r""""></div>
        <div id="info-panel-""" + key + r"""">
            <div class="dt"></div>
            <div class="ohlc"></div>
            <div class="vol"></div>
        </div>
    </div>
    <script>
    (function() {
        var figData = __FIG_JSON__;
        var candles = __CANDLES_JSON__;
        var currentIdx = -1;

        Plotly.newPlot('chart-""" + key + r"""', figData.data, figData.layout, {
            responsive: true,
            displayModeBar: false,
        });

        var plotEl = document.getElementById('chart-""" + key + r"""');
        var panel = document.getElementById('info-panel-""" + key + r"""');
        var chartWrap = document.getElementById('chart-wrap-""" + key + r"""');

        function fmt(n, dec) {
            return n.toLocaleString('en-US', {minimumFractionDigits: dec, maximumFractionDigits: dec});
        }
        function fmtVol(n) {
            if (n >= 1e9) return (n/1e9).toFixed(2) + 'B';
            if (n >= 1e6) return (n/1e6).toFixed(2) + 'M';
            if (n >= 1e3) return (n/1e3).toFixed(1) + 'K';
            return n.toLocaleString('en-US');
        }

        function updatePanel(idx) {
            if (idx < 0 || idx >= candles.length) {
                panel.style.display = 'none';
                return;
            }
            var c = candles[idx];
            currentIdx = idx;
            panel.querySelector('.dt').textContent = c.dt;
            panel.querySelector('.ohlc').innerHTML =
                '<span class="label">O</span> ' + fmt(c.o, 2) + '  ' +
                '<span class="label">H</span> ' + fmt(c.h, 2) + '  ' +
                '<span class="label">L</span> ' + fmt(c.l, 2) + '  ' +
                '<span class="label">C</span> ' + fmt(c.c, 2);
            panel.querySelector('.vol').innerHTML =
                '<span class="label">Vol</span> ' + fmtVol(c.v);
            panel.style.display = 'block';
        }

        function moveTo(idx) {
            if (idx < 0 || idx >= candles.length) return;
            updatePanel(idx);
            Plotly.Fx.hover('chart-""" + key + r"""', [
                {curveNumber: 0, pointNumber: idx}
            ]);
        }

        // Click anywhere on chart to focus for keyboard events
        chartWrap.addEventListener('click', function() {
            document.body.focus();
        });

        // Hover on candlestick or volume bars -> update panel
        plotEl.on('plotly_hover', function(evt) {
            if (evt.points && evt.points.length > 0) {
                var p = evt.points[0];
                // Only for traces with x = candle indices (not VP horizontal bars)
                if (p.curveNumber === 0 || (p.data && p.data.orientation !== 'h')) {
                    updatePanel(p.pointNumber);
                }
            }
        });

        // Mousemove: follow vertical crosshair, update panel for nearest candle
        var lastMoveIdx = -1;
        chartWrap.addEventListener('mousemove', function(e) {
            var svg = plotEl.querySelector('.main-svg');
            if (!svg) return;
            var rect = svg.getBoundingClientRect();
            var xPx = e.clientX - rect.left;
            if (xPx < 0 || xPx > rect.width) return;
            var xRange = plotEl._fullLayout.xaxis.range;
            var xVal = xRange[0] + (xPx / rect.width) * (xRange[1] - xRange[0]);
            var idx = Math.round(xVal);
            if (idx >= 0 && idx < candles.length && idx !== lastMoveIdx) {
                lastMoveIdx = idx;
                updatePanel(idx);
            }
        });

        // Arrow-key navigation
        window.addEventListener('keydown', function(e) {
            if (e.key === 'ArrowLeft' && currentIdx > 0) {
                e.preventDefault();
                moveTo(currentIdx - 1);
            } else if (e.key === 'ArrowRight' && currentIdx < candles.length - 1) {
                e.preventDefault();
                moveTo(currentIdx + 1);
            }
        });

        // Auto-show last candle on load
        setTimeout(function() { moveTo(candles.length - 1); }, 600);
    })();
    </script>
    </body>
    </html>
    """).replace("__FIG_JSON__", pio.to_json(fig)).replace("__CANDLES_JSON__", json.dumps(candles))

    components.html(html, height=height + 24, scrolling=False)


# ── Sidebar Controls ──────────────────────────────────────────────

st.sidebar.title("Controls")

source = st.sidebar.radio(
    "Data Source",
    options=["kline", "tick", "yahoo"],
    format_func=lambda x: {
        "kline": "Binance K-line (OHLCV)",
        "tick": "Binance Tick (aggTrades)",
        "yahoo": "Yahoo Finance (OHLCV)",
    }.get(x, x),
    help="Select data source: Binance K-line, Binance Tick (aggTrades), or Yahoo Finance (US stocks).",
)

# ── Price Bins & Value Area (fixed position to prevent duplication on source switch) ──
num_bins = st.sidebar.slider(
    "Price Bins",
    min_value=30,
    max_value=200,
    value=100,
    step=10,
    key="vp_price_bins",
    help="Number of equal-width price buckets.",
)

va_pct = st.sidebar.slider(
    "Value Area %",
    min_value=50,
    max_value=90,
    value=70,
    step=5,
    key="vp_value_area_pct",
    help="Percentage of total volume considered the 'value area'.",
) / 100.0

# ── Dynamic symbols & colors ──
if source == "yahoo":
    ticker_input = st.sidebar.text_input(
        "Stock Tickers",
        value="AAPL, MSFT",
        key="yahoo_tickers",
        help="Enter 1-2 US stock tickers, comma-separated (e.g., AAPL, MSFT).",
    )
    SYMBOLS = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
    if not SYMBOLS:
        SYMBOLS = ["AAPL"]
    COLORS = {sym: COLOR_PALETTE[i % len(COLOR_PALETTE)] for i, sym in enumerate(SYMBOLS)}
else:
    ticker_input = st.sidebar.text_input(
        "Crypto Tickers",
        value="BTCUSDT",
        key="crypto_tickers",
        help="Enter 1-2 Binance tickers, comma-separated (e.g., BTCUSDT, ETHUSDT).",
    )
    SYMBOLS = [t.strip().upper() for t in ticker_input.split(",") if t.strip()]
    if not SYMBOLS:
        SYMBOLS = ["BTCUSDT"]
    default_colors = {"BTCUSDT": "#F7931A", "ETHUSDT": "#627EEA"}
    COLORS = {}
    for sym in SYMBOLS:
        COLORS[sym] = default_colors.get(sym, COLOR_PALETTE[len(COLORS) % len(COLOR_PALETTE)])

# ── Timeframe (source-dependent) ──
if source == "yahoo":
    tf_options = list(YAHOO_TIMEFRAME_MAP.keys())
else:
    tf_options = list(TIMEFRAME_MAP.keys())

# Find index for default "24h" or "1d"
default_tf = "24h" if source != "yahoo" else "1d"
default_tf_idx = tf_options.index(default_tf) if default_tf in tf_options else len(tf_options) // 2

timeframe = st.sidebar.selectbox(
    "Time Window",
    options=tf_options,
    index=default_tf_idx,
    help="Analysis lookback period.",
)

# ── Date anchor ──
today = date.today()
_date_tz = "US/Eastern" if source == "yahoo" else "UTC"
_date_tz_label = "ET" if source == "yahoo" else "UTC"
anchor_date = st.sidebar.date_input(
    f"Anchor date ({_date_tz_label})",
    value=today,
    max_value=today,
    help=f"Window ends at midnight {_date_tz_label} on the **next** day after this date. "
    "Choose today for live / relative-to-now data. "
    f"For US stocks this gives the trading day of the selected date ({_date_tz_label}).",
)
# Exclusive end: midnight following the anchor date (in source timezone)
anchor_tz = pd.Timestamp(anchor_date, tz=_date_tz)
_end_ms = int((anchor_tz + pd.Timedelta(days=1)).timestamp() * 1000)

if anchor_date == today and source != "yahoo":
    # Binance: use "now" for live data (crypto trades 24/7)
    _end_ms = int(time.time() * 1000)
# For Yahoo: always use exclusive midnight end so the window maps
# to the anchor date's trading day consistently, regardless of time of day.
if source == "yahoo":
    _start_ms = _end_ms - get_yahoo_timeframe_ms(timeframe)
    anchor_end_ms = _end_ms  # fixed per-date value
elif anchor_date == today:
    _start_ms = _end_ms - get_timeframe_ms(timeframe)
    anchor_end_ms = None  # live — cache key stays stable
else:
    _start_ms = _end_ms - get_timeframe_ms(timeframe)
    anchor_end_ms = _end_ms  # fixed per-date value

# ── Source-specific controls ──
if source == "kline":
    kline_interval = st.sidebar.selectbox(
        "K-line Interval",
        options=["1s", "1m", "5m", "15m", "1h"],
        index=1,  # default 1m
        key="kline_interval_select",
        help="Candle interval for kline-based profile.",
    )
    tick_max_trades = None
    tick_use_cache = False

elif source == "tick":
    kline_interval = st.sidebar.selectbox(
        "Chart K-line Interval",
        options=["1s", "1m", "5m", "15m", "1h"],
        index=1,
        key="tick_chart_kline_interval",
        help="Candle interval for the candlestick chart (VP uses tick data).",
    )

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

else:  # yahoo
    yahoo_interval_options = YAHOO_INTRADAY_INTERVALS + YAHOO_DAILY_INTERVALS
    kline_interval = st.sidebar.selectbox(
        "K-line Interval",
        options=yahoo_interval_options,
        index=2,  # default 5m
        key="yahoo_interval_select",
        help="Candle interval. Intraday (1m-1h): ~7d (1m) to ~60d (5m+) history. "
        "Daily+ (1d, 1wk): up to years of history.",
    )
    tick_max_trades = None
    tick_use_cache = False

    if kline_interval in ("1m", "2m") and timeframe in ("3d", "5d"):
        st.sidebar.warning(
            f"**{kline_interval}** interval only provides ~7 days of data. "
            "For best results, use a shorter window or a coarser interval."
        )

    st.sidebar.caption(
        "US stocks trade 9:30 AM–4:00 PM ET, Mon–Fri. "
        "No data outside market hours or on holidays."
    )

st.sidebar.divider()
st.sidebar.subheader("Display")

vp_position = st.sidebar.radio(
    "Volume Profile Position",
    options=["right", "left", "off"],
    index=0,
    format_func=lambda x: {
        "right": "Right side (overlay)",
        "left": "Left side (overlay)",
        "off": "Hidden",
    }[x],
    help="Show the volume profile on the left or right of the candles, or hide it.",
)

show_volume_bars = st.sidebar.checkbox(
    "Show volume bars below candles",
    value=True,
    help="Display per-candle volume as colored bars beneath the chart.",
)

vp_opacity = st.sidebar.slider(
    "VP Color Intensity",
    min_value=0.3,
    max_value=1.5,
    value=1.0,
    step=0.1,
    key="vp_opacity",
    help="Scale the volume profile color opacity. "
    "1.0 = default, <1.0 = more transparent, >1.0 = more saturated.",
)

# ── Data Loading ──────────────────────────────────────────────────

if source == "yahoo":
    symbols_display = " vs ".join(SYMBOLS)
    st.title(f"Volume Profile: {symbols_display}")
else:
    st.title("Volume Profile: BTCUSDT vs ETHUSDT")

if source != "yahoo" and anchor_date == today:
    window_desc = f"last **{timeframe}** (from now)"
elif source == "yahoo" and anchor_date == today:
    window_desc = f"**{timeframe}** (trading day **{anchor_date}**, may be in-progress)"
else:
    window_desc = f"**{timeframe}** ending **{anchor_date}**"
st.caption(
    f"Source: **{source.upper()}** · Window: {window_desc}"
    + (
        f" · Chart Interval: **{kline_interval}**"
        if source == "tick"
        else (f" · Interval: **{kline_interval}**" if source in ("kline", "yahoo") else "")
    )
    + f" · Bins: **{num_bins}** · VA: **{int(va_pct*100)}%**"
)

st.divider()


@st.cache_data(ttl=60, show_spinner=False)
def _load(symbol, src, tf, interval, tick_cap, anchor_ms, cache_enabled):
    if src == "yahoo":
        return load_yahoo_data(symbol, src, tf, interval,
                               anchor_end_ms=anchor_ms)
    return load_data(symbol, src, tf, interval,
                     tick_max_trades=tick_cap, anchor_end_ms=anchor_ms,
                     use_cache=cache_enabled)


# Dynamic column layout (1 or 2 symbols)
if len(SYMBOLS) == 2:
    cols = st.columns(2)
elif len(SYMBOLS) == 1:
    cols = [st.container()]
else:
    cols = st.columns(len(SYMBOLS))

results = {}
dataframes = {}

# Loading message
if source == "yahoo":
    _load_msg = f"Loading {', '.join(SYMBOLS)} from Yahoo Finance..."
elif source == "tick":
    _load_msg = f"Loading BTCUSDT & ETHUSDT tick data..."
    if tick_max_trades == 0:
        _load_msg += " (no limit)"
    elif tick_max_trades >= 1_000_000:
        _load_msg += f" (up to {tick_max_trades:,} trades)"
    elif tick_max_trades >= 500_000:
        _load_msg += f" (up to {tick_max_trades:,} trades)"
else:
    _load_msg = f"Loading BTCUSDT & ETHUSDT kline data..."

with st.spinner(_load_msg):
    if source == "yahoo":
        # Sequential loading — yfinance is not thread-safe
        _loaded: dict = {}
        for i, sym in enumerate(SYMBOLS):
            try:
                _loaded[sym] = _load(sym, source, timeframe, kline_interval,
                                     tick_max_trades, anchor_end_ms, tick_use_cache)
            except Exception as _exc:
                _loaded[sym] = _exc
            if i < len(SYMBOLS) - 1:
                time.sleep(1.0)  # rate-limit between calls
    else:
        with ThreadPoolExecutor(max_workers=2) as _pool:
            _futs = {
                _pool.submit(
                    _load, sym, source, timeframe, kline_interval,
                    tick_max_trades, anchor_end_ms, tick_use_cache,
                ): sym
                for sym in SYMBOLS
            }
            _loaded = {}
            for _fut in as_completed(_futs):
                _sym = _futs[_fut]
                try:
                    _loaded[_sym] = _fut.result()
                except Exception as _exc:
                    _loaded[_sym] = _exc

for col, sym in zip(cols, SYMBOLS):
    with col:
        try:
            df_or_err = _loaded[sym]
            if isinstance(df_or_err, Exception):
                raise df_or_err
            df = df_or_err
            if df.empty:
                if source == "yahoo":
                    dow = anchor_date.strftime("%A")
                    if dow in ("Saturday", "Sunday"):
                        st.error(
                            f"No {sym} data — {dow} (market closed). "
                            "Pick a weekday anchor date."
                        )
                    else:
                        st.error(
                            f"No {sym} data returned. "
                            "Check the ticker symbol or try a shorter window."
                        )
                elif source == "tick":
                    st.warning(
                        f"No {sym} tick data returned from Binance. "
                        "The chart can still render if kline data is available."
                    )
                    dataframes[sym] = df
                    results[sym] = None
                    continue
                else:
                    st.error(f"No {sym} data returned from Binance. Try a shorter window.")
                results[sym] = None
                continue

            dataframes[sym] = df
            result = calculate(df, source=source if source != "yahoo" else "kline",
                               num_bins=num_bins, value_area_pct=va_pct)
            results[sym] = result

            # Data coverage display
            ts_col = "open_time" if source in ("kline", "yahoo") else "timestamp"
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
                        "↳ Increase 'Tick trade limit' or switch to K-line for complete coverage."
                    )
                else:
                    st.caption(
                        f"Complete · {row_count:,} / {cap_str} trades · "
                        f"{actual_start.strftime('%m-%d %H:%M')} → "
                        f"{actual_end.strftime('%m-%d %H:%M')}"
                    )
            elif source == "yahoo":
                trading_hours = (actual_end - actual_start).total_seconds() / 3600
                scaled = bool(df.attrs.get("volume_scaled", False))
                ref_vol = df.attrs.get("daily_reference_vol")
                vol_msg = ""
                if scaled and ref_vol is not None:
                    vol_msg = (
                        f" · Volume scaled to daily reference "
                        f"({ref_vol:,.0f})"
                    )
                elif ref_vol is not None:
                    vol_msg = f" · Vol matches 1d reference ({ref_vol:,.0f})"
                st.caption(
                    f"Full window · {row_count:,} candles · "
                    f"{actual_start.strftime('%m-%d %H:%M')} → "
                    f"{actual_end.strftime('%m-%d %H:%M')}"
                    f" ({trading_hours:.1f}h, market-hours only)"
                    + vol_msg
                )
            else:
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

# ── Auto price format based on magnitude ──
def _price_fmt(poc_price):
    if poc_price >= 1000:
        return ".1f"
    elif poc_price >= 1:
        return ".2f"
    elif poc_price >= 0.1:
        return ".4f"
    else:
        return ".6f"

# ── Charts ────────────────────────────────────────────────────────

valid_results = {sym: r for sym, r in results.items() if r is not None}

for col, sym in zip(cols, SYMBOLS):
    with col:
        profile_df = dataframes.get(sym)
        if profile_df is None:
            st.error(f"No {sym} data returned. Try a shorter window.")
            continue

        if source == "tick":
            try:
                chart_df = _load(sym, "kline", timeframe, kline_interval, None, anchor_end_ms, False)
            except Exception as _exc:
                st.error(f"Failed to load chart kline for {sym}: {_exc}")
                continue
        else:
            chart_df = profile_df

        if chart_df.empty:
            st.error(f"No chart data returned for {sym}. Try a shorter window.")
            continue

        result = results.get(sym)
        st.subheader(sym)

        if result is not None:
            m1, m2, m3, m4, m5 = st.columns(5)
            price_fmt = _price_fmt(result["poc_price"])
            m1.metric("POC", f"${result['poc_price']:{price_fmt}}")
            m2.metric("VAH", f"${result['vah_price']:{price_fmt}}")
            m3.metric("VAL", f"${result['val_price']:{price_fmt}}")
            va_width = result["vah_price"] - result["val_price"]
            m4.metric("VA Width", f"${va_width:{price_fmt}}")
            m5.metric("Total Vol", f"{result['total_volume']:,.0f}")
        else:
            st.info("No volume profile data available. Showing chart only.")

        yaxis_title = "Price (USD)" if source == "yahoo" else "Price (USDT)"
        base_hex = COLORS.get(sym, "#5DADE2" if source == "yahoo" else "#888888")
        fig = build_chart_figure(
            chart_df,
            result,
            base_hex,
            yaxis_title,
            vp_position,
            show_volume_bars,
            vp_opacity=vp_opacity,
        )

        render_interactive_chart(fig, chart_df, key=f"chart_{sym}")

        if result is not None and vp_position != "off":
            st.caption(
                f"Volume Profile colors: ■ POC ({base_hex}, full)  "
                f"■ Value Area ({base_hex}, medium)  "
                f"■ Outside VA ({base_hex}, faint)"
            )

# ── Cross-source comparison (Binance only) ──

kline_profiles: dict = {}
if source == "tick":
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
elif source == "kline":
    kline_profiles = {sym: valid_results.get(sym) for sym in SYMBOLS}

# ── Comparison Summary ──────────────────────────────────────────

tick_profiles = valid_results if source == "tick" else None

if valid_results:
    st.divider()
    st.subheader("Comparison Summary")

    # ── Cross-source POC/VAH/VAL table (tick vs kline) ──
    if tick_profiles is not None:
        st.markdown("**Tick vs K-line — POC / VAH / VAL**")
        for sym in SYMBOLS:
            tp = tick_profiles.get(sym)
            kp = kline_profiles.get(sym)
            if tp is None or kp is None:
                st.write(f"**{sym}**: N/A")
                continue
            price_fmt = _price_fmt(tp["poc_price"])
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
        # POC/VAH/VAL text summary
        st.markdown("**POC / VAH / VAL**")
        for sym, r in valid_results.items():
            if r is None:
                continue
            price_fmt = _price_fmt(r["poc_price"])
            st.write(
                f"{sym}: POC ${r['poc_price']:{price_fmt}}  |  "
                f"VAH ${r['vah_price']:{price_fmt}}  |  "
                f"VAL ${r['val_price']:{price_fmt}}"
            )

    # ── Metrics row ──
    comp_col1, comp_col2, comp_col3, comp_col4 = st.columns(4)

    with comp_col1:
        st.markdown("**POC (Point of Control)**")
        for sym, r in valid_results.items():
            if r is not None:
                price_fmt = _price_fmt(r["poc_price"])
                st.write(f"{sym}: ${r['poc_price']:{price_fmt}}")

    with comp_col2:
        st.markdown("**Value Area Width**")
        for sym, r in valid_results.items():
            if r is not None:
                va_w = r["vah_price"] - r["val_price"]
                price_fmt = _price_fmt(r["poc_price"])
                st.write(f"{sym}: ${va_w:{price_fmt}} ({va_w/r['poc_price']*100:.3f}%)")

    with comp_col3:
        st.markdown("**Total Volume**")
        for sym, r in valid_results.items():
            if r is not None:
                st.write(f"{sym}: {r['total_volume']:,.0f}")

    with comp_col4:
        st.markdown("**Rows / Cap**")
        for sym, df in dataframes.items():
            if df is not None and not df.empty:
                n = len(df)
                if source == "tick":
                    cap_str = "∞" if tick_max_trades == 0 else f"{tick_max_trades:,}"
                    st.write(f"{sym}: {n:,} / {cap_str}")
                else:
                    st.write(f"{sym}: {n:,} candles")
            else:
                st.write(f"{sym}: N/A")
