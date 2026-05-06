"""Volume Profile Dashboard — BTCUSDT & ETHUSDT comparison with kline/tick toggle."""

import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.binance_loader import load_data, TIMEFRAME_MAP
from src.volume_profile import calculate

st.set_page_config(
    page_title="Volume Profile — BTC & ETH",
    page_icon="📊",
    layout="wide",
)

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

if source == "kline":
    kline_interval = st.sidebar.selectbox(
        "K-line Interval",
        options=["1m", "5m", "15m", "1h"],
        index=1,  # default 5m
        help="Candle interval for kline-based profile.",
    )
else:
    kline_interval = "1h"  # not used
    if timeframe in ("3d", "7d"):
        st.sidebar.warning(
            "Large tick data windows may be slow to fetch. "
            "Consider using a shorter window (≤24h)."
        )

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
st.caption(
    f"Source: **{source.upper()}** · Window: **{timeframe}**"
    + (f" · Interval: **{kline_interval}**" if source == "kline" else "")
    + f" · Bins: **{num_bins}** · VA: **{int(va_pct*100)}%**"
)

st.divider()


@st.cache_data(ttl=60, show_spinner=False)
def _load(symbol, src, tf, interval):
    return load_data(symbol, src, tf, interval)


def load_with_spinner(symbol):
    with st.spinner(f"Loading {symbol} {source} data..."):
        return _load(symbol, source, timeframe, kline_interval)


col1, col2 = st.columns(2)

results = {}
for col, sym in zip([col1, col2], SYMBOLS):
    with col:
        try:
            df = load_with_spinner(sym)
            if df.empty:
                st.error(f"No {sym} data returned from Binance. Try a shorter window.")
                results[sym] = None
                continue

            result = calculate(df, source=source, num_bins=num_bins, value_area_pct=va_pct)
            results[sym] = result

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

# ── Comparison Metrics Table ──────────────────────────────────────

if all(r is not None for r in results.values()):
    st.divider()
    st.subheader("Comparison Summary")

    r_btc = results["BTCUSDT"]
    r_eth = results["ETHUSDT"]

    comp_col1, comp_col2, comp_col3 = st.columns(3)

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
