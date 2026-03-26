"""
app.py — Social Media Product Sentiment Analysis Dashboard
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from pathlib import Path
import numpy as np

from utils.preprocess import apply_cleaning
from utils.sentiment import analyze_dataframe

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  PAGE CONFIG                                                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.set_page_config(
    page_title="SMA · Sentiment Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ────────────────────────────────────────────────────────
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

# ── Colour palette for charts ────────────────────────────────────────────────
SENTIMENT_COLORS = {"Positive": "#10B981", "Negative": "#EF4444", "Neutral": "#F59E0B"}
PLOTLY_TEMPLATE = "plotly_dark"
CHART_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"


def plotly_layout(**overrides):
    """Base Plotly layout that matches the dark theme."""
    base = dict(
        template=PLOTLY_TEMPLATE,
        plot_bgcolor=CHART_BG,
        paper_bgcolor=PAPER_BG,
        font=dict(family="Inter, sans-serif", color="#E0E0E0"),
        margin=dict(l=40, r=40, t=50, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
    )
    base.update(overrides)
    return base


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DATA LOADING & CACHING                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
@st.cache_data(show_spinner="🔄 Analyzing sentiment…")
def load_and_analyze():
    """Load CSV, clean text, run sentiment analysis — cached."""
    data_path = Path(__file__).parent / "data" / "tweets.csv"
    df = pd.read_csv(data_path, parse_dates=["date"])
    df = apply_cleaning(df)
    df = analyze_dataframe(df)
    return df


df = load_and_analyze()

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SIDEBAR FILTERS                                                           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    st.markdown("---")

    # Product filter
    all_products = sorted(df["product"].unique())
    selected_products = st.multiselect(
        "📱 Products",
        options=all_products,
        default=all_products,
        help="Select one or more products to analyze",
    )

    st.markdown("")

    # Date range
    min_date = df["date"].min().date()
    max_date = df["date"].max().date()
    date_range = st.date_input(
        "📅 Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    st.markdown("")

    # Sentiment filter
    sentiment_options = ["Positive", "Negative", "Neutral"]
    selected_sentiments = st.multiselect(
        "💬 Sentiment",
        options=sentiment_options,
        default=sentiment_options,
        help="Filter by sentiment category",
    )

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#9CA3AF; font-size:0.8rem;'>"
        "Built with ❤️ using Streamlit</p>",
        unsafe_allow_html=True,
    )

# ── Apply filters ────────────────────────────────────────────────────────────
filtered = df.copy()
if selected_products:
    filtered = filtered[filtered["product"].isin(selected_products)]
if selected_sentiments:
    filtered = filtered[filtered["sentiment_label"].isin(selected_sentiments)]
if len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    filtered = filtered[(filtered["date"] >= start) & (filtered["date"] <= end)]

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  HEADER                                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.markdown('<h1 class="main-header">📊 Social Media Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Real-time product sentiment insights from social media conversations</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  KPI CARDS                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
if filtered.empty:
    st.warning("⚠️ No data matches the current filters. Adjust the sidebar to see results.")
    st.stop()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

total_tweets = len(filtered)
avg_sentiment = filtered["vader_compound"].mean()

# Most positive product
prod_avg = filtered.groupby("product")["vader_compound"].mean()
most_positive = prod_avg.idxmax() if not prod_avg.empty else "—"
most_negative = prod_avg.idxmin() if not prod_avg.empty else "—"

with kpi1:
    st.metric("Total Tweets", f"{total_tweets:,}")
with kpi2:
    st.metric("Avg Sentiment", f"{avg_sentiment:+.3f}")
with kpi3:
    st.metric("Most Positive", most_positive)
with kpi4:
    st.metric("Most Negative", most_negative)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 1 — SENTIMENT DISTRIBUTION + BY PRODUCT                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
col_dist, col_prod = st.columns(2)

# ── Donut chart ──────────────────────────────────────────────────────────────
with col_dist:
    st.subheader("🍩 Sentiment Distribution")
    sent_counts = filtered["sentiment_label"].value_counts()
    fig_donut = go.Figure(
        go.Pie(
            labels=sent_counts.index,
            values=sent_counts.values,
            hole=0.55,
            marker=dict(colors=[SENTIMENT_COLORS.get(s, "#666") for s in sent_counts.index]),
            textinfo="label+percent",
            textfont=dict(size=13),
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
        )
    )
    fig_donut.update_layout(**plotly_layout(
        title=None,
        showlegend=False,
        height=400,
        annotations=[
            dict(text=f"<b>{total_tweets}</b><br>tweets", x=0.5, y=0.5, font_size=16,
                 showarrow=False, font_color="#E0E0E0")
        ],
    ))
    st.plotly_chart(fig_donut, use_container_width=True)

# ── Sentiment by product ────────────────────────────────────────────────────
with col_prod:
    st.subheader("📦 Avg Sentiment by Product")
    prod_df = (
        filtered.groupby("product")["vader_compound"]
        .mean()
        .reset_index()
        .rename(columns={"vader_compound": "avg_sentiment"})
        .sort_values("avg_sentiment", ascending=True)
    )
    colors = ["#10B981" if v >= 0 else "#EF4444" for v in prod_df["avg_sentiment"]]
    fig_bar = go.Figure(
        go.Bar(
            x=prod_df["avg_sentiment"],
            y=prod_df["product"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>Avg Sentiment: %{x:.3f}<extra></extra>",
        )
    )
    fig_bar.update_layout(**plotly_layout(
        title=None,
        height=400,
        xaxis_title="VADER Compound (avg)",
        yaxis_title=None,
        xaxis=dict(zeroline=True, zerolinecolor="#444", zerolinewidth=1),
    ))
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 2 — TREND LINE + VADER vs TEXTBLOB                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
col_trend, col_scatter = st.columns(2)

# ── Time-series trend ────────────────────────────────────────────────────────
with col_trend:
    st.subheader("📈 Sentiment Trend Over Time")
    daily = (
        filtered.set_index("date")
        .resample("D")["vader_compound"]
        .mean()
        .dropna()
        .reset_index()
    )
    fig_trend = go.Figure()
    fig_trend.add_trace(
        go.Scatter(
            x=daily["date"],
            y=daily["vader_compound"],
            mode="lines+markers",
            line=dict(color="#7C3AED", width=2.5, shape="spline"),
            marker=dict(size=5, color="#A78BFA"),
            fill="tozeroy",
            fillcolor="rgba(124,58,237,0.1)",
            hovertemplate="<b>%{x|%b %d}</b><br>Avg Sentiment: %{y:.3f}<extra></extra>",
        )
    )
    fig_trend.update_layout(**plotly_layout(
        title=None,
        height=400,
        xaxis_title="Date",
        yaxis_title="VADER Compound (daily avg)",
        xaxis=dict(showgrid=False),
        yaxis=dict(zeroline=True, zerolinecolor="#444"),
    ))
    st.plotly_chart(fig_trend, use_container_width=True)

# ── VADER vs TextBlob scatter ────────────────────────────────────────────────
with col_scatter:
    st.subheader("🔀 VADER vs TextBlob Comparison")
    fig_scatter = px.scatter(
        filtered,
        x="vader_compound",
        y="textblob_polarity",
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        opacity=0.6,
        hover_data={"product": True, "vader_compound": ":.3f", "textblob_polarity": ":.3f"},
        labels={
            "vader_compound": "VADER Compound",
            "textblob_polarity": "TextBlob Polarity",
            "sentiment_label": "Sentiment",
        },
    )
    fig_scatter.update_layout(**plotly_layout(
        title=None,
        height=400,
        xaxis=dict(zeroline=True, zerolinecolor="#444"),
        yaxis=dict(zeroline=True, zerolinecolor="#444"),
    ))
    fig_scatter.update_traces(marker=dict(size=7, line=dict(width=0.5, color="#333")))
    st.plotly_chart(fig_scatter, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 3 — WORD CLOUDS                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("☁️ Word Clouds")
wc_col1, wc_col2 = st.columns(2)


def _generate_wordcloud(text_series, colormap):
    """Create a WordCloud figure from a Series of texts."""
    combined = " ".join(text_series.dropna().tolist())
    if not combined.strip():
        return None
    wc = WordCloud(
        width=800,
        height=400,
        background_color=None,
        mode="RGBA",
        colormap=colormap,
        max_words=120,
        contour_width=0,
        prefer_horizontal=0.85,
    ).generate(combined)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_alpha(0)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


with wc_col1:
    st.markdown("**✅ Positive Tweets**")
    pos_texts = filtered.loc[filtered["sentiment_label"] == "Positive", "clean_text"]
    fig_wc_pos = _generate_wordcloud(pos_texts, "Greens")
    if fig_wc_pos:
        st.pyplot(fig_wc_pos)
    else:
        st.info("Not enough positive tweets for a word cloud.")

with wc_col2:
    st.markdown("**❌ Negative Tweets**")
    neg_texts = filtered.loc[filtered["sentiment_label"] == "Negative", "clean_text"]
    fig_wc_neg = _generate_wordcloud(neg_texts, "Reds")
    if fig_wc_neg:
        st.pyplot(fig_wc_neg)
    else:
        st.info("Not enough negative tweets for a word cloud.")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 4 — ADDITIONAL INSIGHTS                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
col_sub, col_engage = st.columns(2)

# ── Subjectivity distribution ────────────────────────────────────────────────
with col_sub:
    st.subheader("🎯 Subjectivity Distribution")
    fig_sub = px.histogram(
        filtered,
        x="textblob_subjectivity",
        nbins=30,
        color="sentiment_label",
        color_discrete_map=SENTIMENT_COLORS,
        labels={"textblob_subjectivity": "Subjectivity (0 = objective, 1 = subjective)"},
        barmode="overlay",
        opacity=0.7,
    )
    fig_sub.update_layout(**plotly_layout(title=None, height=380, xaxis_title="Subjectivity", yaxis_title="Count"))
    st.plotly_chart(fig_sub, use_container_width=True)

# ── Engagement vs Sentiment ─────────────────────────────────────────────────
with col_engage:
    st.subheader("💬 Engagement vs Sentiment")
    fig_eng = px.scatter(
        filtered,
        x="vader_compound",
        y="likes",
        size="retweets",
        color="product",
        opacity=0.6,
        hover_data={"product": True, "vader_compound": ":.3f", "likes": True, "retweets": True},
        labels={"vader_compound": "Sentiment (VADER)", "likes": "Likes", "retweets": "Retweets"},
        size_max=20,
    )
    fig_eng.update_layout(**plotly_layout(title=None, height=380))
    st.plotly_chart(fig_eng, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 5 — SENTIMENT HEATMAP BY PRODUCT × WEEK                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("🗓️ Weekly Sentiment Heatmap")

filtered_with_week = filtered.copy()
filtered_with_week["week"] = filtered_with_week["date"].dt.isocalendar().week.astype(int)
heatmap_data = (
    filtered_with_week.groupby(["product", "week"])["vader_compound"]
    .mean()
    .reset_index()
    .pivot(index="product", columns="week", values="vader_compound")
    .fillna(0)
)

fig_heat = go.Figure(
    go.Heatmap(
        z=heatmap_data.values,
        x=[f"W{w}" for w in heatmap_data.columns],
        y=heatmap_data.index,
        colorscale=[
            [0.0, "#EF4444"],
            [0.35, "#EF4444"],
            [0.5, "#F59E0B"],
            [0.65, "#10B981"],
            [1.0, "#10B981"],
        ],
        hovertemplate="<b>%{y}</b><br>%{x}<br>Avg Sentiment: %{z:.3f}<extra></extra>",
        colorbar=dict(title="Sentiment", tickfont=dict(color="#E0E0E0")),
    )
)
fig_heat.update_layout(**plotly_layout(title=None, height=320, xaxis_title="Week", yaxis_title=None))
st.plotly_chart(fig_heat, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DATA EXPLORER                                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
with st.expander("📋 **Data Explorer** — Browse raw data", expanded=False):
    display_cols = [
        "date", "product", "username", "text", "sentiment_label",
        "vader_compound", "textblob_polarity", "textblob_subjectivity",
        "likes", "retweets",
    ]
    st.dataframe(
        filtered[display_cols].sort_values("date", ascending=False),
        use_container_width=True,
        height=450,
        column_config={
            "date": st.column_config.DatetimeColumn("Date", format="MMM DD, YYYY HH:mm"),
            "vader_compound": st.column_config.NumberColumn("VADER", format="%.3f"),
            "textblob_polarity": st.column_config.NumberColumn("Polarity", format="%.3f"),
            "textblob_subjectivity": st.column_config.NumberColumn("Subjectivity", format="%.2f"),
            "likes": st.column_config.NumberColumn("❤️ Likes"),
            "retweets": st.column_config.NumberColumn("🔁 Retweets"),
            "sentiment_label": st.column_config.TextColumn("Sentiment"),
        },
    )

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#9CA3AF; font-size:0.8rem;'>"
    "📊 SMA Dashboard · Social Media Product Sentiment Analysis · Built with Streamlit, VADER & TextBlob"
    "</p>",
    unsafe_allow_html=True,
)
