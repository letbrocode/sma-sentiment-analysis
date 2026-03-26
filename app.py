"""
app.py — 🍎 Apple Product Sentiment Analysis Dashboard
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
    page_title="🍎 Apple Sentiment Dashboard",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject custom CSS ────────────────────────────────────────────────────────
css_path = Path(__file__).parent / "assets" / "style.css"
if css_path.exists():
    st.markdown(f"<style>{css_path.read_text()}</style>", unsafe_allow_html=True)

# ── Colour palette ───────────────────────────────────────────────────────────
SENTIMENT_COLORS = {"Positive": "#10B981", "Negative": "#EF4444", "Neutral": "#F59E0B"}

PRODUCT_COLORS = {
    "iPhone": "#3B82F6",
    "iPad": "#8B5CF6",
    "Mac": "#EC4899",
    "iPod": "#14B8A6",
    "Apple Watch": "#F97316",
    "Services": "#06B6D4",
    "Accessories": "#84CC16",
    "Apple (General)": "#6366F1",
}

PLOTLY_TEMPLATE = "plotly_dark"
CHART_BG = "rgba(0,0,0,0)"
PAPER_BG = "rgba(0,0,0,0)"


def plotly_layout(**overrides):
    """Base Plotly layout matching dark theme."""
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
# ║  DATA LOADING                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
@st.cache_data(show_spinner="🔄 Analyzing Apple tweet sentiment…")
def load_and_analyze():
    """Load processed CSV, clean text, run sentiment analysis — cached."""
    data_path = Path(__file__).parent / "data" / "processed_tweets.csv"
    if not data_path.exists():
        st.error("⚠️ Could not find `data/processed_tweets.csv`. Run `python prepare_data.py` first.")
        st.stop()
    df = pd.read_csv(data_path, parse_dates=["date"])
    df = apply_cleaning(df)
    df = analyze_dataframe(df)
    return df


df = load_and_analyze()

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  SIDEBAR                                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
with st.sidebar:
    st.markdown("## 🍎 Filters")
    st.markdown("---")

    # Product filter
    all_products = sorted(df["product"].unique())
    selected_products = st.multiselect(
        "📱 Apple Products",
        options=all_products,
        default=all_products,
        help="Select product categories",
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
    )

    st.markdown("---")

    # Analysis mode
    analysis_engine = st.radio(
        "🔬 Sentiment Engine",
        options=["VADER (NLP)", "Ground Truth (Kaggle)"],
        index=0,
        help="Choose which labels to use for charts",
    )
    use_vader = analysis_engine == "VADER (NLP)"
    label_col = "sentiment_label" if use_vader else "sentiment_ground_truth"

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#9CA3AF; font-size:0.78rem;'>"
        "Built with ❤️ using Streamlit<br>Data: Kaggle Apple Tweets</p>",
        unsafe_allow_html=True,
    )

# ── Apply filters ────────────────────────────────────────────────────────────
filtered = df.copy()
if selected_products:
    filtered = filtered[filtered["product"].isin(selected_products)]
if selected_sentiments:
    filtered = filtered[filtered[label_col].isin(selected_sentiments)]
if len(date_range) == 2:
    start, end = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    filtered = filtered[(filtered["date"] >= start) & (filtered["date"] <= end)]

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  HEADER                                                                    ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.markdown('<h1 class="main-header">🍎 Apple Product Sentiment Analysis</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="sub-header">Twitter sentiment insights across the Apple ecosystem — iPhone · iPad · Mac · Watch · Services</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  KPI CARDS                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
if filtered.empty:
    st.warning("⚠️ No data matches the current filters. Adjust the sidebar.")
    st.stop()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)

total_tweets = len(filtered)
avg_sentiment = filtered["vader_compound"].mean()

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

with col_dist:
    st.subheader("🍩 Sentiment Distribution")
    sent_counts = filtered[label_col].value_counts()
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
        title=None, showlegend=False, height=400,
        annotations=[dict(
            text=f"<b>{total_tweets}</b><br>tweets", x=0.5, y=0.5,
            font_size=16, showarrow=False, font_color="#E0E0E0",
        )],
    ))
    st.plotly_chart(fig_donut, use_container_width=True)

with col_prod:
    st.subheader("📦 Avg Sentiment by Product")
    prod_df = (
        filtered.groupby("product")["vader_compound"]
        .mean().reset_index()
        .rename(columns={"vader_compound": "avg_sentiment"})
        .sort_values("avg_sentiment", ascending=True)
    )
    colors = [PRODUCT_COLORS.get(p, "#6366F1") for p in prod_df["product"]]
    fig_bar = go.Figure(
        go.Bar(
            x=prod_df["avg_sentiment"], y=prod_df["product"],
            orientation="h",
            marker=dict(color=colors, line=dict(width=0)),
            hovertemplate="<b>%{y}</b><br>Avg Sentiment: %{x:.3f}<extra></extra>",
        )
    )
    fig_bar.update_layout(**plotly_layout(
        title=None, height=400,
        xaxis_title="VADER Compound (avg)", yaxis_title=None,
        xaxis=dict(zeroline=True, zerolinecolor="#444", zerolinewidth=1),
    ))
    st.plotly_chart(fig_bar, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 2 — TREND + PRODUCT BREAKDOWN                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
col_trend, col_stacked = st.columns(2)

with col_trend:
    st.subheader("📈 Sentiment Trend Over Time")
    daily = (
        filtered.set_index("date")
        .resample("W")["vader_compound"]
        .mean().dropna().reset_index()
    )
    fig_trend = go.Figure()
    fig_trend.add_trace(go.Scatter(
        x=daily["date"], y=daily["vader_compound"],
        mode="lines+markers",
        line=dict(color="#7C3AED", width=2.5, shape="spline"),
        marker=dict(size=6, color="#A78BFA"),
        fill="tozeroy", fillcolor="rgba(124,58,237,0.1)",
        hovertemplate="<b>%{x|%b %d}</b><br>Avg Sentiment: %{y:.3f}<extra></extra>",
    ))
    fig_trend.update_layout(**plotly_layout(
        title=None, height=400,
        xaxis_title="Week", yaxis_title="VADER Compound (weekly avg)",
        xaxis=dict(showgrid=False),
        yaxis=dict(zeroline=True, zerolinecolor="#444"),
    ))
    st.plotly_chart(fig_trend, use_container_width=True)

with col_stacked:
    st.subheader("📊 Sentiment Breakdown by Product")
    breakdown = (
        filtered.groupby(["product", label_col])
        .size().reset_index(name="count")
    )
    fig_stacked = px.bar(
        breakdown, x="count", y="product", color=label_col,
        color_discrete_map=SENTIMENT_COLORS,
        orientation="h", barmode="stack",
        labels={"count": "Tweet Count", "product": "Product", label_col: "Sentiment"},
    )
    fig_stacked.update_layout(**plotly_layout(title=None, height=400, yaxis_title=None))
    st.plotly_chart(fig_stacked, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 3 — VADER vs TEXTBLOB + GROUND TRUTH COMPARISON                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
col_scatter, col_accuracy = st.columns(2)

with col_scatter:
    st.subheader("🔀 VADER vs TextBlob")
    fig_scatter = px.scatter(
        filtered, x="vader_compound", y="textblob_polarity",
        color="product", color_discrete_map=PRODUCT_COLORS,
        opacity=0.55,
        hover_data={"product": True, "vader_compound": ":.3f", "textblob_polarity": ":.3f"},
        labels={"vader_compound": "VADER Compound", "textblob_polarity": "TextBlob Polarity", "product": "Product"},
    )
    fig_scatter.update_layout(**plotly_layout(
        title=None, height=400,
        xaxis=dict(zeroline=True, zerolinecolor="#444"),
        yaxis=dict(zeroline=True, zerolinecolor="#444"),
    ))
    fig_scatter.update_traces(marker=dict(size=6, line=dict(width=0.5, color="#333")))
    st.plotly_chart(fig_scatter, use_container_width=True)

with col_accuracy:
    st.subheader("🎯 NLP vs Ground Truth Accuracy")
    # Confusion-style comparison
    comparison = filtered.copy()
    comparison["vader_match"] = comparison["sentiment_label"] == comparison["sentiment_ground_truth"]
    total = len(comparison)
    matches = comparison["vader_match"].sum()
    accuracy = matches / total * 100 if total > 0 else 0

    # Per-sentiment accuracy
    per_sent = comparison.groupby("sentiment_ground_truth")["vader_match"].mean() * 100

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Bar(
        x=per_sent.index, y=per_sent.values,
        marker=dict(color=[SENTIMENT_COLORS.get(s, "#666") for s in per_sent.index]),
        text=[f"{v:.1f}%" for v in per_sent.values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Accuracy: %{y:.1f}%<extra></extra>",
    ))
    fig_acc.update_layout(**plotly_layout(
        title=None, height=400,
        xaxis_title="Ground Truth Label", yaxis_title="VADER Agreement (%)",
        yaxis=dict(range=[0, 105]),
        annotations=[dict(
            text=f"Overall: <b>{accuracy:.1f}%</b>",
            x=0.5, y=1.05, xref="paper", yref="paper",
            showarrow=False, font=dict(size=14, color="#A78BFA"),
        )],
    ))
    st.plotly_chart(fig_acc, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 4 — WORD CLOUDS                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("☁️ Word Clouds")
wc_col1, wc_col2 = st.columns(2)


def _generate_wordcloud(text_series, colormap):
    combined = " ".join(text_series.dropna().tolist())
    if not combined.strip():
        return None
    wc = WordCloud(
        width=800, height=400,
        background_color=None, mode="RGBA",
        colormap=colormap, max_words=120,
        contour_width=0, prefer_horizontal=0.85,
        stopwords={"apple", "amp", "rt", "http", "https", "co", "aapl", "t"},
    ).generate(combined)
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_alpha(0)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    plt.tight_layout(pad=0)
    return fig


with wc_col1:
    st.markdown("**✅ Positive Tweets**")
    pos_texts = filtered.loc[filtered[label_col] == "Positive", "clean_text"]
    fig_wc_pos = _generate_wordcloud(pos_texts, "Greens")
    if fig_wc_pos:
        st.pyplot(fig_wc_pos)
    else:
        st.info("Not enough positive tweets for a word cloud.")

with wc_col2:
    st.markdown("**❌ Negative Tweets**")
    neg_texts = filtered.loc[filtered[label_col] == "Negative", "clean_text"]
    fig_wc_neg = _generate_wordcloud(neg_texts, "Reds")
    if fig_wc_neg:
        st.pyplot(fig_wc_neg)
    else:
        st.info("Not enough negative tweets for a word cloud.")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 5 — SUBJECTIVITY + ENGAGEMENT                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
col_sub, col_engage = st.columns(2)

with col_sub:
    st.subheader("🎯 Subjectivity Distribution")
    fig_sub = px.histogram(
        filtered, x="textblob_subjectivity", nbins=30,
        color=label_col, color_discrete_map=SENTIMENT_COLORS,
        labels={"textblob_subjectivity": "Subjectivity (0=objective, 1=subjective)"},
        barmode="overlay", opacity=0.7,
    )
    fig_sub.update_layout(**plotly_layout(title=None, height=380, xaxis_title="Subjectivity", yaxis_title="Count"))
    st.plotly_chart(fig_sub, use_container_width=True)

with col_engage:
    st.subheader("💬 Engagement vs Sentiment")
    fig_eng = px.scatter(
        filtered, x="vader_compound", y="likes",
        size="retweets", color="product",
        color_discrete_map=PRODUCT_COLORS,
        opacity=0.55,
        hover_data={"product": True, "vader_compound": ":.3f", "likes": True, "retweets": True},
        labels={"vader_compound": "Sentiment (VADER)", "likes": "Likes", "retweets": "Retweets"},
        size_max=20,
    )
    fig_eng.update_layout(**plotly_layout(title=None, height=380))
    st.plotly_chart(fig_eng, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 6 — WEEKLY HEATMAP                                                   ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("🗓️ Weekly Sentiment Heatmap")

hm = filtered.copy()
hm["week"] = hm["date"].dt.isocalendar().week.astype(int)
heatmap_data = (
    hm.groupby(["product", "week"])["vader_compound"]
    .mean().reset_index()
    .pivot(index="product", columns="week", values="vader_compound")
    .fillna(0)
)

fig_heat = go.Figure(go.Heatmap(
    z=heatmap_data.values,
    x=[f"W{w}" for w in heatmap_data.columns],
    y=heatmap_data.index,
    colorscale=[[0, "#EF4444"], [0.35, "#EF4444"], [0.5, "#F59E0B"], [0.65, "#10B981"], [1, "#10B981"]],
    hovertemplate="<b>%{y}</b><br>%{x}<br>Avg Sentiment: %{z:.3f}<extra></extra>",
    colorbar=dict(title="Sentiment", tickfont=dict(color="#E0E0E0")),
))
fig_heat.update_layout(**plotly_layout(title=None, height=340, xaxis_title="Week", yaxis_title=None))
st.plotly_chart(fig_heat, use_container_width=True)

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DATA EXPLORER                                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
with st.expander("📋 **Data Explorer** — Browse raw tweet data", expanded=False):
    display_cols = [
        "date", "product", "username", "text",
        "sentiment_ground_truth", "sentiment_label",
        "vader_compound", "textblob_polarity", "textblob_subjectivity",
        "likes", "retweets",
    ]
    st.dataframe(
        filtered[display_cols].sort_values("date", ascending=False),
        use_container_width=True, height=450,
        column_config={
            "date": st.column_config.DatetimeColumn("Date", format="MMM DD, YYYY HH:mm"),
            "sentiment_ground_truth": st.column_config.TextColumn("Ground Truth"),
            "sentiment_label": st.column_config.TextColumn("VADER Label"),
            "vader_compound": st.column_config.NumberColumn("VADER", format="%.3f"),
            "textblob_polarity": st.column_config.NumberColumn("Polarity", format="%.3f"),
            "textblob_subjectivity": st.column_config.NumberColumn("Subjectivity", format="%.2f"),
            "likes": st.column_config.NumberColumn("❤️ Likes"),
            "retweets": st.column_config.NumberColumn("🔁 Retweets"),
        },
    )

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#9CA3AF; font-size:0.78rem;'>"
    "🍎 Apple Product Sentiment Analysis · Powered by VADER & TextBlob · Data: Kaggle Apple Twitter Sentiment"
    "</p>",
    unsafe_allow_html=True,
)
