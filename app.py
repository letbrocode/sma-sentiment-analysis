"""
app.py — 🍎 Apple Product Sentiment Analysis Dashboard
Run:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from wordcloud import WordCloud
import matplotlib
matplotlib.use("Agg")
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
        margin=dict(l=40, r=40, t=30, b=40),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        title_text="",
    )
    base.update(overrides)
    return base


# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DATA LOADING                                                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
@st.cache_data(show_spinner="🔄 Analyzing Apple tweet sentiment…")
def load_and_analyze():
    data_path = Path(__file__).parent / "data" / "processed_tweets.csv"
    if not data_path.exists():
        st.error("⚠️ Run `python prepare_data.py` first.")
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

    all_products = sorted(df["product"].unique())
    selected_products = st.multiselect(
        "📱 Products", options=all_products, default=all_products,
    )
    st.markdown("")

    min_date, max_date = df["date"].min().date(), df["date"].max().date()
    date_range = st.date_input("📅 Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    st.markdown("")

    sentiment_options = ["Positive", "Negative", "Neutral"]
    selected_sentiments = st.multiselect("💬 Sentiment", options=sentiment_options, default=sentiment_options)

    st.markdown("---")
    analysis_engine = st.radio(
        "🔬 Analysis Engine",
        options=["VADER (NLP)", "Ground Truth (Kaggle)"],
        index=0,
    )
    use_vader = analysis_engine == "VADER (NLP)"
    label_col = "sentiment_label" if use_vader else "sentiment_ground_truth"

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center; color:#8888A4; font-size:0.78rem;'>"
        "Built with ❤️ Streamlit<br>Data: Kaggle Apple Tweets</p>",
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
    '<p class="sub-header">'
    'NLP-powered Twitter sentiment insights across the Apple ecosystem'
    '</p>',
    unsafe_allow_html=True,
)
st.markdown("---")

if filtered.empty:
    st.warning("⚠️ No data matches the current filters. Adjust the sidebar.")
    st.stop()

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  KPI CARDS                                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
total_tweets = len(filtered)
avg_sentiment = filtered["vader_compound"].mean()
pos_count = (filtered[label_col] == "Positive").sum()
neg_count = (filtered[label_col] == "Negative").sum()
neu_count = (filtered[label_col] == "Neutral").sum()
pos_pct = pos_count / total_tweets * 100
neg_pct = neg_count / total_tweets * 100

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Tweets", f"{total_tweets:,}")
kpi2.metric("Avg Score", f"{avg_sentiment:.2f}")
kpi3.metric("Positive", f"{pos_pct:.0f}%", delta=f"{pos_count} tweets")
kpi4.metric("Negative", f"{neg_pct:.0f}%", delta=f"{neg_count} tweets", delta_color="inverse")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 1 — OVERVIEW                                                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("📊 Sentiment Overview")

col_donut, col_bar = st.columns(2)

with col_donut:
    sent_counts = filtered[label_col].value_counts()
    fig_donut = go.Figure(go.Pie(
        labels=sent_counts.index,
        values=sent_counts.values,
        hole=0.55,
        marker=dict(colors=[SENTIMENT_COLORS.get(s, "#666") for s in sent_counts.index]),
        textinfo="label+percent",
        textfont=dict(size=13),
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>Share: %{percent}<extra></extra>",
    ))
    fig_donut.update_layout(**plotly_layout(
        showlegend=False, height=380,
        annotations=[dict(
            text=f"<b>{total_tweets}</b><br>tweets", x=0.5, y=0.5,
            font_size=16, showarrow=False, font_color="#E0E0E0",
        )],
    ))
    st.plotly_chart(fig_donut, use_container_width=True, key="donut")

with col_bar:
    prod_df = (
        filtered.groupby("product")["vader_compound"]
        .agg(["mean", "count"]).reset_index()
        .rename(columns={"mean": "avg_sentiment", "count": "tweet_count"})
        .sort_values("avg_sentiment", ascending=True)
    )
    colors = [PRODUCT_COLORS.get(p, "#6366F1") for p in prod_df["product"]]
    fig_bar = go.Figure(go.Bar(
        x=prod_df["avg_sentiment"], y=prod_df["product"],
        orientation="h",
        marker=dict(color=colors),
        text=[f"{v:+.3f}" for v in prod_df["avg_sentiment"]],
        textposition="outside",
        customdata=prod_df["tweet_count"],
        hovertemplate="<b>%{y}</b><br>Avg: %{x:.3f}<br>Tweets: %{customdata}<extra></extra>",
    ))
    fig_bar.update_layout(**plotly_layout(
        height=380,
        xaxis_title="VADER Compound (avg)",
        xaxis=dict(zeroline=True, zerolinecolor="#555", zerolinewidth=1),
    ))
    st.plotly_chart(fig_bar, use_container_width=True, key="prodbar")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 2 — TREND + TOP TWEETS                                               ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("📈 Trends & Key Tweets")

col_trend, col_tweets = st.columns([3, 2])

with col_trend:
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
        fill="tozeroy", fillcolor="rgba(124,58,237,0.08)",
        hovertemplate="<b>%{x|%b %d, %Y}</b><br>Avg Sentiment: %{y:.3f}<extra></extra>",
    ))
    # Add zero reference line
    fig_trend.add_hline(y=0, line_dash="dot", line_color="#555", line_width=1)
    fig_trend.update_layout(**plotly_layout(
        height=420,
        xaxis_title="Week", yaxis_title="VADER (weekly avg)",
        xaxis=dict(showgrid=False),
    ))
    st.plotly_chart(fig_trend, use_container_width=True, key="trend")

with col_tweets:
    # Most positive & most negative tweets — real actionable insights
    st.markdown("**🟢 Most Positive Tweet**")
    top_pos = filtered.nlargest(1, "vader_compound")
    if not top_pos.empty:
        row = top_pos.iloc[0]
        st.success(f"**{row['product']}** · {row['vader_compound']:+.3f}\n\n> {row['text'][:200]}")
    else:
        st.info("No positive tweets found.")

    st.markdown("")

    st.markdown("**🔴 Most Negative Tweet**")
    top_neg = filtered.nsmallest(1, "vader_compound")
    if not top_neg.empty:
        row = top_neg.iloc[0]
        st.error(f"**{row['product']}** · {row['vader_compound']:+.3f}\n\n> {row['text'][:200]}")
    else:
        st.info("No negative tweets found.")

    st.markdown("")

    st.markdown("**📊 Quick Stats**")
    st.markdown(
        f"- Most discussed: **{filtered['product'].value_counts().idxmax()}** "
        f"({filtered['product'].value_counts().max()} tweets)\n"
        f"- Most positive product: **{filtered.groupby('product')['vader_compound'].mean().idxmax()}**\n"
        f"- Most negative product: **{filtered.groupby('product')['vader_compound'].mean().idxmin()}**"
    )

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 3 — PRODUCT DEEP DIVE                                                ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("🔍 Product Deep Dive")

col_stacked, col_heat = st.columns(2)

with col_stacked:
    breakdown = (
        filtered.groupby(["product", label_col])
        .size().reset_index(name="count")
    )
    fig_stacked = px.bar(
        breakdown, x="count", y="product", color=label_col,
        color_discrete_map=SENTIMENT_COLORS,
        orientation="h", barmode="stack",
        labels={"count": "Tweet Count", "product": "", label_col: "Sentiment"},
    )
    fig_stacked.update_layout(**plotly_layout(height=380))
    st.plotly_chart(fig_stacked, use_container_width=True, key="stacked")

with col_heat:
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
        hovertemplate="<b>%{y}</b><br>%{x}<br>Avg: %{z:.3f}<extra></extra>",
        colorbar=dict(title=dict(text="Score"), tickfont=dict(color="#E0E0E0")),
    ))
    fig_heat.update_layout(**plotly_layout(height=380, xaxis_title="Week"))
    st.plotly_chart(fig_heat, use_container_width=True, key="heatmap")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 4 — NLP ENGINE COMPARISON                                            ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("🔬 NLP Engine Comparison")

col_scatter, col_accuracy = st.columns(2)

with col_scatter:
    fig_scatter = px.scatter(
        filtered, x="vader_compound", y="textblob_polarity",
        color="product", color_discrete_map=PRODUCT_COLORS,
        opacity=0.5,
        hover_data={"product": True, "vader_compound": ":.3f", "textblob_polarity": ":.3f"},
        labels={"vader_compound": "VADER Compound", "textblob_polarity": "TextBlob Polarity"},
    )
    # Add diagonal reference line
    fig_scatter.add_trace(go.Scatter(
        x=[-1, 1], y=[-1, 1], mode="lines",
        line=dict(color="#555", width=1, dash="dot"),
        showlegend=False, hoverinfo="skip",
    ))
    fig_scatter.update_layout(**plotly_layout(
        height=400,
        xaxis=dict(zeroline=True, zerolinecolor="#444"),
        yaxis=dict(zeroline=True, zerolinecolor="#444"),
    ))
    fig_scatter.update_traces(marker=dict(size=6, line=dict(width=0.5, color="#333")),
                              selector=dict(mode="markers"))
    st.plotly_chart(fig_scatter, use_container_width=True, key="scatter")

with col_accuracy:
    comparison = filtered.copy()
    comparison["match"] = comparison["sentiment_label"] == comparison["sentiment_ground_truth"]
    total = len(comparison)
    accuracy = comparison["match"].mean() * 100

    per_sent = comparison.groupby("sentiment_ground_truth")["match"].mean() * 100

    fig_acc = go.Figure()
    fig_acc.add_trace(go.Bar(
        x=per_sent.index, y=per_sent.values,
        marker=dict(color=[SENTIMENT_COLORS.get(s, "#666") for s in per_sent.index]),
        text=[f"{v:.1f}%" for v in per_sent.values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Agreement: %{y:.1f}%<extra></extra>",
    ))
    fig_acc.add_hline(y=accuracy, line_dash="dash", line_color="#A78BFA", line_width=1.5,
                      annotation_text=f"Overall: {accuracy:.1f}%",
                      annotation_position="top left",
                      annotation_font_color="#A78BFA")
    fig_acc.update_layout(**plotly_layout(
        height=400,
        xaxis_title="Ground Truth", yaxis_title="VADER Agreement (%)",
        yaxis=dict(range=[0, 110]),
    ))
    st.plotly_chart(fig_acc, use_container_width=True, key="accuracy")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 5 — WORD CLOUDS                                                      ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("☁️ Word Clouds")

wc_col1, wc_col2 = st.columns(2)

STOPWORDS = {"apple", "amp", "rt", "http", "https", "co", "aapl", "t", "s",
             "phone", "u", "im", "dont", "just", "like", "get", "got", "one",
             "would", "us", "still", "need", "much", "even", "really", "go"}


def _generate_wordcloud(text_series, colormap):
    combined = " ".join(text_series.dropna().tolist())
    if not combined.strip():
        return None
    wc = WordCloud(
        width=800, height=400,
        background_color=None, mode="RGBA",
        colormap=colormap, max_words=100,
        contour_width=0, prefer_horizontal=0.85,
        stopwords=STOPWORDS,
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
        st.info("Not enough positive tweets.")

with wc_col2:
    st.markdown("**❌ Negative Tweets**")
    neg_texts = filtered.loc[filtered[label_col] == "Negative", "clean_text"]
    fig_wc_neg = _generate_wordcloud(neg_texts, "Reds")
    if fig_wc_neg:
        st.pyplot(fig_wc_neg)
    else:
        st.info("Not enough negative tweets.")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  ROW 6 — ENGAGEMENT & SUBJECTIVITY                                        ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
st.subheader("💬 Engagement & Subjectivity")

col_sub, col_engage = st.columns(2)

with col_sub:
    fig_sub = px.histogram(
        filtered, x="textblob_subjectivity", nbins=30,
        color=label_col, color_discrete_map=SENTIMENT_COLORS,
        labels={"textblob_subjectivity": "Subjectivity (0 = facts, 1 = opinion)"},
        barmode="overlay", opacity=0.7,
    )
    fig_sub.update_layout(**plotly_layout(height=370, xaxis_title="Subjectivity", yaxis_title="Count"))
    st.plotly_chart(fig_sub, use_container_width=True, key="subjectivity")

with col_engage:
    fig_eng = px.scatter(
        filtered, x="vader_compound", y="likes",
        size="retweets", color="product",
        color_discrete_map=PRODUCT_COLORS,
        opacity=0.5,
        hover_data={"product": True, "vader_compound": ":.3f", "likes": True, "retweets": True},
        labels={"vader_compound": "Sentiment", "likes": "Likes", "retweets": "Retweets"},
        size_max=18,
    )
    fig_eng.update_layout(**plotly_layout(height=370))
    st.plotly_chart(fig_eng, use_container_width=True, key="engagement")

st.markdown("---")

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  DATA EXPLORER                                                             ║
# ╚══════════════════════════════════════════════════════════════════════════════╝
with st.expander("📋 **Data Explorer** — Full tweet data", expanded=False):
    de1, de2, de3, de4 = st.columns(4)
    de1.metric("Rows", f"{len(filtered):,}")
    de2.metric("Products", f"{filtered['product'].nunique()}")
    de3.metric("Date Span", f"{(filtered['date'].max() - filtered['date'].min()).days}d")
    de4.metric("Avg Likes", f"{filtered['likes'].mean():,.0f}")

    display_cols = [
        "date", "product", "username", "text",
        "sentiment_ground_truth", "sentiment_label",
        "vader_compound", "textblob_polarity", "textblob_subjectivity",
        "likes", "retweets",
    ]
    st.dataframe(
        filtered[display_cols].sort_values("date", ascending=False),
        use_container_width=True, height=400,
        column_config={
            "date": st.column_config.DatetimeColumn("Date", format="MMM DD, YYYY"),
            "sentiment_ground_truth": st.column_config.TextColumn("Truth"),
            "sentiment_label": st.column_config.TextColumn("VADER"),
            "vader_compound": st.column_config.NumberColumn("Score", format="%.3f"),
            "textblob_polarity": st.column_config.NumberColumn("Polarity", format="%.3f"),
            "textblob_subjectivity": st.column_config.NumberColumn("Subj", format="%.2f"),
            "likes": st.column_config.NumberColumn("❤️"),
            "retweets": st.column_config.NumberColumn("🔁"),
        },
    )

    csv_data = filtered[display_cols].to_csv(index=False)
    st.download_button("⬇️ Download CSV", data=csv_data, file_name="apple_sentiment.csv", mime="text/csv")

# ── Footer ───────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#8888A4; font-size:0.78rem;'>"
    "🍎 Apple Product Sentiment Analysis &nbsp;·&nbsp; "
    "Powered by <b>VADER</b> & <b>TextBlob</b> &nbsp;·&nbsp; "
    "Data: <a href='https://www.kaggle.com/datasets/seriousran/appletwittersentimenttexts' "
    "target='_blank' style='color:#A78BFA;'>Kaggle</a>"
    "</p>",
    unsafe_allow_html=True,
)
