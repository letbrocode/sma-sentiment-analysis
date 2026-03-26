"""
sentiment.py — Dual sentiment analysis engine (VADER + TextBlob).
"""

import pandas as pd
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from textblob import TextBlob

# ── Singleton analyser ────────────────────────────────────────────────────────
_vader = SentimentIntensityAnalyzer()

# ── Thresholds ────────────────────────────────────────────────────────────────
POS_THRESHOLD = 0.05
NEG_THRESHOLD = -0.05


def get_vader_scores(text: str) -> dict:
    """Return VADER sentiment dict: neg, neu, pos, compound."""
    return _vader.polarity_scores(text)


def get_textblob_scores(text: str) -> dict:
    """Return TextBlob polarity and subjectivity."""
    blob = TextBlob(text)
    return {"polarity": blob.sentiment.polarity, "subjectivity": blob.sentiment.subjectivity}


def classify_sentiment(compound: float) -> str:
    """Map VADER compound score to a label."""
    if compound >= POS_THRESHOLD:
        return "Positive"
    elif compound <= NEG_THRESHOLD:
        return "Negative"
    return "Neutral"


def analyze_dataframe(df: pd.DataFrame, text_col: str = "clean_text") -> pd.DataFrame:
    """Enrich DataFrame with sentiment columns."""
    df = df.copy()

    vader_results = df[text_col].apply(get_vader_scores)
    df["vader_neg"] = vader_results.apply(lambda x: x["neg"])
    df["vader_neu"] = vader_results.apply(lambda x: x["neu"])
    df["vader_pos"] = vader_results.apply(lambda x: x["pos"])
    df["vader_compound"] = vader_results.apply(lambda x: x["compound"])

    tb_results = df[text_col].apply(get_textblob_scores)
    df["textblob_polarity"] = tb_results.apply(lambda x: x["polarity"])
    df["textblob_subjectivity"] = tb_results.apply(lambda x: x["subjectivity"])

    df["sentiment_label"] = df["vader_compound"].apply(classify_sentiment)

    return df
