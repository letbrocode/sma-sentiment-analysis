"""
preprocess.py — Text cleaning utilities for social media data.
"""

import re
import pandas as pd


def clean_text(text: str) -> str:
    """Clean a single tweet / social media post."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+|www\.\S+", "", text)       # URLs
    text = re.sub(r"@\w+", "", text)                     # @mentions
    text = re.sub(r"#(\w+)", r"\1", text)                # hashtags → keep word
    text = re.sub(r"[^\w\s]", " ", text)                  # special chars
    text = re.sub(r"\s+", " ", text).strip()              # extra whitespace
    return text


def apply_cleaning(df: pd.DataFrame, text_col: str = "text") -> pd.DataFrame:
    """Add a 'clean_text' column to the DataFrame."""
    df = df.copy()
    df["clean_text"] = df[text_col].apply(clean_text)
    return df
