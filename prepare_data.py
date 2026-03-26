"""
prepare_data.py — Load Kaggle Apple tweet data, normalise columns,
add keyword-based product tags and synthetic engagement metadata.

Run once:  python prepare_data.py
Outputs:   data/processed_tweets.csv
"""

import csv
import os
import re
import random
from datetime import datetime, timedelta
from pathlib import Path

# ── Product keyword mapping (order matters — more specific first) ────────────
PRODUCT_KEYWORDS = {
    "iPhone": [
        "iphone", "ios8", "ios7", "ios 8", "ios 7", "ios 9", "ios 6",
        "imessage", "faceid", "face id",
        "iphone6", "iphone 6", "iphone5", "iphone 5",
        "iphone4", "iphone 4", "iphone 7", "iphone 3",
        "6plus", "6 plus", "5s ", "4s ", " 5s", " 4s",
        "#iphone", "caller id",
    ],
    "iPad": [
        "ipad", "ipados", "ipad air", "ipad mini", "ipad pro",
    ],
    "Mac": [
        "macbook", "imac", "mac pro", "macpro",
        "yosemite", "mavericks", "os x", "osx", "macos",
        "macmail", "xcode", "logic pro", "final cut",
        "finder", "swift ", "#swift",
        " mac ", " mac,", " mac.", "#mac ",
    ],
    "iPod": [
        "ipod",
    ],
    "Apple Watch": [
        "apple watch", "iwatch", "watchos", "#applewatch",
    ],
    "Services": [
        "itunes", "app store", "appstore", "apple pay", "#applepay",
        "icloud", "apple tv", "appletv", "siri ", "#siri",
        "apple music", "safari",  "ibooks", "apple map",
    ],
    "Accessories": [
        "airpods", "earbuds", "headphone", "earpods",
        "charger", "cable", "power cord", "lightning",
        "adapter", "dongle", "earphone",
    ],
}

# ── Synthetic usernames ──────────────────────────────────────────────────────
USERNAMES = [
    "techfan_", "gadgetguru", "applelover_", "iphonedaily", "macuser99",
    "ios_dev_", "review_queen", "digital_dan", "apple_critic", "devlife",
    "casual_user_", "early_adopter_", "budget_tech", "pro_reviewer", "daily_driver",
    "techtok", "nerdy_nick", "pixel_perfect", "cloud_chser", "byte_me",
    "slayqueen_", "vibe_check", "no_filter_", "hot_takes_", "real_opinions_",
    "just_browsing_", "deal_hunter_", "unbox_king_", "the_upgrader", "spec_nerd_",
    "broke_student", "corp_worker_", "side_hustle_", "night_owl_", "morning_grind_",
    "coffee_coder_", "gym_n_tech_", "apple_fanboy", "cupertino_fan", "think_diff",
]

SENTIMENT_MAP = {-1: "Negative", 0: "Neutral", 1: "Positive"}


def _tag_product(text: str) -> str:
    """Return the most specific Apple product tag for a tweet."""
    lower = " " + text.lower() + " "        # pad so boundary matches work
    for product, keywords in PRODUCT_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                return product
    return "Apple (General)"


def prepare(input_csv: str | None = None, output_csv: str = "data/processed_tweets.csv"):
    """Load raw Kaggle CSV → normalise → tag → enrich → save."""
    data_dir = Path(__file__).parent / "data"

    # Auto-detect input CSV if not specified
    if input_csv is None:
        candidates = list(data_dir.glob("*.csv"))
        candidates = [c for c in candidates if c.name not in ("processed_tweets.csv", "tweets.csv")]
        if not candidates:
            print("❌ No CSV found in data/. Download from Kaggle and place it there.")
            return
        input_csv = str(candidates[0])
        print(f"🔍 Auto-detected: {input_csv}")

    # Read raw CSV  (utf-8-sig handles BOM)
    rows = []
    with open(input_csv, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            # Skip rows where sentiment is missing or text is empty
            text = row.get("text", "").strip()
            sentiment_raw = row.get("sentiment", "").strip()
            if not text or sentiment_raw not in ("-1", "0", "1"):
                continue
            rows.append({"text": text, "sentiment": int(sentiment_raw)})

    print(f"📄 Loaded {len(rows)} valid tweets from {Path(input_csv).name}")

    # Normalise and enrich
    random.seed(42)  # reproducible
    start_date = datetime(2025, 9, 1)
    end_date = datetime(2026, 3, 25)
    date_range_days = (end_date - start_date).days

    enriched = []
    for i, row in enumerate(rows):
        text = row["text"]
        raw_sentiment = row["sentiment"]

        rand_date = start_date + timedelta(
            days=random.randint(0, date_range_days),
            hours=random.randint(0, 23),
            minutes=random.randint(0, 59),
        )

        enriched.append({
            "id": i + 1,
            "date": rand_date.strftime("%Y-%m-%d %H:%M:%S"),
            "product": _tag_product(text),
            "username": f"@{random.choice(USERNAMES)}{random.randint(1, 999)}",
            "text": text,
            "sentiment_ground_truth": SENTIMENT_MAP.get(raw_sentiment, "Neutral"),
            "likes": random.randint(0, 8000),
            "retweets": random.randint(0, 2500),
        })

    # Write processed CSV
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    fieldnames = ["id", "date", "product", "username", "text", "sentiment_ground_truth", "likes", "retweets"]
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(enriched)

    # Stats
    product_counts = {}
    sentiment_counts = {}
    for r in enriched:
        product_counts[r["product"]] = product_counts.get(r["product"], 0) + 1
        sentiment_counts[r["sentiment_ground_truth"]] = sentiment_counts.get(r["sentiment_ground_truth"], 0) + 1

    print(f"\n✅ Saved {len(enriched)} processed tweets → {output_csv}")
    print(f"\n📊 Product distribution:")
    for p, c in sorted(product_counts.items(), key=lambda x: -x[1]):
        print(f"   {p:20s} {c:4d}  ({c / len(enriched) * 100:.1f}%)")
    print(f"\n💬 Sentiment distribution:")
    for s, c in sorted(sentiment_counts.items()):
        print(f"   {s:10s} {c:4d}  ({c / len(enriched) * 100:.1f}%)")


if __name__ == "__main__":
    prepare()
