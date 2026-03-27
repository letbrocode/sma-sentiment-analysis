# 🍎 Apple Product Sentiment Analysis — Project Walkthrough

> **Course:** Semester 8 — Social Media Analytics (SMA)
> **Objective:** Build an NLP-powered sentiment analysis dashboard for Apple product tweets using real-world data.

---

## 1. Problem Statement

Social media platforms like Twitter contain vast amounts of unstructured consumer opinion data. For a company like Apple — which ships dozens of products across multiple categories — understanding *what people feel* about specific products is critical for brand monitoring, product strategy, and customer experience.

**Goal:** Analyse ~1,600 real Apple-related tweets, classify sentiment using NLP, tag each tweet to a specific product line, and visualise actionable insights through an interactive dashboard.

---

## 2. Dataset

| Property | Details |
|---|---|
| **Source** | [Kaggle — Apple Twitter Sentiment](https://www.kaggle.com/datasets/seriousran/appletwittersentimenttexts) |
| **Size** | 1,630 valid tweets (after cleaning) |
| **Columns** | [text](file:///d:/Projects/sem8/sma/utils/preprocess.py#9-20) (raw tweet), [sentiment](file:///d:/Projects/sem8/sma/utils/sentiment.py#28-35) (−1 / 0 / +1 human-labelled) |
| **Labels** | Negative (−1), Neutral (0), Positive (+1) — pre-labelled ground truth |

The dataset provides **ground truth** labels, which allows us to validate our NLP predictions.

---

## 3. Architecture & Data Pipeline

```mermaid
flowchart LR
    A["Kaggle CSV<br/>(raw tweets)"] --> B["prepare_data.py<br/>Product Tagging<br/>+ Metadata"]
    B --> C["processed_tweets.csv"]
    C --> D["preprocess.py<br/>Text Cleaning"]
    D --> E["sentiment.py<br/>VADER + TextBlob"]
    E --> F["app.py<br/>Streamlit Dashboard"]
```

### Pipeline Steps

| Step | File | What It Does |
|---|---|---|
| **1. Data Preparation** | [prepare_data.py](file:///d:/Projects/sem8/sma/prepare_data.py) | Loads Kaggle CSV, tags each tweet to an Apple product via keyword matching, adds synthetic metadata (dates, likes, retweets) |
| **2. Text Cleaning** | [preprocess.py](file:///d:/Projects/sem8/sma/utils/preprocess.py) | Lowercases, removes URLs/mentions, strips hashtag `#` symbols, removes special characters |
| **3. Sentiment Analysis** | [sentiment.py](file:///d:/Projects/sem8/sma/utils/sentiment.py) | Runs dual NLP engines (VADER + TextBlob) on each cleaned tweet |
| **4. Visualisation** | [app.py](file:///d:/Projects/sem8/sma/app.py) | Renders the full interactive dashboard via Streamlit |

---

## 4. Product Tagging Logic

Since the raw dataset has no product column, we implemented **keyword-based product tagging**. Each tweet is scanned (case-insensitive) against ordered keyword lists:

| Product | Example Keywords | Tweets Tagged |
|---|---|---|
| iPhone | `iphone`, `ios8`, `imessage`, `6plus` | 296 |
| iPad | `ipad`, `ipad air`, `ipad mini` | 42 |
| Mac | `macbook`, `imac`, `os x`, `xcode` | 60 |
| iPod | `ipod` | 38 |
| Apple Watch | `apple watch`, `iwatch` | 25 |
| Services | `itunes`, `siri`, `icloud`, `app store` | 96 |
| Accessories | `airpods`, `charger`, `lightning` | 53 |
| Apple (General) | Fallback — no specific keyword matched | 1,020 |

> The tagging order is **most specific → most general** to avoid misclassification (e.g., "iPad" matches before the general "Apple" fallback).

---

## 5. Sentiment Analysis — Dual NLP Engine

We use **two independent NLP engines** and compare their outputs:

### 5.1 VADER (Valence Aware Dictionary and sEntiment Reasoner)

- **Type:** Rule-based, lexicon-driven
- **Optimised for:** Social media text (handles slang, emojis, capitalization, punctuation emphasis)
- **Output:** Compound score from **−1** (most negative) to **+1** (most positive)
- **Classification thresholds:**
  - `compound ≥ +0.05` → Positive
  - `compound ≤ −0.05` → Negative
  - Otherwise → Neutral

### 5.2 TextBlob

- **Type:** Pattern-based (uses a trained Naive Bayes classifier under the hood)
- **Output:** Polarity (−1 to +1) and **Subjectivity** (0 = objective fact, 1 = personal opinion)
- **Use:** Provides a second opinion and the unique subjectivity dimension

### Why Two Engines?

| Advantage | Details |
|---|---|
| **Cross-validation** | If VADER and TextBlob agree, we have higher confidence |
| **Ground truth comparison** | We can measure how well each engine matches the Kaggle human labels |
| **Different dimensions** | VADER gives compound intensity; TextBlob gives subjectivity |

---

## 6. Text Preprocessing

Applied **before** sentiment analysis to reduce noise:

```python
text = text.lower()                              # Normalise case
text = re.sub(r"http\S+|www\.\S+", "", text)     # Remove URLs
text = re.sub(r"@\w+", "", text)                 # Remove @mentions
text = re.sub(r"#(\w+)", r"\1", text)            # Strip # but keep word
text = re.sub(r"[^\w\s]", " ", text)             # Remove special chars
text = re.sub(r"\s+", " ", text).strip()         # Collapse whitespace
```

> **Key decision:** We keep the word inside hashtags (e.g., `#iPhone6` → `iphone6`) because hashtags carry strong sentiment signal in social media data.

---

## 7. Dashboard Sections

The dashboard is built with **Streamlit** (Python) and **Plotly** (interactive charts), styled with a custom dark glassmorphism CSS theme.

### 7.1 KPI Cards
Four top-level metrics providing an instant overview:
- **Tweets** — total count in current filter
- **Avg Score** — mean VADER compound
- **Positive %** — with absolute tweet count as delta
- **Negative %** — with absolute tweet count as delta

### 7.2 Sentiment Overview (Row 1)
- **Donut chart** — pos / neg / neutral split with centre total
- **Horizontal bar chart** — average VADER score per product line, sorted worst → best

### 7.3 Trends & Key Tweets (Row 2)
- **Weekly trend line** — spline chart of VADER compound averaged per week, with zero-reference line
- **Most Positive Tweet** — the single tweet with the highest VADER score, shown verbatim with product tag
- **Most Negative Tweet** — same for lowest score
- **Quick Stats** — most discussed product, best and worst sentiment products

### 7.4 Product Deep Dive (Row 3)
- **Stacked bar chart** — sentiment composition per product (how many pos/neg/neutral tweets each product has)
- **Weekly heatmap** — product × week grid, coloured by average sentiment (red → yellow → green)

### 7.5 NLP Engine Comparison (Row 4)
- **VADER vs TextBlob scatter** — each tweet plotted by its VADER compound (x) vs TextBlob polarity (y), coloured by product, with a diagonal reference line
- **Accuracy chart** — per-sentiment agreement rate between VADER predictions and Kaggle ground truth labels, with overall accuracy line

### 7.6 Word Clouds (Row 5)
- **Positive word cloud** — most frequent terms in positively-labelled tweets (green palette)
- **Negative word cloud** — most frequent terms in negatively-labelled tweets (red palette)
- Custom stopwords filter out generic terms (`apple`, `rt`, `amp`, `http`, etc.)

### 7.7 Engagement & Subjectivity (Row 6)
- **Subjectivity histogram** — distribution of TextBlob subjectivity scores, overlaid by sentiment
- **Engagement scatter** — likes vs sentiment, bubble-sized by retweets, coloured by product

### 7.8 Data Explorer (Expandable)
- Full searchable data table with all columns
- Summary metrics (rows, products, date span, avg likes)
- **Download CSV** button for exporting filtered data

---

## 8. Interactive Filters

All charts respond dynamically to sidebar filters:

| Filter | Control | Effect |
|---|---|---|
| Products | Multi-select | Show only selected Apple product categories |
| Date Range | Date picker | Restrict to a time window |
| Sentiment | Multi-select | Show only pos / neg / neutral tweets |
| Analysis Engine | Radio toggle | Switch all charts between **VADER predictions** and **Kaggle ground truth** labels |

---

## 9. Tech Stack

| Layer | Technology | Why |
|---|---|---|
| Dashboard | Streamlit | Rapid Python-native web apps, no frontend code needed |
| NLP | VADER + TextBlob | Social-media-optimised + subjectivity analysis |
| Charts | Plotly | Interactive, dark-theme-friendly, hover tooltips |
| Word Clouds | wordcloud + matplotlib | Visual text frequency analysis |
| Data | Pandas, NumPy | Efficient DataFrame operations |
| Styling | Custom CSS | Glassmorphism cards, animations, dark theme |

---

## 10. Key Findings (from the Dashboard)

| Insight | Value |
|---|---|
| Overall sentiment split | ~33% Positive, ~34% Neutral, ~33% Negative |
| Most discussed category | Apple (General) — 1,020 tweets |
| Most positive product | Accessories (+0.155 avg VADER) |
| Most negative product | Mac (−0.068 avg VADER) |
| VADER vs Ground Truth agreement | Varies by class — highest for Negative tweets |
| Subjectivity | Most tweets are moderately subjective (0.2–0.5 range) |

---

## 11. How to Run

```bash
# 1. Set up environment
python -m venv .venv
source .venv/scripts/activate   # Windows

# 2. Install dependencies
pip install -r requirements.txt

# 3. Prepare data (already done, skip if processed_tweets.csv exists)
python prepare_data.py

# 4. Launch dashboard
streamlit run app.py
```

---

## 12. Project Structure

```
sma/
├── app.py                   # Streamlit dashboard (513 lines)
├── prepare_data.py          # Data preparation + product tagging (161 lines)
├── requirements.txt         # Dependencies
├── .streamlit/config.toml   # Dark theme config
├── assets/style.css         # Custom glassmorphism CSS
├── data/
│   ├── apple-twitter-sentiment-texts.csv   # Raw Kaggle data
│   └── processed_tweets.csv               # Tagged + enriched
└── utils/
    ├── __init__.py
    ├── preprocess.py        # Text cleaning (27 lines)
    └── sentiment.py         # VADER + TextBlob engine (54 lines)
```

---

## 13. Dashboard Screenshots

![KPIs and header section](C:/Users/maste/.gemini/antigravity/brain/4ce028f0-7593-4802-8980-c0e96390a558/screenshot_kpis.png)

![Sentiment overview with donut chart and product bar chart](C:/Users/maste/.gemini/antigravity/brain/4ce028f0-7593-4802-8980-c0e96390a558/screenshot_overview.png)

---

## 14. Potential Enhancements

- **Live Twitter API** — replace static CSV with real-time tweet streaming
- **Deep learning model** — fine-tuned BERT/RoBERTa for higher accuracy
- **Aspect-based sentiment** — detect sentiment per feature (e.g., "battery" vs "camera")
- **Multi-brand comparison** — extend to Samsung, Google Pixel, etc.
- **Deployment** — host on Streamlit Community Cloud for public access
