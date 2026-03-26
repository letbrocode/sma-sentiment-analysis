# 🍎 Apple Product Sentiment Analysis — Streamlit Dashboard

A social media analytics (SMA) project that performs **sentiment analysis** on real Twitter data about Apple products using **VADER** and **TextBlob** NLP engines, presented through a polished, interactive **Streamlit** dashboard.

---

## ✨ Features

| Feature | Description |
|---|---|
| **Dual NLP Engines** | VADER (social media–optimised) + TextBlob (polarity & subjectivity) |
| **Product Tagging** | Auto-tags tweets as iPhone, iPad, Mac, iPod, Apple Watch, Services, Accessories, or Apple (General) |
| **Interactive Filters** | Filter by product, date range, sentiment, and analysis engine |
| **12 Dashboard Sections** | KPI cards, donut chart, bar chart, trend line, stacked breakdown, scatter plot, accuracy chart, word clouds, subjectivity histogram, engagement bubble chart, heatmap, data explorer |
| **Ground Truth Comparison** | Toggle between VADER predictions and Kaggle-labelled ground truth |
| **Export** | Download filtered data as CSV |
| **Dark Theme** | Custom glassmorphism UI with fade-in animations |

---

## 📁 Project Structure

```
sma/
├── app.py                   # Main Streamlit dashboard
├── prepare_data.py          # Kaggle CSV → processed data with product tags
├── requirements.txt         # Python dependencies
├── .streamlit/
│   └── config.toml          # Streamlit dark theme config
├── assets/
│   └── style.css            # Custom CSS (glassmorphism, animations)
├── data/
│   ├── apple-twitter-sentiment-texts.csv   # Raw Kaggle dataset
│   └── processed_tweets.csv                # Processed & tagged data
└── utils/
    ├── __init__.py
    ├── preprocess.py        # Text cleaning (URLs, mentions, special chars)
    └── sentiment.py         # VADER + TextBlob sentiment engine
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+

### Installation

```bash
# Clone the repository
git clone <repo-url>
cd sma

# Create a virtual environment
python -m venv .venv
source .venv/scripts/activate   # Windows
# source .venv/bin/activate     # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Data Preparation

The Kaggle dataset is already included. If you want to re-process it:

```bash
python prepare_data.py
```

This reads `data/apple-twitter-sentiment-texts.csv`, adds product tags via keyword matching, and outputs `data/processed_tweets.csv`.

### Run the Dashboard

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

---

## 📊 Dashboard Sections

1. **KPI Cards** — Total tweets, average sentiment, positive %, negative %
2. **Sentiment Distribution** — Donut chart showing positive / negative / neutral split
3. **Avg Sentiment by Product** — Horizontal bar chart across Apple product lines
4. **Sentiment Trend** — Weekly average sentiment over time (spline chart)
5. **Sentiment Breakdown by Product** — Stacked bar chart showing tweet counts per product per sentiment
6. **VADER vs TextBlob** — Scatter plot comparing two NLP engines, colored by product
7. **NLP vs Ground Truth Accuracy** — Bar chart showing VADER agreement % with Kaggle labels
8. **Word Clouds** — Positive vs negative tweet word clouds
9. **Subjectivity Distribution** — Histogram of TextBlob subjectivity scores
10. **Engagement vs Sentiment** — Bubble chart (likes × sentiment, sized by retweets)
11. **Weekly Sentiment Heatmap** — Product × week heatmap
12. **Data Explorer** — Searchable table with download-to-CSV

---

## 🛠️ Tech Stack

| Layer | Technology |
|---|---|
| **Dashboard** | [Streamlit](https://streamlit.io/) |
| **NLP** | [VADER](https://github.com/cjhutto/vaderSentiment), [TextBlob](https://textblob.readthedocs.io/) |
| **Charts** | [Plotly](https://plotly.com/python/) |
| **Word Clouds** | [wordcloud](https://github.com/amueller/word_cloud) |
| **Data** | [Pandas](https://pandas.pydata.org/), [NumPy](https://numpy.org/) |
| **Dataset** | [Kaggle — Apple Twitter Sentiment](https://www.kaggle.com/datasets/seriousran/appletwittersentimenttexts) |

---

## 📄 Dataset

- **Source**: Kaggle — `apple_twitter_sentiment_texts` (~1,800 tweets)
- **Columns**: `text`, `sentiment` (-1 = Negative, 0 = Neutral, 1 = Positive)
- **Product tagging**: Automated keyword matching into 8 Apple product categories

---

## 📝 License

This project is for academic purposes (Semester 8 — SMA coursework).
