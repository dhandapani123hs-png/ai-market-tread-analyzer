# AI Market Trend Analyzer

**Task ID:** AI-DS-007  
**Student Code:** DAS015103  
**Domain:** Data Science & Analytics – Market Analysis  
**Organization:** Data Alcott Systems  
**Project Type:** AI & Data Science Internship Project  

---

## Project Overview

The **AI Market Trend Analyzer** is an end-to-end Python, Natural Language Processing (NLP), statistical analysis, and Machine Learning dashboard built with **Streamlit**. It analyzes historical market index data alongside financial news headlines to detect market trend regimes, evaluate sentiment, extract trending keywords, forecast baseline index movements, benchmark sector performance, detect recurring calendar patterns, and export comprehensive multi-format reports.

> **Synthetic Data Notice:** The included `data/sample_market_data.csv` and `data/sample_news_data.csv` files are **synthetic demonstration datasets** created for testing and internship evaluation. They do not represent real-world financial market data.

---

## Objectives

1. Load market and news datasets (via CSV upload or synthetic sample generation).
2. Preprocess, clean, deduplicate, and validate market and news data.
3. Detect **Bullish**, **Bearish**, and **Neutral** market trends using moving average thresholds.
4. Calculate 7-day, 30-day, and 90-day moving averages, daily returns, and 30-day rolling volatility.
5. Analyze news headline sentiment using **NLTK VADER** (`SentimentIntensityAnalyzer`).
6. Extract trending keywords from preprocessed headlines using **Scikit-learn TF-IDF**.
7. Forecast future market movements (7, 15, and 30 business days) with **Linear Regression** and chronological holdout evaluation.
8. Analyze sector-level performance and trading volumes.
9. Detect recurring weekday/monthly return patterns and top best/worst trading days.
10. Generate categorized automated insights and exportable **TXT**, **CSV**, and **PDF** reports.

---

## Key Features

- **10-Page Interactive Streamlit Dashboard:** Responsive layout compatible with desktop and mobile screens.
- **Robust Data Validation:** Column validation, date parsing, missing-value handling, exact duplicate removal, and user-friendly error messages.
- **Technical Trend & Volatility Analytics:** `MA_7`, `MA_30`, `MA_90`, daily percentage returns, `volatility_30`, trend strength, and Plotly + Matplotlib visualizations.
- **NLP Pipeline & VADER Sentiment:** Lowercasing, regex punctuation removal, NLTK tokenization, stopword removal, WordNet lemmatization, TF-IDF ranking (configurable top-N), and VADER compound polarity scoring.
- **Chronological Holdout Forecasting:** Uses date-based features (`day_num`, `month`, `day_of_week`) evaluated on an out-of-sample chronological holdout split (MAE and R²), paired with clear demonstration disclaimers.
- **Automated Multi-Format Reporting:** One-click download of full 11-section reports in **TXT**, **CSV**, and **PDF**.

---

## Technology Stack

- **Language:** Python 3.12+
- **Data Processing:** Pandas, NumPy, SciPy
- **NLP & Sentiment:** NLTK (`vader_lexicon`, `punkt`, `punkt_tab`, `stopwords`, `wordnet`, `omw-1.4`)
- **Machine Learning:** Scikit-learn (`TfidfVectorizer`, `LinearRegression`, `mean_absolute_error`, `r2_score`)
- **Visualization & UI:** Streamlit, Plotly, Matplotlib
- **Report Export:** FPDF2

---

## Folder Structure

```text
AI-Market-Trend-Analyzer/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── sample_market_data.csv
│   └── sample_news_data.csv
│
├── modules/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── data_preprocessing.py
│   ├── trend_analysis.py
│   ├── sentiment_analysis.py
│   ├── keyword_extraction.py
│   ├── forecasting.py
│   ├── sector_analysis.py
│   ├── pattern_detection.py
│   ├── insight_generator.py
│   └── report_generator.py
│
├── utils/
│   ├── __init__.py
│   └── visualizations.py
│
├── reports/
│   └── .gitkeep
│
└── screenshots/
    └── .gitkeep
```

---

## Installation & Virtual Environment Setup

### 1. Clone the Repository
```bash
git clone <your-public-github-repository-url>
cd AI-Market-Trend-Analyzer
```

### 2. Create and Activate a Virtual Environment
**Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Download NLTK Resources
```bash
python -m nltk.downloader punkt punkt_tab stopwords wordnet omw-1.4 vader_lexicon
```

---

## How to Run the Project

Run the Streamlit dashboard from inside `AI-Market-Trend-Analyzer/`:

```bash
python -m streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`.

---

## Dataset Format

### Market Dataset (`sample_market_data.csv`)
| Column        | Type   | Description                                      |
|---------------|--------|--------------------------------------------------|
| `date`        | String | Trading date (`YYYY-MM-DD`)                      |
| `index_value` | Float  | Market or sector index level                     |
| `volume`      | Int    | Trading volume                                   |
| `sector`      | String | Market sector name (e.g., `Technology`, `Energy`)|

### News Dataset (`sample_news_data.csv`)
| Column     | Type   | Description                         |
|------------|--------|-------------------------------------|
| `date`     | String | Publication date (`YYYY-MM-DD`)     |
| `headline` | String | Financial news headline text        |
| `source`   | String | News publisher / wire name          |

---

## Screenshots

Store dashboard screenshots (at least five views: Dashboard, Market Trends, Sentiment Analysis, Forecasting, and Reports) inside the `screenshots/` directory before final internship submission:

- `screenshots/01_dashboard.png`
- `screenshots/02_market_trends.png`
- `screenshots/03_sentiment_analysis.png`
- `screenshots/04_forecasting.png`
- `screenshots/05_reports.png`

---

## Internship Task & Submission Details

- **Organization:** Data Alcott Systems
- **Task ID:** AI-DS-007
- **Student Code:** DAS015103
- **GitHub Repository:** `<Add your public GitHub repository URL here>`
- **Blog Submission Title:** `AI Market Trend Analyzer - DAS-AI-DS-007` (Category: `Task Submit`)
