"""Financial news headline sentiment analysis using NLTK VADER."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Tuple

import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import pandas as pd

NLTK_VADER_SETUP_MSG = (
    "NLTK resource 'vader_lexicon' is not installed. Run: "
    "python -m nltk.downloader vader_lexicon"
)


def _register_venv_nltk_path() -> None:
    """Include virtual environment nltk_data directory when present."""
    venv_nltk = str(Path(sys.prefix) / "nltk_data")
    if Path(venv_nltk).exists() and venv_nltk not in nltk.data.path:
        nltk.data.path.insert(0, venv_nltk)


def _get_vader_analyzer(allow_download: bool = True) -> SentimentIntensityAnalyzer:
    """Load NLTK VADER SentimentIntensityAnalyzer with clear missing-resource handling."""
    _register_venv_nltk_path()
    found = False
    for resource_path in ("sentiment/vader_lexicon.zip", "sentiment/vader_lexicon/vader_lexicon.txt"):
        try:
            nltk.data.find(resource_path)
            found = True
            break
        except LookupError:
            continue

    if not found:
        if allow_download:
            try:
                nltk.download("vader_lexicon", quiet=True)
                nltk.data.find("sentiment/vader_lexicon.zip")
            except Exception as exc:
                raise RuntimeError(f"{NLTK_VADER_SETUP_MSG} (Auto-download failed: {exc})") from exc
        else:
            raise RuntimeError(NLTK_VADER_SETUP_MSG)

    return SentimentIntensityAnalyzer()


def classify_sentiment(compound_score: float) -> str:
    """Classify VADER compound sentiment score into Positive, Negative, or Neutral."""
    if compound_score > 0.05:
        return "Positive"
    if compound_score < -0.05:
        return "Negative"
    return "Neutral"


def analyze_news_sentiment(
    news_df: pd.DataFrame,
    allow_download: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute VADER sentiment scores and summary statistics for news headlines.

    Args:
        news_df: Preprocessed news DataFrame containing date, headline, source.
        allow_download: Whether to attempt downloading vader_lexicon if missing.

    Returns:
        Tuple of (scored headlines DataFrame, sentiment summary dictionary).
    """
    if news_df is None or news_df.empty:
        raise ValueError("Cannot analyze sentiment on an empty news dataset.")

    analyzer = _get_vader_analyzer(allow_download=allow_download)
    df = news_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    scores = df["headline"].astype(str).apply(analyzer.polarity_scores)
    scores_df = pd.DataFrame(list(scores))

    df["neg"] = scores_df["neg"].round(4)
    df["neu"] = scores_df["neu"].round(4)
    df["pos"] = scores_df["pos"].round(4)
    df["compound"] = scores_df["compound"].round(4)
    df["sentiment"] = df["compound"].apply(classify_sentiment)

    avg_compound = float(df["compound"].mean())
    overall_label = classify_sentiment(avg_compound)

    total = len(df)
    counts = df["sentiment"].value_counts().to_dict()
    distribution = {
        label: {
            "count": int(counts.get(label, 0)),
            "percentage": round((counts.get(label, 0) / total) * 100.0, 2) if total else 0.0,
        }
        for label in ["Positive", "Neutral", "Negative"]
    }

    daily_sentiment = (
        df.groupby("date", as_index=False)
        .agg(
            avg_compound=("compound", "mean"),
            headline_count=("headline", "count"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily_sentiment["avg_compound"] = daily_sentiment["avg_compound"].round(4)

    most_positive = (
        df.sort_values(by="compound", ascending=False)
        .head(5)[["date", "headline", "source", "compound", "sentiment"]]
        .reset_index(drop=True)
    )
    most_negative = (
        df.sort_values(by="compound", ascending=True)
        .head(5)[["date", "headline", "source", "compound", "sentiment"]]
        .reset_index(drop=True)
    )

    pos_pct = distribution["Positive"]["percentage"]
    neg_pct = distribution["Negative"]["percentage"]
    neu_pct = distribution["Neutral"]["percentage"]

    explanation = (
        f"Across {total} analyzed headlines, the mean VADER compound score is {avg_compound:+.4f}, "
        f"indicating an overall {overall_label} tone (Positive > +0.05, Negative < -0.05). "
        f"Breakdown: {pos_pct:.1f}% Positive, {neu_pct:.1f}% Neutral, and {neg_pct:.1f}% Negative."
    )

    summary = {
        "total_headlines": int(total),
        "average_compound": round(avg_compound, 4),
        "overall_sentiment": overall_label,
        "distribution": distribution,
        "daily_sentiment": daily_sentiment,
        "most_positive": most_positive,
        "most_negative": most_negative,
        "explanation": explanation,
    }
    return df, summary
