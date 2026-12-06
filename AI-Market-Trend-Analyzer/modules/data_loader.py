"""Data loading and synthetic sample dataset generation utilities.

Note: All generated sample datasets are synthetic demonstration data created for
internship/educational testing and must never be represented as real market data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
SAMPLE_MARKET_PATH = DATA_DIR / "sample_market_data.csv"
SAMPLE_NEWS_PATH = DATA_DIR / "sample_news_data.csv"

REQUIRED_MARKET_COLUMNS = ["date", "index_value", "volume", "sector"]
REQUIRED_NEWS_COLUMNS = ["date", "headline", "source"]


def generate_sample_market_data(
    num_days: int = 180,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic multi-sector market index data.

    Clearly labeled as synthetic demonstration data. Produces daily records across
    five market sectors over business days so moving averages (up to 90 days),
    rolling volatility, sector comparisons, seasonal patterns, and chronological
    forecast evaluation all have meaningful coverage.
    """
    rng = np.random.default_rng(seed)
    end_date = pd.Timestamp("2026-11-30")
    dates = pd.bdate_range(end=end_date, periods=num_days)

    sectors = {
        "Technology": {"base": 1480.0, "drift": 0.0011, "vol": 0.014, "vol_base": 4_200_000},
        "Healthcare": {"base": 1240.0, "drift": 0.0006, "vol": 0.010, "vol_base": 2_600_000},
        "Finance": {"base": 1150.0, "drift": 0.0005, "vol": 0.012, "vol_base": 3_300_000},
        "Energy": {"base": 980.0, "drift": 0.0003, "vol": 0.016, "vol_base": 2_900_000},
        "Consumer Goods": {"base": 1090.0, "drift": 0.0004, "vol": 0.009, "vol_base": 2_200_000},
    }

    # Shared market regime wave (bullish -> brief pullback -> recovery/bullish)
    t = np.linspace(0, 3.2 * np.pi, num_days)
    macro_wave = 0.0008 * np.sin(t) + 0.0004 * np.cos(0.5 * t)

    rows = []
    for sector_name, cfg in sectors.items():
        price = cfg["base"]
        for i, dt in enumerate(dates):
            shock = rng.normal(loc=cfg["drift"] + macro_wave[i], scale=cfg["vol"])
            # Subtle weekday effect for demonstration pattern detection
            if dt.dayofweek == 4:  # Friday slightly softer
                shock -= 0.0004
            elif dt.dayofweek == 0:  # Monday slightly stronger
                shock += 0.0003

            price = max(100.0, price * (1.0 + shock))
            volume_multiplier = 1.0 + min(abs(shock) * 18.0, 0.85) + rng.normal(0.0, 0.08)
            volume = int(max(100_000, cfg["vol_base"] * volume_multiplier))
            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "index_value": round(float(price), 2),
                    "volume": volume,
                    "sector": sector_name,
                }
            )

    df = pd.DataFrame(rows, columns=REQUIRED_MARKET_COLUMNS)
    return df


def generate_sample_news_data(
    num_days: int = 180,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate realistic synthetic financial news headlines paired with dates.

    Clearly labeled as synthetic demonstration data. Headlines vary across
    bullish, bearish, and neutral tones with AI, technology, energy, inflation,
    and earnings themes for VADER sentiment and TF-IDF keyword extraction.
    """
    rng = np.random.default_rng(seed)
    end_date = pd.Timestamp("2026-11-30")
    dates = pd.bdate_range(end=end_date, periods=num_days)

    positive_templates = [
        "AI semiconductor demand surges as technology stocks rally strongly",
        "Cloud computing and artificial intelligence drive record quarterly earnings growth",
        "Technology sector gains momentum amid strong enterprise AI adoption",
        "Healthcare innovation breakthrough lifts biotech market confidence",
        "Strong retail sales boost investor optimism across consumer goods stocks",
        "Financial institutions report solid profit margins and resilient credit growth",
        "Renewable energy expansion accelerates with major infrastructure investment",
        "Market sentiment improves as inflation cools and corporate guidance beats estimates",
        "AI automation startups attract surge in institutional venture funding",
        "Semiconductor exports climb sharply, lifting broader technology index",
    ]

    negative_templates = [
        "Supply chain disruption weighs on manufacturing and energy stocks",
        "Interest rate uncertainty triggers sharp selloff in high-growth equities",
        "Rising crude oil volatility pressures industrial profit forecasts",
        "Weak quarterly guidance dampens investor confidence in retail sector",
        "Regulatory scrutiny on major tech platforms sparks cautious market pullback",
        "Inflation concerns resurface, dragging financial and consumer benchmarks lower",
        "Slowing global trade volumes raise fears of sluggish industrial growth",
        "Elevated borrowing costs hurt commercial real estate and banking sentiment",
    ]

    neutral_templates = [
        "Central bank officials maintain steady policy stance ahead of quarterly review",
        "Market trading volume remains moderate as investors await earnings reports",
        "Analysts evaluate mixed economic indicators across major market sectors",
        "Energy and utilities trade sideways following weekly inventory report",
        "Institutional investors rebalance portfolios before month-end close",
        "Technology and healthcare leaders hold steady in quiet midweek session",
    ]

    sources = [
        "Synthetic Market Wire",
        "Demo Financial Times",
        "Alcott Sample News",
        "Simulated Global Markets",
        "Synthetic Tech Chronicle",
    ]

    rows = []
    for i, dt in enumerate(dates):
        # Generate 1 to 2 headlines per trading day
        n_articles = 2 if i % 2 == 0 else 1
        # Tilt sentiment slightly with the synthetic market cycle
        cycle = np.sin(i / 22.0)
        for _ in range(n_articles):
            roll = rng.random()
            if roll < 0.45 + 0.15 * cycle:
                headline = str(rng.choice(positive_templates))
            elif roll < 0.72:
                headline = str(rng.choice(neutral_templates))
            else:
                headline = str(rng.choice(negative_templates))

            rows.append(
                {
                    "date": dt.strftime("%Y-%m-%d"),
                    "headline": headline,
                    "source": str(rng.choice(sources)),
                }
            )

    df = pd.DataFrame(rows, columns=REQUIRED_NEWS_COLUMNS)
    return df


def save_sample_datasets(
    market_path: Path = SAMPLE_MARKET_PATH,
    news_path: Path = SAMPLE_NEWS_PATH,
) -> Tuple[Path, Path]:
    """Generate and persist synthetic sample CSV files to the data directory."""
    market_path.parent.mkdir(parents=True, exist_ok=True)
    news_path.parent.mkdir(parents=True, exist_ok=True)

    market_df = generate_sample_market_data()
    news_df = generate_sample_news_data()

    market_df.to_csv(market_path, index=False)
    news_df.to_csv(news_path, index=False)
    return market_path, news_path


def load_csv_file(file_source) -> pd.DataFrame:
    """Load a CSV from a file path or Streamlit UploadedFile with clear errors."""
    if file_source is None:
        raise ValueError("No CSV file was provided.")

    try:
        # Reset buffer if it is an uploaded file-like object
        if hasattr(file_source, "seek"):
            file_source.seek(0)
        df = pd.read_csv(file_source)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The uploaded CSV file is empty and contains no columns or rows.") from exc
    except pd.errors.ParserError as exc:
        raise ValueError(f"Could not parse the CSV file cleanly: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Unable to decode the CSV file as UTF-8. Please save it as UTF-8 CSV and retry."
        ) from exc
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"CSV file not found: {file_source}") from exc
    except Exception as exc:
        raise ValueError(f"Unexpected error while reading CSV file: {exc}") from exc

    if df.empty and len(df.columns) == 0:
        raise ValueError("The CSV file contains no data.")
    return df


def load_sample_data(regenerate_if_missing: bool = True) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load the synthetic sample market and news CSV datasets."""
    if regenerate_if_missing and (not SAMPLE_MARKET_PATH.exists() or not SAMPLE_NEWS_PATH.exists()):
        save_sample_datasets()

    market_df = load_csv_file(SAMPLE_MARKET_PATH)
    news_df = load_csv_file(SAMPLE_NEWS_PATH)
    return market_df, news_df
