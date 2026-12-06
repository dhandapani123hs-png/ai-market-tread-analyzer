"""Data validation, cleaning, and preprocessing for market and news DataFrames."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd

from modules.data_loader import REQUIRED_MARKET_COLUMNS, REQUIRED_NEWS_COLUMNS


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace and normalize column names to lowercase."""
    cleaned = df.copy()
    cleaned.columns = [str(col).strip().lower() for col in cleaned.columns]
    return cleaned


def validate_required_columns(df: pd.DataFrame, required_columns: List[str], dataset_name: str) -> None:
    """Ensure all required columns are present; raise a descriptive error otherwise."""
    if df is None or len(df.columns) == 0:
        raise ValueError(f"{dataset_name} dataset is empty or has no headers.")

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(
            f"{dataset_name} dataset is missing required column(s): {', '.join(missing)}. "
            f"Expected columns: {', '.join(required_columns)}. "
            f"Found columns: {', '.join(df.columns.tolist())}."
        )


def preprocess_market_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate, clean, deduplicate, and sort a market dataset.

    Returns:
        Tuple of (cleaned DataFrame, preprocessing summary metadata).
    """
    if raw_df is None:
        raise ValueError("Market dataset cannot be None.")

    df = _normalize_columns(raw_df)
    validate_required_columns(df, REQUIRED_MARKET_COLUMNS, "Market")

    if df.empty:
        raise ValueError("Market dataset has headers but 0 rows of data.")

    initial_rows = len(df)
    missing_before = {col: int(df[col].isna().sum()) for col in REQUIRED_MARKET_COLUMNS}

    # Parse dates cleanly and track invalid date entries
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(df["date"].isna().sum())
    if invalid_dates == initial_rows:
        raise ValueError(
            "All values in the market 'date' column failed to parse as valid dates. "
            "Use standard formats such as YYYY-MM-DD."
        )

    # Convert numeric columns safely
    df["index_value"] = pd.to_numeric(df["index_value"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")
    df["sector"] = df["sector"].astype(str).where(df["sector"].notna(), "Unknown").str.strip()
    df.loc[df["sector"] == "", "sector"] = "Unknown"

    # Drop rows without valid date or index_value (cannot be analyzed meaningfully)
    before_drop_critical = len(df)
    df = df.dropna(subset=["date", "index_value"]).copy()
    dropped_critical = before_drop_critical - len(df)

    if df.empty:
        raise ValueError(
            "No valid market records remain after removing rows with invalid dates or missing index values."
        )

    # Handle missing volume with median (or 0 if all volumes are missing)
    missing_volumes = int(df["volume"].isna().sum())
    if missing_volumes > 0:
        median_vol = df["volume"].median()
        fill_val = 0.0 if pd.isna(median_vol) else float(median_vol)
        df["volume"] = df["volume"].fillna(fill_val)

    # Remove exact duplicate records
    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before_dedup - len(df)

    # Sort chronologically
    df = df.sort_values(by=["date", "sector"], ascending=[True, True]).reset_index(drop=True)

    summary = {
        "dataset": "Market",
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "columns": list(df.columns),
        "missing_before": missing_before,
        "invalid_dates_removed": invalid_dates,
        "dropped_invalid_rows": dropped_critical,
        "missing_volumes_imputed": missing_volumes,
        "duplicates_removed": duplicates_removed,
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "unique_dates": int(df["date"].nunique()),
        "sectors": sorted(df["sector"].unique().tolist()),
    }
    return df, summary


def preprocess_news_data(raw_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Validate, clean, deduplicate, and sort a news dataset.

    Returns:
        Tuple of (cleaned DataFrame, preprocessing summary metadata).
    """
    if raw_df is None:
        raise ValueError("News dataset cannot be None.")

    df = _normalize_columns(raw_df)
    validate_required_columns(df, REQUIRED_NEWS_COLUMNS, "News")

    if df.empty:
        raise ValueError("News dataset has headers but 0 rows of data.")

    initial_rows = len(df)
    missing_before = {col: int(df[col].isna().sum()) for col in REQUIRED_NEWS_COLUMNS}

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    invalid_dates = int(df["date"].isna().sum())
    if invalid_dates == initial_rows:
        raise ValueError(
            "All values in the news 'date' column failed to parse as valid dates. "
            "Use standard formats such as YYYY-MM-DD."
        )

    # Clean headline and source text
    df["headline"] = df["headline"].where(df["headline"].notna(), "").astype(str).str.strip()
    df.loc[df["headline"] == "", "headline"] = pd.NA

    df["source"] = df["source"].where(df["source"].notna(), "Unknown").astype(str).str.strip()
    df.loc[df["source"] == "", "source"] = "Unknown"

    before_drop_critical = len(df)
    df = df.dropna(subset=["date", "headline"]).copy()
    dropped_critical = before_drop_critical - len(df)

    if df.empty:
        raise ValueError(
            "No valid news records remain after removing rows with invalid dates or empty headlines."
        )

    before_dedup = len(df)
    df = df.drop_duplicates().copy()
    duplicates_removed = before_dedup - len(df)

    df = df.sort_values(by="date", ascending=True).reset_index(drop=True)

    summary = {
        "dataset": "News",
        "initial_rows": initial_rows,
        "final_rows": len(df),
        "columns": list(df.columns),
        "missing_before": missing_before,
        "invalid_dates_removed": invalid_dates,
        "dropped_invalid_rows": dropped_critical,
        "duplicates_removed": duplicates_removed,
        "date_min": df["date"].min(),
        "date_max": df["date"].max(),
        "unique_dates": int(df["date"].nunique()),
        "sources": sorted(df["source"].unique().tolist()),
    }
    return df, summary


def prepare_daily_market_series(market_df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean daily-aggregated market series sorted by date.

    If the dataset contains multiple sectors per date, index_value is averaged
    across rows for that date and volume is summed so daily return, moving
    averages, forecasting, and pattern detection operate on a true daily series.
    """
    if market_df is None or market_df.empty:
        raise ValueError("Cannot build daily market series from an empty dataset.")

    df = market_df.copy()
    df["date"] = pd.to_datetime(df["date"])

    if df["date"].duplicated().any():
        daily = (
            df.groupby("date", as_index=False)
            .agg(
                index_value=("index_value", "mean"),
                volume=("volume", "sum"),
                sector_count=("sector", "nunique"),
            )
            .sort_values("date")
            .reset_index(drop=True)
        )
        daily["aggregated_multi_sector"] = True
    else:
        daily = df.sort_values("date").reset_index(drop=True)
        daily["sector_count"] = 1
        daily["aggregated_multi_sector"] = False

    return daily
