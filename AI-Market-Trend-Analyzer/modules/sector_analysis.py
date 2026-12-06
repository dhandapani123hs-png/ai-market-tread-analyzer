"""Sector performance analysis across market index values and trading volumes."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import pandas as pd

SECTOR_DESCRIPTIVE_NOTE = (
    "Note: Sector rankings above are descriptive summaries of the supplied index values "
    "and trading volumes. Absolute index levels depend on how each sector's index is scaled "
    "in the dataset rather than representing guaranteed future returns."
)


def analyze_sector_performance(market_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Aggregate market metrics by sector and identify highest/lowest performing sectors.

    Args:
        market_df: Preprocessed market DataFrame with 'sector', 'index_value', and 'volume'.

    Returns:
        Tuple of (sector summary DataFrame, sector insights dictionary).
    """
    if market_df is None or market_df.empty:
        raise ValueError("Cannot analyze sector performance on an empty market dataset.")

    df = market_df.copy()
    if "sector" not in df.columns:
        raise ValueError("Market dataset must contain a 'sector' column for sector analysis.")

    grouped = (
        df.groupby("sector", as_index=False)
        .agg(
            avg_index_value=("index_value", "mean"),
            std_dev=("index_value", "std"),
            min_value=("index_value", "min"),
            max_value=("index_value", "max"),
            avg_volume=("volume", "mean"),
            record_count=("index_value", "count"),
        )
        .sort_values(by="avg_index_value", ascending=False)
        .reset_index(drop=True)
    )

    grouped["std_dev"] = grouped["std_dev"].fillna(0.0)
    for col in ["avg_index_value", "std_dev", "min_value", "max_value", "avg_volume"]:
        grouped[col] = grouped[col].round(2)

    best_row = grouped.iloc[0]
    lowest_row = grouped.iloc[-1]

    summary = {
        "sector_count": int(len(grouped)),
        "best_sector": str(best_row["sector"]),
        "best_sector_avg_index": float(best_row["avg_index_value"]),
        "best_sector_avg_volume": float(best_row["avg_volume"]),
        "lowest_sector": str(lowest_row["sector"]),
        "lowest_sector_avg_index": float(lowest_row["avg_index_value"]),
        "lowest_sector_avg_volume": float(lowest_row["avg_volume"]),
        "highest_volume_sector": str(
            grouped.sort_values(by="avg_volume", ascending=False).iloc[0]["sector"]
        ),
        "most_volatile_sector": str(
            grouped.sort_values(by="std_dev", ascending=False).iloc[0]["sector"]
        ),
        "explanatory_note": SECTOR_DESCRIPTIVE_NOTE,
    }
    return grouped, summary
