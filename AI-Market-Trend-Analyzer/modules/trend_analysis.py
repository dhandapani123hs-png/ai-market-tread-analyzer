"""Market trend detection, moving averages, daily returns, and rolling volatility."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from modules.data_preprocessing import prepare_daily_market_series


def classify_trend_row(index_value: float, ma_30: float) -> str:
    """Classify market trend relative to the 30-day moving average."""
    if pd.isna(ma_30) or ma_30 == 0 or pd.isna(index_value):
        return "Unknown"
    if index_value > ma_30 * 1.02:
        return "Bullish"
    if index_value < ma_30 * 0.98:
        return "Bearish"
    return "Neutral"


def _classify_volatility_level(vol: float | None) -> str:
    """Provide a descriptive volatility label based on daily return std (%)."""
    if vol is None or pd.isna(vol):
        return "Unavailable"
    if vol >= 2.0:
        return "High"
    if vol >= 1.0:
        return "Moderate"
    return "Low"


def _classify_trend_strength(pct_diff_ma30: float | None) -> str:
    """Describe trend strength from absolute percentage distance to MA_30."""
    if pct_diff_ma30 is None or pd.isna(pct_diff_ma30):
        return "Unavailable"
    abs_diff = abs(pct_diff_ma30)
    if abs_diff >= 5.0:
        return "Strong"
    if abs_diff >= 2.0:
        return "Moderate"
    return "Weak"


def analyze_market_trends(market_df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute moving averages, daily returns, rolling volatility, and trend labels.

    Args:
        market_df: Preprocessed market DataFrame containing date and index_value.

    Returns:
        Tuple of (daily trend DataFrame, summary dictionary).
    """
    daily = prepare_daily_market_series(market_df)

    daily["MA_7"] = daily["index_value"].rolling(window=7, min_periods=7).mean()
    daily["MA_30"] = daily["index_value"].rolling(window=30, min_periods=30).mean()
    daily["MA_90"] = daily["index_value"].rolling(window=90, min_periods=90).mean()

    daily["daily_return"] = daily["index_value"].pct_change() * 100.0
    daily["volatility_30"] = daily["daily_return"].rolling(window=30, min_periods=30).std()

    daily["trend"] = [
        classify_trend_row(idx_val, ma30_val)
        for idx_val, ma30_val in zip(daily["index_value"], daily["MA_30"])
    ]
    daily["pct_vs_ma30"] = np.where(
        daily["MA_30"].notna() & (daily["MA_30"] != 0),
        ((daily["index_value"] - daily["MA_30"]) / daily["MA_30"]) * 100.0,
        np.nan,
    )

    latest = daily.iloc[-1]
    latest_index = float(latest["index_value"])
    latest_ma7 = None if pd.isna(latest["MA_7"]) else float(latest["MA_7"])
    latest_ma30 = None if pd.isna(latest["MA_30"]) else float(latest["MA_30"])
    latest_ma90 = None if pd.isna(latest["MA_90"]) else float(latest["MA_90"])
    latest_return = None if pd.isna(latest["daily_return"]) else float(latest["daily_return"])
    current_vol_30 = None if pd.isna(latest["volatility_30"]) else float(latest["volatility_30"])
    overall_vol = (
        None
        if daily["daily_return"].dropna().empty
        else float(daily["daily_return"].dropna().std())
    )
    pct_vs_ma30 = None if pd.isna(latest["pct_vs_ma30"]) else float(latest["pct_vs_ma30"])

    # Trend distribution
    counts = daily["trend"].value_counts().to_dict()
    total_days = len(daily)
    distribution = {
        label: {
            "count": int(counts.get(label, 0)),
            "percentage": round((counts.get(label, 0) / total_days) * 100.0, 2) if total_days else 0.0,
        }
        for label in ["Bullish", "Neutral", "Bearish", "Unknown"]
        if counts.get(label, 0) > 0
    }

    if latest_ma7 is not None and latest_ma30 is not None:
        ma_spread_pct = ((latest_ma7 - latest_ma30) / latest_ma30) * 100.0
        ma_alignment = "Bullish Crossover (MA_7 > MA_30)" if latest_ma7 > latest_ma30 else "Bearish Alignment (MA_7 <= MA_30)"
    else:
        ma_spread_pct = None
        ma_alignment = "Insufficient data for MA_7 vs MA_30 comparison"

    effective_vol = current_vol_30 if current_vol_30 is not None else overall_vol

    summary = {
        "total_trading_days": int(total_days),
        "aggregated_multi_sector": bool(daily["aggregated_multi_sector"].iloc[0]),
        "latest_date": latest["date"],
        "latest_index_value": round(latest_index, 2),
        "latest_ma_7": None if latest_ma7 is None else round(latest_ma7, 2),
        "latest_ma_30": None if latest_ma30 is None else round(latest_ma30, 2),
        "latest_ma_90": None if latest_ma90 is None else round(latest_ma90, 2),
        "latest_daily_return": None if latest_return is None else round(latest_return, 3),
        "current_volatility_30": None if current_vol_30 is None else round(current_vol_30, 3),
        "overall_volatility": None if overall_vol is None else round(overall_vol, 3),
        "volatility_level": _classify_volatility_level(effective_vol),
        "current_trend": str(latest["trend"]),
        "pct_vs_ma30": None if pct_vs_ma30 is None else round(pct_vs_ma30, 2),
        "trend_strength": _classify_trend_strength(pct_vs_ma30),
        "ma_spread_pct": None if ma_spread_pct is None else round(ma_spread_pct, 2),
        "ma_alignment": ma_alignment,
        "trend_distribution": distribution,
        "avg_daily_return": (
            None
            if daily["daily_return"].dropna().empty
            else round(float(daily["daily_return"].dropna().mean()), 4)
        ),
    }
    return daily, summary
