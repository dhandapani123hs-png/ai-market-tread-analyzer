"""Rule-based automatic market insight generator grounded strictly in computed results."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd


def generate_market_insights(
    trend_summary: Dict[str, Any] | None = None,
    sentiment_summary: Dict[str, Any] | None = None,
    keywords_df: pd.DataFrame | None = None,
    sector_summary: Dict[str, Any] | None = None,
    pattern_summary: Dict[str, Any] | None = None,
    forecast_summary: Dict[str, Any] | None = None,
) -> List[Dict[str, str]]:
    """Build categorized market insights from actual analysis outputs.

    Categories: Trend, Sentiment, Sector, Pattern, Forecast.
    """
    insights: List[Dict[str, str]] = []

    # 1. Trend insights
    if trend_summary:
        cur_trend = trend_summary.get("current_trend", "Unknown")
        latest_idx = trend_summary.get("latest_index_value")
        ma30 = trend_summary.get("latest_ma_30")
        pct_diff = trend_summary.get("pct_vs_ma30")
        strength = trend_summary.get("trend_strength", "Unavailable")

        if cur_trend != "Unknown" and ma30 is not None and pct_diff is not None:
            insights.append(
                {
                    "category": "Trend",
                    "title": f"Current Market Trend is {cur_trend}",
                    "detail": (
                        f"The latest index value ({latest_idx:,.2f}) is {pct_diff:+.2f}% relative to "
                        f"the 30-day moving average ({ma30:,.2f}), indicating a {strength.lower()} "
                        f"{cur_trend.lower()} posture."
                    ),
                }
            )
        else:
            insights.append(
                {
                    "category": "Trend",
                    "title": "Insufficient History for 30-Day Trend Classification",
                    "detail": (
                        f"Only {trend_summary.get('total_trading_days', 0)} trading days are present. "
                        "At least 30 days are required to compute MA_30 and classify Bullish/Bearish/Neutral."
                    ),
                }
            )

        vol_val = trend_summary.get("current_volatility_30") or trend_summary.get("overall_volatility")
        vol_level = trend_summary.get("volatility_level", "Unavailable")
        if vol_val is not None:
            insights.append(
                {
                    "category": "Trend",
                    "title": f"Market Volatility is {vol_level}",
                    "detail": (
                        f"Measured daily return standard deviation is {vol_val:.3f}% "
                        f"({trend_summary.get('ma_alignment', '')})."
                    ),
                }
            )

    # 2. Sentiment insights
    if sentiment_summary:
        overall_sent = sentiment_summary.get("overall_sentiment", "Neutral")
        avg_comp = sentiment_summary.get("average_compound", 0.0)
        dist = sentiment_summary.get("distribution", {})
        pos_pct = dist.get("Positive", {}).get("percentage", 0.0)
        neg_pct = dist.get("Negative", {}).get("percentage", 0.0)

        insights.append(
            {
                "category": "Sentiment",
                "title": f"Overall News Sentiment is {overall_sent}",
                "detail": (
                    f"Mean VADER compound score across {sentiment_summary.get('total_headlines', 0)} "
                    f"headlines is {avg_comp:+.4f} ({pos_pct:.1f}% Positive vs. {neg_pct:.1f}% Negative)."
                ),
            }
        )

    if keywords_df is not None and not keywords_df.empty:
        top_terms = keywords_df["keyword"].head(5).tolist()
        insights.append(
            {
                "category": "Sentiment",
                "title": "Top Trending News Keywords Identified",
                "detail": (
                    f"TF-IDF analysis highlights '{', '.join(top_terms)}' among the most "
                    f"prominent terms in recent headlines (top score: "
                    f"{keywords_df.iloc[0]['avg_tfidf_score']:.4f})."
                ),
            }
        )

    # 3. Sector insights
    if sector_summary:
        best_sec = sector_summary.get("best_sector")
        best_val = sector_summary.get("best_sector_avg_index")
        low_sec = sector_summary.get("lowest_sector")
        low_val = sector_summary.get("lowest_sector_avg_index")
        high_vol_sec = sector_summary.get("highest_volume_sector")

        insights.append(
            {
                "category": "Sector",
                "title": f"{best_sec} Records Highest Average Index Value",
                "detail": (
                    f"Across {sector_summary.get('sector_count', 0)} sectors, {best_sec} averages "
                    f"{best_val:,.2f} compared to {low_sec} at {low_val:,.2f}. "
                    f"Highest average trading volume appears in {high_vol_sec}."
                ),
            }
        )

    # 4. Pattern insights
    if pattern_summary and pattern_summary.get("has_sufficient_data"):
        best_wd = pattern_summary.get("best_weekday")
        best_wd_ret = pattern_summary.get("best_weekday_return")
        worst_wd = pattern_summary.get("worst_weekday")
        worst_wd_ret = pattern_summary.get("worst_weekday_return")
        best_mo = pattern_summary.get("best_month")
        best_mo_ret = pattern_summary.get("best_month_return")
        worst_mo = pattern_summary.get("worst_month")
        worst_mo_ret = pattern_summary.get("worst_month_return")

        insights.append(
            {
                "category": "Pattern",
                "title": f"Strongest Weekday: {best_wd} | Strongest Month: {best_mo}",
                "detail": (
                    f"{best_wd} shows the highest average daily return ({best_wd_ret:+.4f}%), while "
                    f"{worst_wd} shows the lowest ({worst_wd_ret:+.4f}%). Monthly averages peak in "
                    f"{best_mo} ({best_mo_ret:+.4f}%) and dip in {worst_mo} ({worst_mo_ret:+.4f}%)."
                ),
            }
        )

    # 5. Forecast insights
    if forecast_summary:
        direction = forecast_summary.get("forecast_direction", "Flat")
        pct_chg = forecast_summary.get("predicted_pct_change", 0.0)
        horizon = forecast_summary.get("selected_horizon", 30)
        end_idx = forecast_summary.get("forecast_end_index")
        mae = forecast_summary.get("holdout_mae")
        r2 = forecast_summary.get("holdout_r2")

        metric_note = (
            f"Chronological holdout MAE is {mae:.2f} (R² = {r2:.4f})."
            if mae is not None and r2 is not None
            else "Chronological holdout metrics are unavailable due to short series length."
        )

        insights.append(
            {
                "category": "Forecast",
                "title": f"{horizon}-Day Linear Forecast Suggests {direction} Movement",
                "detail": (
                    f"Projected index reaches {end_idx:,.2f} ({pct_chg:+.2f}%) over {horizon} "
                    f"business days. {metric_note} Treat as a basic linear trend baseline only."
                ),
            }
        )

    return insights
