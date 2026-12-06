"""Recurring calendar and extreme-day market pattern detection."""

from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from scipy import stats

from modules.data_preprocessing import prepare_daily_market_series

WEEKDAY_ORDER = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

MONTH_ORDER = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]


def detect_market_patterns(market_df: pd.DataFrame) -> Dict[str, Any]:
    """Identify best/worst trading days and average daily returns by weekday and month.

    Handles short or sparse datasets gracefully without crashing.
    """
    daily = prepare_daily_market_series(market_df)
    daily["daily_return"] = daily["index_value"].pct_change() * 100.0
    returns_df = daily.dropna(subset=["daily_return"]).copy()

    if returns_df.empty:
        return {
            "has_sufficient_data": False,
            "message": (
                "Insufficient data for pattern detection. At least 2 distinct trading days "
                "are required to compute daily returns."
            ),
            "best_days": pd.DataFrame(),
            "worst_days": pd.DataFrame(),
            "weekday_returns": pd.DataFrame(),
            "monthly_returns": pd.DataFrame(),
            "best_weekday": None,
            "best_weekday_return": None,
            "worst_weekday": None,
            "worst_weekday_return": None,
            "best_month": None,
            "best_month_return": None,
            "worst_month": None,
            "worst_month_return": None,
            "return_stats": {},
        }

    returns_df["weekday"] = returns_df["date"].dt.day_name()
    returns_df["month"] = returns_df["date"].dt.month_name()

    top_n = min(5, len(returns_df))
    best_days = (
        returns_df.sort_values(by="daily_return", ascending=False)
        .head(top_n)[["date", "index_value", "daily_return", "volume"]]
        .reset_index(drop=True)
    )
    best_days["daily_return"] = best_days["daily_return"].round(3)
    best_days["index_value"] = best_days["index_value"].round(2)

    worst_days = (
        returns_df.sort_values(by="daily_return", ascending=True)
        .head(top_n)[["date", "index_value", "daily_return", "volume"]]
        .reset_index(drop=True)
    )
    worst_days["daily_return"] = worst_days["daily_return"].round(3)
    worst_days["index_value"] = worst_days["index_value"].round(2)

    # Weekday aggregation in calendar order
    weekday_returns = (
        returns_df.groupby("weekday", as_index=False)
        .agg(
            avg_daily_return=("daily_return", "mean"),
            trading_days=("daily_return", "count"),
        )
    )
    weekday_returns["weekday"] = pd.Categorical(
        weekday_returns["weekday"], categories=WEEKDAY_ORDER, ordered=True
    )
    weekday_returns = weekday_returns.sort_values("weekday").reset_index(drop=True)
    weekday_returns["weekday"] = weekday_returns["weekday"].astype(str)
    weekday_returns["avg_daily_return"] = weekday_returns["avg_daily_return"].round(4)

    best_wd_row = weekday_returns.sort_values(by="avg_daily_return", ascending=False).iloc[0]
    worst_wd_row = weekday_returns.sort_values(by="avg_daily_return", ascending=True).iloc[0]

    # Monthly aggregation in calendar order
    monthly_returns = (
        returns_df.groupby("month", as_index=False)
        .agg(
            avg_daily_return=("daily_return", "mean"),
            trading_days=("daily_return", "count"),
        )
    )
    monthly_returns["month"] = pd.Categorical(
        monthly_returns["month"], categories=MONTH_ORDER, ordered=True
    )
    monthly_returns = monthly_returns.sort_values("month").reset_index(drop=True)
    monthly_returns["month"] = monthly_returns["month"].astype(str)
    monthly_returns["avg_daily_return"] = monthly_returns["avg_daily_return"].round(4)

    best_mo_row = monthly_returns.sort_values(by="avg_daily_return", ascending=False).iloc[0]
    worst_mo_row = monthly_returns.sort_values(by="avg_daily_return", ascending=True).iloc[0]

    ret_vals = returns_df["daily_return"].to_numpy(dtype=float)
    return_stats = {
        "observations": int(len(ret_vals)),
        "mean_return": round(float(ret_vals.mean()), 4),
        "std_return": round(float(ret_vals.std(ddof=1)), 4) if len(ret_vals) > 1 else 0.0,
        "skewness": round(float(stats.skew(ret_vals)), 4) if len(ret_vals) >= 3 else None,
    }

    return {
        "has_sufficient_data": True,
        "message": (
            f"Pattern detection computed across {len(returns_df)} trading return observations."
        ),
        "best_days": best_days,
        "worst_days": worst_days,
        "weekday_returns": weekday_returns,
        "monthly_returns": monthly_returns,
        "best_weekday": str(best_wd_row["weekday"]),
        "best_weekday_return": float(best_wd_row["avg_daily_return"]),
        "worst_weekday": str(worst_wd_row["weekday"]),
        "worst_weekday_return": float(worst_wd_row["avg_daily_return"]),
        "best_month": str(best_mo_row["month"]),
        "best_month_return": float(best_mo_row["avg_daily_return"]),
        "worst_month": str(worst_mo_row["month"]),
        "worst_month_return": float(worst_mo_row["avg_daily_return"]),
        "return_stats": return_stats,
    }
