"""Market trend forecasting using Scikit-learn LinearRegression and chronological holdout evaluation."""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

from modules.data_preprocessing import prepare_daily_market_series

FORECAST_DISCLAIMER = (
    "Disclaimer: This forecast uses a basic Linear Regression model trained on calendar/time "
    "features (day_num, month, day_of_week). It is intended strictly as a baseline demonstration "
    "and is NOT a guarantee or financial advice for future market performance."
)


def _build_date_features(dates: pd.Series, origin_date: pd.Timestamp) -> pd.DataFrame:
    """Create day_num, month, and day_of_week features from a datetime Series."""
    dt = pd.to_datetime(dates)
    return pd.DataFrame(
        {
            "day_num": (dt - origin_date).dt.days.astype(int),
            "month": dt.dt.month.astype(int),
            "day_of_week": dt.dt.day_of_week.astype(int),
        }
    )


def _classify_direction(pct_change: float) -> str:
    """Classify predicted percentage change into Upward, Downward, or Flat."""
    if pct_change > 0.2:
        return "Upward"
    if pct_change < -0.2:
        return "Downward"
    return "Flat"


def forecast_market_trend(
    market_df: pd.DataFrame,
    horizon_days: int = 30,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Train LinearRegression on historical daily index values and forecast future days.

    Evaluates predictive performance using a chronological 80/20 holdout split
    instead of relying on training-set metrics.

    Args:
        market_df: Preprocessed market DataFrame.
        horizon_days: Future business-day forecast horizon (e.g., 7, 15, or 30).

    Returns:
        Tuple of (forecast DataFrame, evaluation & forecast summary dictionary).
    """
    daily = prepare_daily_market_series(market_df)
    n_rows = len(daily)

    if n_rows < 3:
        raise ValueError(
            f"At least 3 distinct trading days are required for linear forecasting, found {n_rows}."
        )

    horizon_days = max(1, int(horizon_days))
    origin_date = daily["date"].min()
    X_all = _build_date_features(daily["date"], origin_date)
    y_all = daily["index_value"].astype(float).values

    # Chronological holdout evaluation (80% earliest -> train, 20% latest -> test)
    holdout_df = pd.DataFrame()
    mae_holdout: float | None = None
    r2_holdout: float | None = None
    evaluation_note = ""

    if n_rows >= 10:
        split_idx = max(5, int(np.floor(n_rows * 0.8)))
        if split_idx >= n_rows - 1:
            split_idx = n_rows - 2

        X_train, X_test = X_all.iloc[:split_idx], X_all.iloc[split_idx:]
        y_train, y_test = y_all[:split_idx], y_all[split_idx:]

        eval_model = LinearRegression()
        eval_model.fit(X_train, y_train)
        y_pred_test = eval_model.predict(X_test)

        mae_holdout = float(mean_absolute_error(y_test, y_pred_test))
        r2_holdout = float(r2_score(y_test, y_pred_test))

        holdout_df = pd.DataFrame(
            {
                "date": daily["date"].iloc[split_idx:].values,
                "actual_index": y_test,
                "predicted_index": np.round(y_pred_test, 2),
            }
        )
        evaluation_note = (
            f"Evaluated chronologically on the most recent {len(X_test)} trading days "
            f"(out-of-sample holdout) after training on the earliest {len(X_train)} days."
        )
    else:
        evaluation_note = (
            f"Only {n_rows} trading days available; at least 10 days are required for a "
            "chronological holdout split. Holdout MAE and R² are reported as unavailable."
        )

    # Fit final LinearRegression on full historical data for forward projection
    final_model = LinearRegression()
    final_model.fit(X_all, y_all)

    last_date = daily["date"].max()
    last_actual = float(daily["index_value"].iloc[-1])

    # Generate multi-horizon predictions (7, 15, 30) plus requested horizon
    max_horizon = max(30, horizon_days)
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=max_horizon)
    X_future = _build_date_features(pd.Series(future_dates), origin_date)
    future_preds = final_model.predict(X_future)

    full_forecast_df = pd.DataFrame(
        {
            "date": future_dates,
            "forecast_index": np.round(future_preds, 2),
        }
    )

    horizon_summaries = {}
    for h in [7, 15, 30]:
        end_val = float(full_forecast_df.iloc[h - 1]["forecast_index"])
        pct_chg = ((end_val - last_actual) / last_actual) * 100.0 if last_actual else 0.0
        horizon_summaries[h] = {
            "horizon_days": h,
            "target_date": full_forecast_df.iloc[h - 1]["date"],
            "predicted_index": round(end_val, 2),
            "predicted_pct_change": round(pct_chg, 2),
            "direction": _classify_direction(pct_chg),
        }

    selected_forecast_df = full_forecast_df.iloc[:horizon_days].copy().reset_index(drop=True)
    selected_end_val = float(selected_forecast_df.iloc[-1]["forecast_index"])
    selected_pct_chg = (
        ((selected_end_val - last_actual) / last_actual) * 100.0 if last_actual else 0.0
    )

    summary = {
        "model_name": "Scikit-learn LinearRegression",
        "features": ["day_num", "month", "day_of_week"],
        "historical_days": int(n_rows),
        "last_historical_date": last_date,
        "last_actual_index": round(last_actual, 2),
        "selected_horizon": horizon_days,
        "forecast_end_date": selected_forecast_df.iloc[-1]["date"],
        "forecast_end_index": round(selected_end_val, 2),
        "predicted_pct_change": round(selected_pct_chg, 2),
        "forecast_direction": _classify_direction(selected_pct_chg),
        "holdout_mae": None if mae_holdout is None else round(mae_holdout, 3),
        "holdout_r2": None if r2_holdout is None else round(r2_holdout, 4),
        "holdout_df": holdout_df,
        "evaluation_note": evaluation_note,
        "horizon_summaries": horizon_summaries,
        "historical_df": daily[["date", "index_value"]].copy(),
        "disclaimer": FORECAST_DISCLAIMER,
    }
    return selected_forecast_df, summary
