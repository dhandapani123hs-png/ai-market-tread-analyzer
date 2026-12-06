"""Plotly interactive charts and Matplotlib export utilities for the dashboard."""

from __future__ import annotations

from io import BytesIO
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg as FigureCanvas
from matplotlib.figure import Figure
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

PALETTE = {
    "primary": "#38BDF8",
    "ma7": "#F59E0B",
    "ma30": "#A855F7",
    "ma90": "#10B981",
    "bullish": "#22C55E",
    "bearish": "#EF4444",
    "neutral": "#94A3B8",
    "forecast": "#F97316",
}


def _apply_layout(fig: go.Figure, title: str, xaxis_title: str = "", yaxis_title: str = "") -> go.Figure:
    """Apply consistent responsive dark-friendly Plotly layout."""
    fig.update_layout(
        title=title,
        xaxis_title=xaxis_title,
        yaxis_title=yaxis_title,
        template="plotly_dark",
        hovermode="x unified",
        margin=dict(l=40, r=25, t=55, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(15,23,42,0.45)",
    )
    return fig


def plot_moving_averages(trend_df: pd.DataFrame) -> go.Figure:
    """Plot index value alongside MA_7, MA_30, and MA_90."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=trend_df["date"],
            y=trend_df["index_value"],
            mode="lines",
            name="Index Value",
            line=dict(color=PALETTE["primary"], width=2.3),
        )
    )
    for col, label, color in [
        ("MA_7", "MA 7", PALETTE["ma7"]),
        ("MA_30", "MA 30", PALETTE["ma30"]),
        ("MA_90", "MA 90", PALETTE["ma90"]),
    ]:
        if col in trend_df.columns and trend_df[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=trend_df["date"],
                    y=trend_df[col],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.8, dash="dot" if col == "MA_90" else "solid"),
                )
            )
    return _apply_layout(fig, "Market Index & Moving Averages", "Date", "Index Value")


def plot_daily_returns(trend_df: pd.DataFrame) -> go.Figure:
    """Plot daily percentage returns as a directional bar chart."""
    ret_df = trend_df.dropna(subset=["daily_return"]).copy()
    colors = [PALETTE["bullish"] if val >= 0 else PALETTE["bearish"] for val in ret_df["daily_return"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=ret_df["date"],
                y=ret_df["daily_return"],
                marker_color=colors,
                name="Daily Return (%)",
            )
        ]
    )
    return _apply_layout(fig, "Daily Market Returns (%)", "Date", "Daily Return (%)")


def plot_volatility(trend_df: pd.DataFrame) -> go.Figure:
    """Plot 30-day rolling volatility of daily returns."""
    vol_df = trend_df.dropna(subset=["volatility_30"]).copy()
    fig = go.Figure(
        data=[
            go.Scatter(
                x=vol_df["date"],
                y=vol_df["volatility_30"],
                mode="lines",
                fill="tozeroy",
                name="30-Day Volatility (%)",
                line=dict(color="#F43F5E", width=2),
            )
        ]
    )
    return _apply_layout(fig, "30-Day Rolling Market Volatility", "Date", "Std Dev of Returns (%)")


def plot_trend_distribution(trend_summary: Dict[str, Any]) -> go.Figure:
    """Plot distribution of Bullish, Bearish, Neutral, and Unknown days."""
    dist = trend_summary.get("trend_distribution", {})
    labels = list(dist.keys())
    counts = [dist[k]["count"] for k in labels]
    color_map = {
        "Bullish": PALETTE["bullish"],
        "Bearish": PALETTE["bearish"],
        "Neutral": PALETTE["neutral"],
        "Unknown": "#64748B",
    }
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=counts,
                hole=0.45,
                marker=dict(colors=[color_map.get(lbl, "#38BDF8") for lbl in labels]),
            )
        ]
    )
    return _apply_layout(fig, "Market Trend Regime Distribution")


def plot_sentiment_distribution(sentiment_summary: Dict[str, Any]) -> go.Figure:
    """Plot Positive, Neutral, and Negative headline distribution."""
    dist = sentiment_summary.get("distribution", {})
    labels = ["Positive", "Neutral", "Negative"]
    counts = [dist.get(lbl, {}).get("count", 0) for lbl in labels]
    colors = [PALETTE["bullish"], PALETTE["neutral"], PALETTE["bearish"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=labels,
                y=counts,
                marker_color=colors,
                text=counts,
                textposition="auto",
                name="Headlines",
            )
        ]
    )
    return _apply_layout(fig, "Headline Sentiment Distribution", "Sentiment Class", "Headline Count")


def plot_sentiment_timeline(daily_sentiment_df: pd.DataFrame) -> go.Figure:
    """Plot average daily VADER compound sentiment over time."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=daily_sentiment_df["date"],
            y=daily_sentiment_df["avg_compound"],
            mode="lines+markers",
            name="Mean Compound Score",
            line=dict(color=PALETTE["primary"], width=2),
            marker=dict(size=5),
        )
    )
    fig.add_hline(y=0.05, line_dash="dash", line_color=PALETTE["bullish"], annotation_text="Positive (+0.05)")
    fig.add_hline(y=-0.05, line_dash="dash", line_color=PALETTE["bearish"], annotation_text="Negative (-0.05)")
    return _apply_layout(fig, "News Sentiment Timeline", "Date", "VADER Compound Score")


def plot_top_keywords(keywords_df: pd.DataFrame) -> go.Figure:
    """Plot horizontal bar chart of top TF-IDF keywords."""
    ordered = keywords_df.sort_values(by="avg_tfidf_score", ascending=True)
    fig = px.bar(
        ordered,
        x="avg_tfidf_score",
        y="keyword",
        orientation="h",
        text="avg_tfidf_score",
        color="avg_tfidf_score",
        color_continuous_scale="Blues",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_coloraxes(showscale=False)
    return _apply_layout(fig, "Top Trending Keywords (Average TF-IDF)", "Average TF-IDF Score", "Keyword")


def plot_forecast(
    historical_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    holdout_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Plot historical index values, optional chronological holdout predictions, and future forecast."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=historical_df["date"],
            y=historical_df["index_value"],
            mode="lines",
            name="Historical Index",
            line=dict(color=PALETTE["primary"], width=2.2),
        )
    )
    if holdout_df is not None and not holdout_df.empty:
        fig.add_trace(
            go.Scatter(
                x=holdout_df["date"],
                y=holdout_df["predicted_index"],
                mode="lines",
                name="Holdout Evaluation Fit",
                line=dict(color="#A855F7", width=2, dash="dash"),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["date"],
            y=forecast_df["forecast_index"],
            mode="lines+markers",
            name="Future Linear Forecast",
            line=dict(color=PALETTE["forecast"], width=2.5),
            marker=dict(size=5),
        )
    )
    return _apply_layout(fig, "Historical Index & Linear Trend Forecast", "Date", "Index Value")


def plot_sector_comparison(sector_df: pd.DataFrame) -> go.Figure:
    """Plot average index value and average volume across sectors."""
    ordered = sector_df.sort_values(by="avg_index_value", ascending=False)
    fig = px.bar(
        ordered,
        x="sector",
        y="avg_index_value",
        color="avg_index_value",
        text="avg_index_value",
        color_continuous_scale="Tealgrn",
    )
    fig.update_traces(texttemplate="%{text:,.1f}", textposition="outside")
    fig.update_coloraxes(showscale=False)
    return _apply_layout(fig, "Average Index Value by Sector", "Sector", "Average Index Value")


def plot_weekday_returns(weekday_df: pd.DataFrame) -> go.Figure:
    """Plot average daily return (%) by weekday."""
    colors = [PALETTE["bullish"] if val >= 0 else PALETTE["bearish"] for val in weekday_df["avg_daily_return"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=weekday_df["weekday"],
                y=weekday_df["avg_daily_return"],
                marker_color=colors,
                text=[f"{v:+.3f}%" for v in weekday_df["avg_daily_return"]],
                textposition="auto",
                name="Avg Return (%)",
            )
        ]
    )
    return _apply_layout(fig, "Average Daily Return by Weekday", "Weekday", "Average Return (%)")


def plot_monthly_returns(monthly_df: pd.DataFrame) -> go.Figure:
    """Plot average daily return (%) by calendar month."""
    colors = [PALETTE["bullish"] if val >= 0 else PALETTE["bearish"] for val in monthly_df["avg_daily_return"]]
    fig = go.Figure(
        data=[
            go.Bar(
                x=monthly_df["month"],
                y=monthly_df["avg_daily_return"],
                marker_color=colors,
                text=[f"{v:+.3f}%" for v in monthly_df["avg_daily_return"]],
                textposition="auto",
                name="Avg Return (%)",
            )
        ]
    )
    return _apply_layout(fig, "Average Daily Return by Month", "Month", "Average Return (%)")


def create_matplotlib_trend_summary(trend_df: pd.DataFrame) -> bytes:
    """Render a thread-safe static Matplotlib PNG summary chart of index and moving averages."""
    fig = Figure(figsize=(10, 4.2), dpi=140)
    FigureCanvas(fig)
    ax = fig.add_subplot(111)
    ax.plot(trend_df["date"], trend_df["index_value"], label="Index Value", linewidth=1.8, color="#0284C7")
    if "MA_7" in trend_df.columns:
        ax.plot(trend_df["date"], trend_df["MA_7"], label="MA 7", linewidth=1.3, color="#D97706")
    if "MA_30" in trend_df.columns:
        ax.plot(trend_df["date"], trend_df["MA_30"], label="MA 30", linewidth=1.4, color="#7C3AED")
    if "MA_90" in trend_df.columns:
        ax.plot(trend_df["date"], trend_df["MA_90"], label="MA 90", linewidth=1.2, linestyle="--", color="#059669")

    ax.set_title("Market Index & Moving Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Index Value")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()

    buf = BytesIO()
    fig.savefig(buf, format="png")
    buf.seek(0)
    return buf.getvalue()
