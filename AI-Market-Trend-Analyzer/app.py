"""AI Market Trend Analyzer - Streamlit Dashboard Application.

Project: AI Market Trend Analyzer | Task ID: AI-DS-007 | Student Code: DAS015103
Organization: Data Alcott Systems
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import pandas as pd
import streamlit as st

from modules.data_loader import (
    load_csv_file,
    load_sample_data,
    save_sample_datasets,
)
from modules.data_preprocessing import (
    preprocess_market_data,
    preprocess_news_data,
)
from modules.forecasting import forecast_market_trend
from modules.insight_generator import generate_market_insights
from modules.keyword_extraction import extract_trending_keywords
from modules.pattern_detection import detect_market_patterns
from modules.report_generator import (
    build_csv_report,
    build_pdf_report,
    build_text_report,
)
from modules.sector_analysis import analyze_sector_performance
from modules.sentiment_analysis import analyze_news_sentiment
from modules.trend_analysis import analyze_market_trends
from utils.visualizations import (
    create_matplotlib_trend_summary,
    plot_daily_returns,
    plot_forecast,
    plot_monthly_returns,
    plot_moving_averages,
    plot_sector_comparison,
    plot_sentiment_distribution,
    plot_sentiment_timeline,
    plot_top_keywords,
    plot_trend_distribution,
    plot_volatility,
    plot_weekday_returns,
)

BASE_DIR = Path(__file__).resolve().parent
REPORTS_DIR = BASE_DIR / "reports"

NAV_OPTIONS = [
    "Dashboard",
    "Upload Data",
    "Market Trends",
    "Sentiment Analysis",
    "Trending Keywords",
    "Forecasting",
    "Sector Analysis",
    "Pattern Detection",
    "Market Insights",
    "Reports",
]


def _inject_custom_css() -> None:
    """Inject responsive styling for desktop and mobile viewports."""
    st.markdown(
        """
        <style>
        .main-header {
            padding: 1.1rem 1.4rem;
            border-radius: 12px;
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid rgba(56, 189, 248, 0.25);
            margin-bottom: 1rem;
        }
        .main-header h1 {
            margin: 0;
            font-size: 1.85rem;
            letter-spacing: 0.04em;
            color: #f8fafc;
        }
        .main-header p {
            margin: 0.35rem 0 0 0;
            color: #94a3b8;
            font-size: 0.92rem;
        }
        .insight-card {
            padding: 0.9rem 1.1rem;
            border-radius: 10px;
            background-color: rgba(30, 41, 59, 0.55);
            border-left: 4px solid #38bdf8;
            margin-bottom: 0.75rem;
        }
        .insight-badge {
            display: inline-block;
            padding: 0.15rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background-color: rgba(56, 189, 248, 0.18);
            color: #38bdf8;
            margin-bottom: 0.35rem;
        }
        @media (max-width: 768px) {
            .main-header h1 {
                font-size: 1.35rem;
            }
            .block-container {
                padding-left: 0.9rem !important;
                padding-right: 0.9rem !important;
                padding-top: 1rem !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _initialize_session_state() -> None:
    """Load synthetic demonstration datasets into session state on initial startup."""
    if "initialized" not in st.session_state:
        raw_market, raw_news = load_sample_data(regenerate_if_missing=True)
        market_df, market_summary = preprocess_market_data(raw_market)
        news_df, news_summary = preprocess_news_data(raw_news)

        st.session_state["market_df"] = market_df
        st.session_state["market_summary"] = market_summary
        st.session_state["news_df"] = news_df
        st.session_state["news_summary"] = news_summary
        st.session_state["is_sample_market"] = True
        st.session_state["is_sample_news"] = True
        st.session_state["top_n_keywords"] = 10
        st.session_state["forecast_horizon"] = 30
        st.session_state["initialized"] = True


@st.cache_data(show_spinner=False)
def _run_core_analytics(
    market_df: pd.DataFrame,
    news_df: pd.DataFrame,
    top_n_keywords: int = 10,
    forecast_horizon: int = 30,
) -> Dict[str, Any]:
    """Execute analytics pipeline safely and return computed results dictionary."""
    results: Dict[str, Any] = {"errors": []}

    try:
        trend_df, trend_summary = analyze_market_trends(market_df)
        results["trend_df"] = trend_df
        results["trend_summary"] = trend_summary
    except Exception as exc:
        results["errors"].append(f"Trend analysis error: {exc}")

    try:
        sentiment_df, sentiment_summary = analyze_news_sentiment(news_df)
        results["sentiment_df"] = sentiment_df
        results["sentiment_summary"] = sentiment_summary
    except Exception as exc:
        results["errors"].append(f"Sentiment analysis error: {exc}")

    try:
        keywords_df, keywords_meta = extract_trending_keywords(news_df, top_n=top_n_keywords)
        results["keywords_df"] = keywords_df
        results["keywords_meta"] = keywords_meta
    except Exception as exc:
        results["errors"].append(f"Keyword extraction error: {exc}")

    try:
        forecast_df, forecast_summary = forecast_market_trend(
            market_df, horizon_days=forecast_horizon
        )
        results["forecast_df"] = forecast_df
        results["forecast_summary"] = forecast_summary
    except Exception as exc:
        results["errors"].append(f"Forecasting error: {exc}")

    try:
        sector_df, sector_summary = analyze_sector_performance(market_df)
        results["sector_df"] = sector_df
        results["sector_summary"] = sector_summary
    except Exception as exc:
        results["errors"].append(f"Sector analysis error: {exc}")

    try:
        pattern_summary = detect_market_patterns(market_df)
        results["pattern_summary"] = pattern_summary
    except Exception as exc:
        results["errors"].append(f"Pattern detection error: {exc}")

    results["insights"] = generate_market_insights(
        trend_summary=results.get("trend_summary"),
        sentiment_summary=results.get("sentiment_summary"),
        keywords_df=results.get("keywords_df"),
        sector_summary=results.get("sector_summary"),
        pattern_summary=results.get("pattern_summary"),
        forecast_summary=results.get("forecast_summary"),
    )
    return results


def _render_data_source_banner() -> None:
    """Display clear provenance notice for synthetic sample data vs uploaded CSVs."""
    is_sample_mkt = st.session_state.get("is_sample_market", True)
    is_sample_news = st.session_state.get("is_sample_news", True)

    if is_sample_mkt or is_sample_news:
        parts = []
        if is_sample_mkt:
            parts.append("Market Data")
        if is_sample_news:
            parts.append("News Data")
        st.info(
            f"Demonstration Mode: **{' & '.join(parts)}** currently uses clearly labeled "
            "**synthetic sample data** (not real market data). Upload your own CSV files in "
            "the **Upload Data** section to analyze custom datasets."
        )


def _render_dashboard_page(analytics: Dict[str, Any]) -> None:
    """Render main Dashboard overview with 6 KPI cards and summary charts."""
    st.subheader("Executive Market Overview")

    trend_summary = analytics.get("trend_summary", {})
    sentiment_summary = analytics.get("sentiment_summary", {})
    sector_summary = analytics.get("sector_summary", {})
    forecast_summary = analytics.get("forecast_summary", {})

    vol_val = trend_summary.get("current_volatility_30")
    if vol_val is None:
        vol_val = trend_summary.get("overall_volatility")
    vol_text = f"{vol_val:.2f}% ({trend_summary.get('volatility_level', '')})" if vol_val is not None else "Unavailable"

    avg_sent = sentiment_summary.get("average_compound")
    sent_label = sentiment_summary.get("overall_sentiment", "Unavailable")
    sent_text = f"{sent_label} ({avg_sent:+.3f})" if avg_sent is not None else "Unavailable"

    best_sec = sector_summary.get("best_sector", "Unavailable")
    forecast_dir = forecast_summary.get("forecast_direction", "Unavailable")
    forecast_pct = forecast_summary.get("predicted_pct_change")
    forecast_delta = f"{forecast_pct:+.2f}% ({forecast_summary.get('selected_horizon', 30)}d)" if forecast_pct is not None else None

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Latest Index Value",
        f"{trend_summary.get('latest_index_value', 0):,.2f}" if trend_summary else "N/A",
        delta=f"{trend_summary['latest_daily_return']:+.2f}% daily"
        if trend_summary.get("latest_daily_return") is not None
        else None,
    )
    c2.metric(
        "Current Market Trend",
        trend_summary.get("current_trend", "Unknown"),
        delta=f"{trend_summary['pct_vs_ma30']:+.2f}% vs MA_30"
        if trend_summary.get("pct_vs_ma30") is not None
        else None,
    )
    c3.metric("Average News Sentiment", sent_text)

    c4, c5, c6 = st.columns(3)
    c4.metric("Market Volatility", vol_text)
    c5.metric(
        "Best-Performing Sector",
        best_sec,
        delta=f"Avg {sector_summary['best_sector_avg_index']:,.1f}"
        if sector_summary.get("best_sector_avg_index") is not None
        else None,
    )
    c6.metric("Forecast Direction", forecast_dir, delta=forecast_delta)

    col_left, col_right = st.columns(2)
    with col_left:
        if "trend_df" in analytics:
            st.plotly_chart(plot_moving_averages(analytics["trend_df"]), width="stretch")
    with col_right:
        if "sentiment_summary" in analytics:
            st.plotly_chart(
                plot_sentiment_timeline(analytics["sentiment_summary"]["daily_sentiment"]),
                width="stretch",
            )

    col_b1, col_b2 = st.columns(2)
    with col_b1:
        if "sector_df" in analytics:
            st.plotly_chart(plot_sector_comparison(analytics["sector_df"]), width="stretch")
    with col_b2:
        if "keywords_df" in analytics:
            st.plotly_chart(plot_top_keywords(analytics["keywords_df"]), width="stretch")

    st.markdown("### Key Automated Insights")
    for item in analytics.get("insights", [])[:4]:
        st.markdown(
            f"""
            <div class="insight-card">
                <span class="insight-badge">{item['category']}</span><br/>
                <strong>{item['title']}</strong><br/>
                <span>{item['detail']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_upload_page() -> None:
    """Render Upload Data page with CSV upload, validation, sample generation, and inspection."""
    st.subheader("Data Collection, Upload & Preprocessing")

    with st.expander("Required CSV Schema & Format Guide", expanded=False):
        st.markdown(
            """
            - **Market CSV columns:** `date`, `index_value`, `volume`, `sector`
            - **News CSV columns:** `date`, `headline`, `source`
            - Dates should use standard formats such as `YYYY-MM-DD`.
            - Missing values, invalid dates, and exact duplicate rows are cleaned automatically with full reporting.
            """
        )

    col_up1, col_up2 = st.columns(2)
    with col_up1:
        market_file = st.file_uploader("Upload Market Dataset (CSV)", type=["csv"], key="mkt_upload")
        if market_file is not None:
            try:
                raw_mkt = load_csv_file(market_file)
                cleaned_mkt, mkt_summary = preprocess_market_data(raw_mkt)
                st.session_state["market_df"] = cleaned_mkt
                st.session_state["market_summary"] = mkt_summary
                st.session_state["is_sample_market"] = False
                st.success(
                    f"Market CSV loaded and cleaned ({mkt_summary['final_rows']} valid rows)."
                )
            except Exception as exc:
                st.error(f"Market CSV Error: {exc}")

    with col_up2:
        news_file = st.file_uploader("Upload News Dataset (CSV)", type=["csv"], key="news_upload")
        if news_file is not None:
            try:
                raw_news = load_csv_file(news_file)
                cleaned_news, news_summary = preprocess_news_data(raw_news)
                st.session_state["news_df"] = cleaned_news
                st.session_state["news_summary"] = news_summary
                st.session_state["is_sample_news"] = False
                st.success(
                    f"News CSV loaded and cleaned ({news_summary['final_rows']} valid headlines)."
                )
            except Exception as exc:
                st.error(f"News CSV Error: {exc}")

    btn_col1, btn_col2 = st.columns(2)
    with btn_col1:
        if st.button("Load Synthetic Sample Datasets", width="stretch"):
            raw_mkt, raw_news = load_sample_data(regenerate_if_missing=True)
            cleaned_mkt, mkt_summary = preprocess_market_data(raw_mkt)
            cleaned_news, news_summary = preprocess_news_data(raw_news)
            st.session_state["market_df"] = cleaned_mkt
            st.session_state["market_summary"] = mkt_summary
            st.session_state["news_df"] = cleaned_news
            st.session_state["news_summary"] = news_summary
            st.session_state["is_sample_market"] = True
            st.session_state["is_sample_news"] = True
            st.success("Loaded synthetic sample market and news datasets.")
            st.rerun()

    with btn_col2:
        if st.button("Regenerate Fresh Sample CSVs on Disk", width="stretch"):
            save_sample_datasets()
            raw_mkt, raw_news = load_sample_data(regenerate_if_missing=False)
            cleaned_mkt, mkt_summary = preprocess_market_data(raw_mkt)
            cleaned_news, news_summary = preprocess_news_data(raw_news)
            st.session_state["market_df"] = cleaned_mkt
            st.session_state["market_summary"] = mkt_summary
            st.session_state["news_df"] = cleaned_news
            st.session_state["news_summary"] = news_summary
            st.session_state["is_sample_market"] = True
            st.session_state["is_sample_news"] = True
            st.success("Regenerated synthetic sample CSVs in data/ and reloaded.")
            st.rerun()

    st.divider()
    m_sum = st.session_state["market_summary"]
    n_sum = st.session_state["news_summary"]

    info_c1, info_c2 = st.columns(2)
    with info_c1:
        st.markdown("#### Market Dataset Summary")
        st.write(
            {
                "Source Type": "Synthetic Sample Data" if st.session_state["is_sample_market"] else "Uploaded CSV",
                "Rows (Initial -> Cleaned)": f"{m_sum['initial_rows']} -> {m_sum['final_rows']}",
                "Unique Trading Dates": m_sum["unique_dates"],
                "Date Range": f"{pd.Timestamp(m_sum['date_min']).strftime('%Y-%m-%d')} to {pd.Timestamp(m_sum['date_max']).strftime('%Y-%m-%d')}",
                "Duplicates Removed": m_sum["duplicates_removed"],
                "Invalid/Missing Rows Dropped": m_sum["dropped_invalid_rows"],
                "Imputed Volumes": m_sum["missing_volumes_imputed"],
                "Sectors": ", ".join(m_sum["sectors"]),
            }
        )
        st.markdown("**First 5 Market Records**")
        st.dataframe(st.session_state["market_df"].head(5), width="stretch")

    with info_c2:
        st.markdown("#### News Dataset Summary")
        st.write(
            {
                "Source Type": "Synthetic Sample Data" if st.session_state["is_sample_news"] else "Uploaded CSV",
                "Rows (Initial -> Cleaned)": f"{n_sum['initial_rows']} -> {n_sum['final_rows']}",
                "Unique News Dates": n_sum["unique_dates"],
                "Date Range": f"{pd.Timestamp(n_sum['date_min']).strftime('%Y-%m-%d')} to {pd.Timestamp(n_sum['date_max']).strftime('%Y-%m-%d')}",
                "Duplicates Removed": n_sum["duplicates_removed"],
                "Invalid/Missing Rows Dropped": n_sum["dropped_invalid_rows"],
                "Sources Count": len(n_sum["sources"]),
            }
        )
        st.markdown("**First 5 News Records**")
        st.dataframe(st.session_state["news_df"].head(5), width="stretch")


def _render_trends_page(analytics: Dict[str, Any]) -> None:
    """Render Market Trends page with moving averages, returns, and volatility."""
    st.subheader("Market Trend Detection & Volatility")
    if "trend_df" not in analytics:
        st.error("Market trend analysis could not be computed for the current dataset.")
        return

    trend_df = analytics["trend_df"]
    summary = analytics["trend_summary"]

    if summary.get("aggregated_multi_sector"):
        st.caption(
            "Multiple sectors share identical dates in this dataset; daily market trend metrics "
            "are computed on the daily average index value across sectors."
        )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Current Trend", summary["current_trend"])
    c2.metric("Trend Strength", summary["trend_strength"])
    c3.metric(
        "30-Day Volatility",
        f"{summary['current_volatility_30']:.3f}%"
        if summary["current_volatility_30"] is not None
        else "Unavailable",
        delta=summary["volatility_level"],
    )
    c4.metric(
        "Distance vs MA_30",
        f"{summary['pct_vs_ma30']:+.2f}%" if summary["pct_vs_ma30"] is not None else "Unavailable",
    )

    st.info(f"**MA Alignment:** {summary['ma_alignment']}")

    st.plotly_chart(plot_moving_averages(trend_df), width="stretch")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_daily_returns(trend_df), width="stretch")
    with col2:
        st.plotly_chart(plot_trend_distribution(summary), width="stretch")

    if trend_df["volatility_30"].notna().any():
        st.plotly_chart(plot_volatility(trend_df), width="stretch")
    else:
        st.warning("At least 31 trading days are required to display the 30-day rolling volatility chart.")

    png_bytes = create_matplotlib_trend_summary(trend_df)
    st.download_button(
        label="Download Trend Chart (Matplotlib PNG)",
        data=png_bytes,
        file_name="market_trend_chart.png",
        mime="image/png",
    )


def _render_sentiment_page(analytics: Dict[str, Any]) -> None:
    """Render News Sentiment Analysis page using NLTK VADER."""
    st.subheader("News Headline Sentiment Analysis (NLTK VADER)")
    if "sentiment_df" not in analytics:
        st.error("Sentiment analysis is unavailable for the current news dataset.")
        return

    sent_df = analytics["sentiment_df"]
    summary = analytics["sentiment_summary"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Overall Sentiment", summary["overall_sentiment"])
    c2.metric("Mean Compound Score", f"{summary['average_compound']:+.4f}")
    c3.metric("Positive Headlines", f"{summary['distribution']['Positive']['percentage']:.1f}%")
    c4.metric("Negative Headlines", f"{summary['distribution']['Negative']['percentage']:.1f}%")

    st.info(summary["explanation"])

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_sentiment_distribution(summary), width="stretch")
    with col2:
        st.plotly_chart(plot_sentiment_timeline(summary["daily_sentiment"]), width="stretch")

    t1, t2 = st.tabs(["Most Positive & Negative Headlines", "All Scored Headlines"])
    with t1:
        col_p, col_n = st.columns(2)
        with col_p:
            st.markdown("**Most Positive Headlines**")
            st.dataframe(summary["most_positive"], width="stretch")
        with col_n:
            st.markdown("**Most Negative Headlines**")
            st.dataframe(summary["most_negative"], width="stretch")
    with t2:
        selected_filter = st.multiselect(
            "Filter by Sentiment Class",
            options=["Positive", "Neutral", "Negative"],
            default=["Positive", "Neutral", "Negative"],
        )
        filtered = sent_df[sent_df["sentiment"].isin(selected_filter)]
        st.dataframe(
            filtered[["date", "headline", "source", "compound", "sentiment"]],
            width="stretch",
        )


def _render_keywords_page(news_df: pd.DataFrame) -> None:
    """Render Trending Keywords page with interactive top-N selector and NLP pipeline info."""
    st.subheader("Trending Keyword Extraction (NLP + TF-IDF)")

    top_n = st.slider(
        "Number of Top Keywords to Display",
        min_value=5,
        max_value=30,
        value=st.session_state.get("top_n_keywords", 10),
        step=1,
    )
    st.session_state["top_n_keywords"] = top_n

    try:
        with st.spinner("Running NLP preprocessing and TF-IDF ranking..."):
            keywords_df, meta = extract_trending_keywords(news_df, top_n=top_n)
    except Exception as exc:
        st.error(f"Keyword extraction failed: {exc}")
        return

    nltk_status = meta["nltk_status"]
    if not nltk_status["all_available"]:
        st.warning(
            f"Some NLTK resources were unavailable ({', '.join(nltk_status['missing_resources'])}). "
            f"A safe fallback was applied.\n\n{nltk_status['setup_instructions']}"
        )

    c1, c2, c3 = st.columns(3)
    c1.metric("Headlines Processed", meta["processed_documents"])
    c2.metric("Unique Vocabulary Terms", meta["vocabulary_size"])
    c3.metric("Top Keyword", keywords_df.iloc[0]["keyword"])

    st.plotly_chart(plot_top_keywords(keywords_df), width="stretch")
    st.dataframe(keywords_df, width="stretch")

    with st.expander("Sample NLP Preprocessing Output (Lowercase, Cleaning, Stopwords, Lemmatization)"):
        sample_rows = [
            {"Original Headline": raw, "Preprocessed Tokens": proc}
            for raw, proc in meta["sample_preprocessed"]
        ]
        st.table(pd.DataFrame(sample_rows))


def _render_forecasting_page(market_df: pd.DataFrame) -> None:
    """Render Market Trend Forecasting page with LinearRegression and holdout evaluation."""
    st.subheader("Market Trend Forecasting (Linear Regression)")

    horizon = st.radio(
        "Select Forecast Horizon (Business Days)",
        options=[7, 15, 30],
        index=[7, 15, 30].index(st.session_state.get("forecast_horizon", 30)),
        horizontal=True,
    )
    st.session_state["forecast_horizon"] = horizon

    try:
        with st.spinner("Training linear forecasting model and evaluating chronological holdout..."):
            forecast_df, summary = forecast_market_trend(market_df, horizon_days=horizon)
    except Exception as exc:
        st.error(f"Forecasting error: {exc}")
        return

    st.warning(summary["disclaimer"])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Forecast Direction", summary["forecast_direction"])
    c2.metric(
        f"{horizon}-Day Projected Index",
        f"{summary['forecast_end_index']:,.2f}",
        delta=f"{summary['predicted_pct_change']:+.2f}%",
    )
    c3.metric(
        "Holdout MAE",
        f"{summary['holdout_mae']:.3f}" if summary["holdout_mae"] is not None else "Unavailable",
    )
    c4.metric(
        "Holdout R² Score",
        f"{summary['holdout_r2']:.4f}" if summary["holdout_r2"] is not None else "Unavailable",
    )

    st.info(summary["evaluation_note"])

    st.plotly_chart(
        plot_forecast(summary["historical_df"], forecast_df, summary.get("holdout_df")),
        width="stretch",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**Multi-Horizon Summary (7 / 15 / 30 Days)**")
        horizon_table = pd.DataFrame(summary["horizon_summaries"].values())
        st.dataframe(horizon_table, width="stretch")
    with col2:
        st.markdown(f"**Daily Forecast Values ({horizon} Days)**")
        st.dataframe(forecast_df, width="stretch")


def _render_sector_page(analytics: Dict[str, Any]) -> None:
    """Render Sector Performance Analysis page."""
    st.subheader("Sector Performance Analysis")
    if "sector_df" not in analytics:
        st.error("Sector analysis is unavailable.")
        return

    sector_df = analytics["sector_df"]
    summary = analytics["sector_summary"]

    c1, c2, c3 = st.columns(3)
    c1.metric(
        "Highest Avg Index Sector",
        summary["best_sector"],
        delta=f"{summary['best_sector_avg_index']:,.2f}",
    )
    c2.metric(
        "Lowest Avg Index Sector",
        summary["lowest_sector"],
        delta=f"{summary['lowest_sector_avg_index']:,.2f}",
    )
    c3.metric("Highest Volume Sector", summary["highest_volume_sector"])

    st.info(summary["explanatory_note"])

    st.plotly_chart(plot_sector_comparison(sector_df), width="stretch")
    st.markdown("**Sector Comparison Summary Table**")
    st.dataframe(sector_df, width="stretch")


def _render_patterns_page(analytics: Dict[str, Any]) -> None:
    """Render Recurring Market Pattern Detection page."""
    st.subheader("Market Pattern Detection")
    pattern = analytics.get("pattern_summary")
    if not pattern:
        st.error("Pattern detection could not run.")
        return

    if not pattern.get("has_sufficient_data"):
        st.warning(pattern.get("message", "Insufficient data for pattern detection."))
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Weekday", pattern["best_weekday"], delta=f"{pattern['best_weekday_return']:+.4f}%")
    c2.metric("Worst Weekday", pattern["worst_weekday"], delta=f"{pattern['worst_weekday_return']:+.4f}%")
    c3.metric("Best Month", pattern["best_month"], delta=f"{pattern['best_month_return']:+.4f}%")
    c4.metric("Worst Month", pattern["worst_month"], delta=f"{pattern['worst_month_return']:+.4f}%")

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(plot_weekday_returns(pattern["weekday_returns"]), width="stretch")
        st.dataframe(pattern["weekday_returns"], width="stretch")
    with col2:
        st.plotly_chart(plot_monthly_returns(pattern["monthly_returns"]), width="stretch")
        st.dataframe(pattern["monthly_returns"], width="stretch")

    d1, d2 = st.columns(2)
    with d1:
        st.markdown("**Top 5 Best Trading Days**")
        st.dataframe(pattern["best_days"], width="stretch")
    with d2:
        st.markdown("**Top 5 Worst Trading Days**")
        st.dataframe(pattern["worst_days"], width="stretch")


def _render_insights_page(analytics: Dict[str, Any]) -> None:
    """Render Categorized Automatic Market Insights page."""
    st.subheader("Automatic Market Insights")
    insights = analytics.get("insights", [])
    if not insights:
        st.warning("No insights could be generated from the current datasets.")
        return

    categories = ["All", "Trend", "Sentiment", "Sector", "Pattern", "Forecast"]
    selected_cat = st.selectbox("Filter Insights by Category", categories)

    filtered = (
        insights
        if selected_cat == "All"
        else [item for item in insights if item["category"] == selected_cat]
    )
    for item in filtered:
        st.markdown(
            f"""
            <div class="insight-card">
                <span class="insight-badge">{item['category']}</span><br/>
                <strong>{item['title']}</strong><br/>
                <span>{item['detail']}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_reports_page(analytics: Dict[str, Any]) -> None:
    """Render Report Generation and Multi-Format Export page (TXT, CSV, PDF)."""
    st.subheader("Market Analysis Report Generation & Export")

    required_keys = [
        "trend_summary",
        "sentiment_summary",
        "keywords_df",
        "sector_df",
        "sector_summary",
        "pattern_summary",
        "forecast_summary",
    ]
    missing_parts = [k for k in required_keys if k not in analytics]
    if missing_parts:
        st.error(
            "Complete report cannot be generated because some analysis modules encountered errors: "
            + ", ".join(missing_parts)
        )
        return

    is_sample = st.session_state.get("is_sample_market", True) or st.session_state.get(
        "is_sample_news", True
    )

    with st.spinner("Compiling TXT, CSV, and PDF reports..."):
        txt_report = build_text_report(
            market_summary=st.session_state["market_summary"],
            news_summary=st.session_state["news_summary"],
            trend_summary=analytics["trend_summary"],
            sentiment_summary=analytics["sentiment_summary"],
            keywords_df=analytics["keywords_df"],
            sector_df=analytics["sector_df"],
            sector_summary=analytics["sector_summary"],
            pattern_summary=analytics["pattern_summary"],
            forecast_summary=analytics["forecast_summary"],
            insights=analytics["insights"],
            is_sample_data=is_sample,
        )
        csv_report = build_csv_report(
            market_summary=st.session_state["market_summary"],
            news_summary=st.session_state["news_summary"],
            trend_summary=analytics["trend_summary"],
            sentiment_summary=analytics["sentiment_summary"],
            keywords_df=analytics["keywords_df"],
            sector_df=analytics["sector_df"],
            sector_summary=analytics["sector_summary"],
            pattern_summary=analytics["pattern_summary"],
            forecast_summary=analytics["forecast_summary"],
            insights=analytics["insights"],
            is_sample_data=is_sample,
        )
        pdf_bytes = build_pdf_report(txt_report)

    timestamp_tag = datetime.now().strftime("%Y%m%d_%H%M%S")
    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            label="Download Report (TXT)",
            data=txt_report.encode("utf-8"),
            file_name=f"market_analysis_report_{timestamp_tag}.txt",
            mime="text/plain",
            width="stretch",
        )
    with d2:
        st.download_button(
            label="Download Summary (CSV)",
            data=csv_report.encode("utf-8"),
            file_name=f"market_analysis_summary_{timestamp_tag}.csv",
            mime="text/csv",
            width="stretch",
        )
    with d3:
        st.download_button(
            label="Download Report (PDF)",
            data=pdf_bytes,
            file_name=f"market_analysis_report_{timestamp_tag}.pdf",
            mime="application/pdf",
            width="stretch",
        )

    if st.button("Save Report Copies to reports/ Folder"):
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        txt_path = REPORTS_DIR / f"market_analysis_report_{timestamp_tag}.txt"
        csv_path = REPORTS_DIR / f"market_analysis_summary_{timestamp_tag}.csv"
        pdf_path = REPORTS_DIR / f"market_analysis_report_{timestamp_tag}.pdf"
        txt_path.write_text(txt_report, encoding="utf-8")
        csv_path.write_text(csv_report, encoding="utf-8")
        pdf_path.write_bytes(pdf_bytes)
        st.success(f"Saved TXT, CSV, and PDF reports to `{REPORTS_DIR}`.")

    with st.expander("Preview Full Text Report", expanded=True):
        st.code(txt_report, language="text")


def main() -> None:
    """Entry point for the AI Market Trend Analyzer Streamlit application."""
    st.set_page_config(
        page_title="AI Market Trend Analyzer",
        page_icon="📈",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_custom_css()
    _initialize_session_state()

    st.markdown(
        """
        <div class="main-header">
            <h1>AI MARKET TREND ANALYZER</h1>
            <p>Data Alcott Systems | Task ID: AI-DS-007 | Student Code: DAS015103</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.title("Navigation")
        selected_page = st.radio("Go to", NAV_OPTIONS, label_visibility="collapsed")
        st.divider()
        st.caption(
            "**Project:** AI Market Trend Analyzer\n\n"
            "**Task ID:** AI-DS-007\n\n"
            "**Student Code:** DAS015103\n\n"
            "**Org:** Data Alcott Systems"
        )

    _render_data_source_banner()

    market_df = st.session_state["market_df"]
    news_df = st.session_state["news_df"]

    with st.spinner("Updating market analytics..."):
        analytics = _run_core_analytics(
            market_df=market_df,
            news_df=news_df,
            top_n_keywords=st.session_state.get("top_n_keywords", 10),
            forecast_horizon=st.session_state.get("forecast_horizon", 30),
        )

    for err in analytics.get("errors", []):
        st.warning(err)

    if selected_page == "Dashboard":
        _render_dashboard_page(analytics)
    elif selected_page == "Upload Data":
        _render_upload_page()
    elif selected_page == "Market Trends":
        _render_trends_page(analytics)
    elif selected_page == "Sentiment Analysis":
        _render_sentiment_page(analytics)
    elif selected_page == "Trending Keywords":
        _render_keywords_page(news_df)
    elif selected_page == "Forecasting":
        _render_forecasting_page(market_df)
    elif selected_page == "Sector Analysis":
        _render_sector_page(analytics)
    elif selected_page == "Pattern Detection":
        _render_patterns_page(analytics)
    elif selected_page == "Market Insights":
        _render_insights_page(analytics)
    elif selected_page == "Reports":
        _render_reports_page(analytics)


if __name__ == "__main__":
    main()
