"""Comprehensive market analysis report generation (TXT, CSV, PDF)."""

from __future__ import annotations

from datetime import datetime
from io import StringIO
from typing import Any, Dict, List

from fpdf import FPDF
import pandas as pd


def _sanitize_pdf_text(text: str) -> str:
    """Convert Unicode punctuation/symbols to Latin-1 safe characters for built-in PDF fonts."""
    replacements = {
        "—": "-",
        "–": "-",
        "’": "'",
        "‘": "'",
        "“": '"',
        "”": '"',
        "²": "^2",
        "•": "-",
        "→": "->",
    }
    out = str(text)
    for src, dst in replacements.items():
        out = out.replace(src, dst)
    return out.encode("latin-1", errors="replace").decode("latin-1")


def _fmt_num(value: Any, decimals: int = 2, suffix: str = "") -> str:
    """Format numeric values gracefully when None or NaN."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Unavailable"
    return f"{value:,.{decimals}f}{suffix}"


def build_text_report(
    market_summary: Dict[str, Any],
    news_summary: Dict[str, Any],
    trend_summary: Dict[str, Any],
    sentiment_summary: Dict[str, Any],
    keywords_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    sector_summary: Dict[str, Any],
    pattern_summary: Dict[str, Any],
    forecast_summary: Dict[str, Any],
    insights: List[Dict[str, str]],
    is_sample_data: bool = True,
) -> str:
    """Assemble the complete 11-section TXT market analysis report."""
    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data_label = (
        "SYNTHETIC SAMPLE DEMONSTRATION DATA (Not real market data)"
        if is_sample_data
        else "USER-UPLOADED CSV DATASET"
    )

    m_start = pd.Timestamp(market_summary["date_min"]).strftime("%Y-%m-%d")
    m_end = pd.Timestamp(market_summary["date_max"]).strftime("%Y-%m-%d")
    n_start = pd.Timestamp(news_summary["date_min"]).strftime("%Y-%m-%d")
    n_end = pd.Timestamp(news_summary["date_max"]).strftime("%Y-%m-%d")

    lines = [
        "=" * 78,
        "1. PROJECT TITLE",
        "=" * 78,
        "Project Name : AI Market Trend Analyzer",
        "Task ID      : AI-DS-007 | Student Code: DAS015103",
        "Organization : Data Alcott Systems",
        f"Generated On : {generated_at}",
        f"Data Source  : {data_label}",
        "",
        "=" * 78,
        "2. ANALYSIS PERIOD",
        "=" * 78,
        f"Market Data Period : {m_start} to {m_end} ({trend_summary['total_trading_days']} trading days, {market_summary['final_rows']} records)",
        f"News Data Period   : {n_start} to {n_end} ({news_summary['final_rows']} headlines)",
        "",
        "=" * 78,
        "3. MARKET OVERVIEW",
        "=" * 78,
        f"Latest Index Value       : {_fmt_num(trend_summary['latest_index_value'])}",
        f"7-Day Moving Average     : {_fmt_num(trend_summary['latest_ma_7'])}",
        f"30-Day Moving Average    : {_fmt_num(trend_summary['latest_ma_30'])}",
        f"90-Day Moving Average    : {_fmt_num(trend_summary['latest_ma_90'])}",
        f"Average Daily Return     : {_fmt_num(trend_summary['avg_daily_return'], 4, '%')}",
        f"Sectors Covered          : {', '.join(market_summary.get('sectors', []))}",
        "",
        "=" * 78,
        "4. CURRENT TREND",
        "=" * 78,
        f"Current Trend Classification : {trend_summary['current_trend']}",
        f"Distance vs MA_30            : {_fmt_num(trend_summary['pct_vs_ma30'], 2, '%')}",
        f"Trend Strength               : {trend_summary['trend_strength']}",
        f"MA Alignment                 : {trend_summary['ma_alignment']}",
        "Historical Trend Distribution:",
    ]

    for label, stats_dict in trend_summary.get("trend_distribution", {}).items():
        lines.append(f"  - {label}: {stats_dict['count']} days ({stats_dict['percentage']:.2f}%)")

    lines.extend(
        [
            "",
            "=" * 78,
            "5. MARKET VOLATILITY",
            "=" * 78,
            f"30-Day Rolling Volatility : {_fmt_num(trend_summary['current_volatility_30'], 3, '%')}",
            f"Overall Return Volatility : {_fmt_num(trend_summary['overall_volatility'], 3, '%')}",
            f"Volatility Assessment     : {trend_summary['volatility_level']}",
            "",
            "=" * 78,
            "6. SENTIMENT ANALYSIS (NLTK VADER)",
            "=" * 78,
            f"Overall Sentiment       : {sentiment_summary['overall_sentiment']}",
            f"Mean Compound Score     : {sentiment_summary['average_compound']:+.4f}",
            f"Total Headlines         : {sentiment_summary['total_headlines']}",
        ]
    )

    for label in ["Positive", "Neutral", "Negative"]:
        s_info = sentiment_summary["distribution"][label]
        lines.append(f"  - {label}: {s_info['count']} headlines ({s_info['percentage']:.2f}%)")

    lines.append("Top Positive Headline:")
    if not sentiment_summary["most_positive"].empty:
        top_pos = sentiment_summary["most_positive"].iloc[0]
        lines.append(f"  [{top_pos['compound']:+.4f}] {top_pos['headline']}")
    lines.append("Top Negative Headline:")
    if not sentiment_summary["most_negative"].empty:
        top_neg = sentiment_summary["most_negative"].iloc[0]
        lines.append(f"  [{top_neg['compound']:+.4f}] {top_neg['headline']}")

    lines.extend(
        [
            "",
            "=" * 78,
            "7. TRENDING KEYWORDS (TF-IDF)",
            "=" * 78,
        ]
    )
    if keywords_df is not None and not keywords_df.empty:
        for _, row in keywords_df.iterrows():
            lines.append(
                f"  #{int(row['rank']):>2}  {row['keyword']:<20} | Avg TF-IDF: {row['avg_tfidf_score']:.4f} | Docs: {int(row['document_frequency'])}"
            )
    else:
        lines.append("  No keywords extracted.")

    lines.extend(
        [
            "",
            "=" * 78,
            "8. SECTOR PERFORMANCE",
            "=" * 78,
            f"Highest Avg Index Sector : {sector_summary['best_sector']} ({sector_summary['best_sector_avg_index']:,.2f})",
            f"Lowest Avg Index Sector  : {sector_summary['lowest_sector']} ({sector_summary['lowest_sector_avg_index']:,.2f})",
            f"Highest Volume Sector    : {sector_summary['highest_volume_sector']}",
            sector_summary["explanatory_note"],
            "",
        ]
    )
    for _, row in sector_df.iterrows():
        lines.append(
            f"  - {row['sector']}: Avg={row['avg_index_value']:,.2f}, Std={row['std_dev']:,.2f}, "
            f"Min={row['min_value']:,.2f}, Max={row['max_value']:,.2f}, AvgVol={row['avg_volume']:,.0f}"
        )

    lines.extend(
        [
            "",
            "=" * 78,
            "9. PATTERN DETECTION",
            "=" * 78,
        ]
    )
    if pattern_summary.get("has_sufficient_data"):
        lines.extend(
            [
                f"Best Weekday  : {pattern_summary['best_weekday']} ({pattern_summary['best_weekday_return']:+.4f}%)",
                f"Worst Weekday : {pattern_summary['worst_weekday']} ({pattern_summary['worst_weekday_return']:+.4f}%)",
                f"Best Month    : {pattern_summary['best_month']} ({pattern_summary['best_month_return']:+.4f}%)",
                f"Worst Month   : {pattern_summary['worst_month']} ({pattern_summary['worst_month_return']:+.4f}%)",
                "Top Best Trading Days:",
            ]
        )
        for _, row in pattern_summary["best_days"].iterrows():
            lines.append(f"  - {pd.Timestamp(row['date']).strftime('%Y-%m-%d')}: {row['daily_return']:+.3f}% (Index: {row['index_value']:,.2f})")
        lines.append("Top Worst Trading Days:")
        for _, row in pattern_summary["worst_days"].iterrows():
            lines.append(f"  - {pd.Timestamp(row['date']).strftime('%Y-%m-%d')}: {row['daily_return']:+.3f}% (Index: {row['index_value']:,.2f})")
    else:
        lines.append(f"  {pattern_summary.get('message', 'Insufficient data.')}")

    lines.extend(
        [
            "",
            "=" * 78,
            "10. FORECAST SUMMARY (LINEAR REGRESSION BASELINE)",
            "=" * 78,
            f"Selected Horizon        : {forecast_summary['selected_horizon']} business days",
            f"Forecast Direction      : {forecast_summary['forecast_direction']}",
            f"Predicted Change        : {forecast_summary['predicted_pct_change']:+.2f}%",
            f"Projected End Index     : {forecast_summary['forecast_end_index']:,.2f}",
            f"Holdout MAE             : {_fmt_num(forecast_summary['holdout_mae'], 3)}",
            f"Holdout R^2 Score       : {_fmt_num(forecast_summary['holdout_r2'], 4)}",
            forecast_summary["evaluation_note"],
            forecast_summary["disclaimer"],
            "",
            "Multi-Horizon Projections:",
        ]
    )
    for h, h_info in forecast_summary["horizon_summaries"].items():
        lines.append(
            f"  - {h} days ({pd.Timestamp(h_info['target_date']).strftime('%Y-%m-%d')}): "
            f"{h_info['predicted_index']:,.2f} ({h_info['predicted_pct_change']:+.2f}%, {h_info['direction']})"
        )

    lines.extend(
        [
            "",
            "=" * 78,
            "11. AUTOMATIC INSIGHTS",
            "=" * 78,
        ]
    )
    for item in insights:
        lines.append(f"  [{item['category']}] {item['title']}: {item['detail']}")

    lines.append("")
    return "\n".join(lines)


def build_csv_report(
    market_summary: Dict[str, Any],
    news_summary: Dict[str, Any],
    trend_summary: Dict[str, Any],
    sentiment_summary: Dict[str, Any],
    keywords_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    sector_summary: Dict[str, Any],
    pattern_summary: Dict[str, Any],
    forecast_summary: Dict[str, Any],
    insights: List[Dict[str, str]],
    is_sample_data: bool = True,
) -> str:
    """Assemble a tidy CSV summary report covering all 11 report sections."""
    rows: List[Dict[str, str]] = [
        {"Section": "1. Project Title", "Metric": "Project Name", "Value": "AI Market Trend Analyzer", "Notes": "Task ID AI-DS-007 | Student Code DAS015103 | Data Alcott Systems"},
        {"Section": "1. Project Title", "Metric": "Dataset Type", "Value": "Synthetic Sample Data" if is_sample_data else "Uploaded CSV Data", "Notes": "Synthetic data is for demonstration only"},
        {"Section": "2. Analysis Period", "Metric": "Market Date Range", "Value": f"{pd.Timestamp(market_summary['date_min']).strftime('%Y-%m-%d')} to {pd.Timestamp(market_summary['date_max']).strftime('%Y-%m-%d')}", "Notes": f"{trend_summary['total_trading_days']} trading days"},
        {"Section": "2. Analysis Period", "Metric": "News Date Range", "Value": f"{pd.Timestamp(news_summary['date_min']).strftime('%Y-%m-%d')} to {pd.Timestamp(news_summary['date_max']).strftime('%Y-%m-%d')}", "Notes": f"{news_summary['final_rows']} headlines"},
        {"Section": "3. Market Overview", "Metric": "Latest Index Value", "Value": _fmt_num(trend_summary["latest_index_value"]), "Notes": ""},
        {"Section": "3. Market Overview", "Metric": "MA_7 / MA_30 / MA_90", "Value": f"{_fmt_num(trend_summary['latest_ma_7'])} / {_fmt_num(trend_summary['latest_ma_30'])} / {_fmt_num(trend_summary['latest_ma_90'])}", "Notes": ""},
        {"Section": "4. Current Trend", "Metric": "Current Trend", "Value": str(trend_summary["current_trend"]), "Notes": f"Strength: {trend_summary['trend_strength']}, vs MA_30: {_fmt_num(trend_summary['pct_vs_ma30'], 2, '%')}"},
        {"Section": "5. Market Volatility", "Metric": "30-Day Rolling Volatility", "Value": _fmt_num(trend_summary["current_volatility_30"], 3, "%"), "Notes": f"Assessment: {trend_summary['volatility_level']}"},
        {"Section": "6. Sentiment Analysis", "Metric": "Overall Sentiment", "Value": str(sentiment_summary["overall_sentiment"]), "Notes": f"Mean compound: {sentiment_summary['average_compound']:+.4f}"},
    ]

    if keywords_df is not None and not keywords_df.empty:
        for _, row in keywords_df.iterrows():
            rows.append(
                {
                    "Section": "7. Trending Keywords",
                    "Metric": f"Rank #{int(row['rank'])}: {row['keyword']}",
                    "Value": f"{row['avg_tfidf_score']:.4f}",
                    "Notes": f"Document frequency: {int(row['document_frequency'])}",
                }
            )

    for _, row in sector_df.iterrows():
        rows.append(
            {
                "Section": "8. Sector Performance",
                "Metric": str(row["sector"]),
                "Value": f"{row['avg_index_value']:,.2f}",
                "Notes": f"Std: {row['std_dev']:,.2f}, Min: {row['min_value']:,.2f}, Max: {row['max_value']:,.2f}, AvgVol: {row['avg_volume']:,.0f}",
            }
        )

    if pattern_summary.get("has_sufficient_data"):
        rows.append({"Section": "9. Pattern Detection", "Metric": "Best / Worst Weekday", "Value": f"{pattern_summary['best_weekday']} / {pattern_summary['worst_weekday']}", "Notes": f"{pattern_summary['best_weekday_return']:+.4f}% / {pattern_summary['worst_weekday_return']:+.4f}%"})
        rows.append({"Section": "9. Pattern Detection", "Metric": "Best / Worst Month", "Value": f"{pattern_summary['best_month']} / {pattern_summary['worst_month']}", "Notes": f"{pattern_summary['best_month_return']:+.4f}% / {pattern_summary['worst_month_return']:+.4f}%"})

    rows.append(
        {
            "Section": "10. Forecast Summary",
            "Metric": f"{forecast_summary['selected_horizon']}-Day Projection",
            "Value": f"{forecast_summary['forecast_end_index']:,.2f} ({forecast_summary['predicted_pct_change']:+.2f}%)",
            "Notes": f"Direction: {forecast_summary['forecast_direction']}, Holdout MAE: {_fmt_num(forecast_summary['holdout_mae'], 3)}, Holdout R2: {_fmt_num(forecast_summary['holdout_r2'], 4)}",
        }
    )

    for item in insights:
        rows.append(
            {
                "Section": "11. Automatic Insights",
                "Metric": f"[{item['category']}] {item['title']}",
                "Value": "Insight",
                "Notes": item["detail"],
            }
        )

    out_df = pd.DataFrame(rows)
    buffer = StringIO()
    out_df.to_csv(buffer, index=False)
    return buffer.getvalue()


def build_pdf_report(text_report: str) -> bytes:
    """Render the text market analysis report into a clean multi-page PDF byte payload."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.cell(0, 10, "AI MARKET TREND ANALYZER - ANALYSIS REPORT", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 9)
    pdf.cell(
        0,
        6,
        "Data Alcott Systems | Task ID: AI-DS-007 | Student Code: DAS015103",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(3)

    for raw_line in text_report.splitlines():
        line = _sanitize_pdf_text(raw_line)
        if line.startswith("==="):
            pdf.ln(2)
            continue
        pdf.set_x(pdf.l_margin)
        if line and line[0].isdigit() and ". " in line[:5] and line.isupper():
            pdf.set_font("Helvetica", "B", 11)
            pdf.set_fill_color(235, 240, 248)
            pdf.cell(0, 7, line, new_x="LMARGIN", new_y="NEXT", fill=True)
            pdf.set_font("Helvetica", "", 9.5)
        else:
            pdf.set_font("Helvetica", "", 9.5)
            pdf.multi_cell(
                0,
                5,
                line if line.strip() else " ",
                new_x="LMARGIN",
                new_y="NEXT",
            )

    return bytes(pdf.output())
