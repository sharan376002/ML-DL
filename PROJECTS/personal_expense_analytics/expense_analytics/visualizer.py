"""Matplotlib chart generation and self-contained HTML dashboard reporting."""

import html
from pathlib import Path
from typing import Dict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from expense_analytics.config import CURRENCY_SYMBOL, OUTPUT_DIR
from expense_analytics.models import AnalyticsSummary


class ExpenseVisualizer:
    """Generates PNG analytics charts and a formatted HTML summary dashboard."""

    def __init__(self, output_dir: Path = OUTPUT_DIR) -> None:
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        plt.rcParams.update(
            {
                "axes.edgecolor": "#cbd5e1",
                "axes.linewidth": 0.8,
                "grid.color": "#e2e8f0",
                "grid.linestyle": "--",
                "grid.alpha": 0.7,
                "font.size": 10,
            }
        )

    def generate_all(self, df: pd.DataFrame, summary: AnalyticsSummary) -> Dict[str, Path]:
        """Create all charts and the HTML report, returning generated file paths."""
        artifacts: Dict[str, Path] = {}
        artifacts["monthly_cashflow"] = self._plot_monthly_cashflow(summary)
        artifacts["category_breakdown"] = self._plot_category_breakdown(summary)
        artifacts["budget_vs_actual"] = self._plot_budget_vs_actual(summary)
        artifacts["daily_anomalies"] = self._plot_daily_anomalies(df, summary)
        artifacts["html_report"] = self._write_html_report(summary, artifacts)
        return artifacts

    def _plot_monthly_cashflow(self, summary: AnalyticsSummary) -> Path:
        path = self.output_dir / "monthly_cashflow.png"
        fig, ax = plt.subplots(figsize=(10, 5), dpi=140)

        if not summary.monthly_summary:
            ax.text(0.5, 0.5, "No monthly data available", ha="center", va="center")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            return path

        months = [m["month"] for m in summary.monthly_summary]
        income = [m["income"] for m in summary.monthly_summary]
        expense = [m["expense"] for m in summary.monthly_summary]
        savings = [m["net_savings"] for m in summary.monthly_summary]

        x = np.arange(len(months))
        width = 0.35

        ax.bar(x - width / 2, income, width, label="Income", color="#10b981")
        ax.bar(x + width / 2, expense, width, label="Expense", color="#ef4444")
        ax.plot(x, savings, marker="o", linewidth=2.2, color="#2563eb", label="Net Savings")

        forecast = summary.next_month_forecast.get("predicted_expense", 0.0)
        if forecast > 0:
            next_x = len(months)
            ax.bar(
                next_x,
                forecast,
                width,
                color="#f97316",
                alpha=0.85,
                hatch="//",
                label="Forecast Expense",
            )
            months.append("Next (Est)")
            x = np.arange(len(months))

        ax.set_title("Monthly Cash Flow & Next-Month Expense Forecast", fontweight="bold", pad=12)
        ax.set_xticks(x)
        ax.set_xticklabels(months, rotation=20)
        ax.set_ylabel(f"Amount ({CURRENCY_SYMBOL})")
        ax.grid(axis="y")
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    def _plot_category_breakdown(self, summary: AnalyticsSummary) -> Path:
        path = self.output_dir / "category_breakdown.png"
        fig, ax = plt.subplots(figsize=(10, 5.2), dpi=140)

        if not summary.category_breakdown:
            ax.text(0.5, 0.5, "No expense categories available", ha="center", va="center")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            return path

        items = list(reversed(summary.category_breakdown))
        categories = [i["category"] for i in items]
        totals = [i["total_spent"] for i in items]
        shares = [i["share_pct"] for i in items]

        bars = ax.barh(categories, totals, color="#3b82f6", alpha=0.9)
        max_val = max(totals) if totals else 1.0
        for bar, total, share in zip(bars, totals, shares):
            ax.text(
                total + max_val * 0.015,
                bar.get_y() + bar.get_height() / 2,
                f"{CURRENCY_SYMBOL}{total:,.0f} ({share:.1f}%)",
                va="center",
                fontsize=9,
            )

        ax.set_xlim(0, max_val * 1.25)
        ax.set_title("Total Expenses by Category", fontweight="bold", pad=12)
        ax.set_xlabel(f"Total Spent ({CURRENCY_SYMBOL})")
        ax.grid(axis="x")
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    def _plot_budget_vs_actual(self, summary: AnalyticsSummary) -> Path:
        path = self.output_dir / "budget_vs_actual.png"
        fig, ax = plt.subplots(figsize=(10, 5.2), dpi=140)

        if not summary.budget_statuses:
            ax.text(0.5, 0.5, "No budgets configured", ha="center", va="center")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            return path

        items = list(reversed(summary.budget_statuses))
        categories = [b.category for b in items]
        limits = [b.budget_limit for b in items]
        actuals = [b.actual_spent for b in items]
        status_colors = {
            "OK": "#10b981",
            "WARNING": "#f59e0b",
            "OVER_BUDGET": "#ef4444",
        }
        colors = [status_colors.get(b.status, "#3b82f6") for b in items]

        y = np.arange(len(categories))
        height = 0.36
        ax.barh(y + height / 2, limits, height, color="#cbd5e1", label="Monthly Budget")
        ax.barh(y - height / 2, actuals, height, color=colors, label="Actual Spent (Latest Month)")

        ax.set_yticks(y)
        ax.set_yticklabels(categories)
        ax.set_title("Latest Month: Budget vs. Actual Spending", fontweight="bold", pad=12)
        ax.set_xlabel(f"Amount ({CURRENCY_SYMBOL})")
        ax.grid(axis="x")
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    def _plot_daily_anomalies(self, df: pd.DataFrame, summary: AnalyticsSummary) -> Path:
        path = self.output_dir / "daily_spending_anomalies.png"
        fig, ax = plt.subplots(figsize=(10, 4.8), dpi=140)

        exp = df[df["tx_type"] == "expense"].copy() if not df.empty else pd.DataFrame()
        if exp.empty:
            ax.text(0.5, 0.5, "No expense timeline data", ha="center", va="center")
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
            return path

        exp["date"] = pd.to_datetime(exp["date"])
        daily = exp.groupby("date")["amount"].sum().sort_index()
        rolling_7d = daily.rolling(window=7, min_periods=1).mean()

        ax.plot(daily.index, daily.values, color="#94a3b8", linewidth=1.1, label="Daily Expense")
        ax.plot(rolling_7d.index, rolling_7d.values, color="#2563eb", linewidth=2.0, label="7-Day Rolling Avg")

        if summary.anomalies:
            anom_dates = pd.to_datetime([a.date for a in summary.anomalies])
            anom_vals = [daily.get(dt, a.amount) for dt, a in zip(anom_dates, summary.anomalies)]
            ax.scatter(
                anom_dates,
                anom_vals,
                color="#dc2626",
                s=65,
                zorder=5,
                label="Flagged Anomaly Day",
            )

        ax.set_title("Daily Expense Timeline & Detected Anomalies", fontweight="bold", pad=12)
        ax.set_ylabel(f"Amount ({CURRENCY_SYMBOL})")
        ax.grid(True)
        ax.legend(frameon=True)
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path, bbox_inches="tight")
        plt.close(fig)
        return path

    def _write_html_report(
        self, summary: AnalyticsSummary, artifacts: Dict[str, Path]
    ) -> Path:
        report_path = self.output_dir / "expense_report.html"

        budget_rows = "".join(
            f"<tr><td>{html.escape(b.category)}</td>"
            f"<td>{CURRENCY_SYMBOL}{b.budget_limit:,.2f}</td>"
            f"<td>{CURRENCY_SYMBOL}{b.actual_spent:,.2f}</td>"
            f"<td>{b.utilization_pct:.1f}%</td>"
            f"<td><span class='badge badge-{b.status.lower()}'>{b.status}</span></td></tr>"
            for b in summary.budget_statuses
        ) or "<tr><td colspan='5'>No budgets configured.</td></tr>"

        anomaly_rows = "".join(
            f"<tr><td>{html.escape(a.date)}</td>"
            f"<td>{html.escape(a.description)}</td>"
            f"<td>{html.escape(a.category)}</td>"
            f"<td>{CURRENCY_SYMBOL}{a.amount:,.2f}</td>"
            f"<td>{html.escape(a.reason)}</td></tr>"
            for a in summary.anomalies
        ) or "<tr><td colspan='5'>No spending anomalies detected.</td></tr>"

        recurring_rows = "".join(
            f"<tr><td>{html.escape(r.merchant)}</td>"
            f"<td>{html.escape(r.category)}</td>"
            f"<td>{r.occurrences}</td>"
            f"<td>{CURRENCY_SYMBOL}{r.average_amount:,.2f}</td>"
            f"<td>{html.escape(r.last_date)}</td></tr>"
            for r in summary.recurring_bills
        ) or "<tr><td colspan='5'>No recurring bills detected.</td></tr>"

        forecast_val = summary.next_month_forecast.get("predicted_expense", 0.0)
        slope_val = summary.next_month_forecast.get("trend_slope", 0.0)

        html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Personal Expense Analytics Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #f8fafc; color: #0f172a; margin: 0; padding: 24px; }}
    .container {{ max-width: 1120px; margin: 0 auto; }}
    h1 {{ margin-bottom: 4px; }}
    .subtitle {{ color: #475569; margin-bottom: 24px; }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 24px; }}
    .card {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px; padding: 16px 18px; box-shadow: 0 1px 2px rgba(0,0,0,0.04); }}
    .kpi-label {{ font-size: 12px; text-transform: uppercase; color: #64748b; letter-spacing: 0.05em; }}
    .kpi-value {{ font-size: 24px; font-weight: 700; margin-top: 6px; }}
    .charts {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 18px; margin-bottom: 24px; }}
    .charts img {{ width: 100%; border-radius: 8px; border: 1px solid #e2e8f0; background: #fff; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 14px; }}
    th, td {{ text-align: left; padding: 10px 12px; border-bottom: 1px solid #e2e8f0; }}
    th {{ background: #f1f5f9; color: #334155; }}
    .section {{ margin-bottom: 24px; }}
    .badge {{ padding: 3px 8px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
    .badge-ok {{ background: #dcfce7; color: #166534; }}
    .badge-warning {{ background: #fef3c7; color: #92400e; }}
    .badge-over_budget {{ background: #fee2e2; color: #991b1b; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>Personal Expense Analytics Dashboard</h1>
    <div class="subtitle">Period: {html.escape(summary.period_start)} to {html.escape(summary.period_end)} &bull; Transactions: {summary.transaction_count}</div>

    <div class="kpis">
      <div class="card"><div class="kpi-label">Total Income</div><div class="kpi-value">{CURRENCY_SYMBOL}{summary.total_income:,.2f}</div></div>
      <div class="card"><div class="kpi-label">Total Expense</div><div class="kpi-value">{CURRENCY_SYMBOL}{summary.total_expense:,.2f}</div></div>
      <div class="card"><div class="kpi-label">Net Savings</div><div class="kpi-value">{CURRENCY_SYMBOL}{summary.net_savings:,.2f}</div></div>
      <div class="card"><div class="kpi-label">Savings Rate</div><div class="kpi-value">{summary.savings_rate_pct:.1f}%</div></div>
      <div class="card"><div class="kpi-label">Next Month Forecast</div><div class="kpi-value">{CURRENCY_SYMBOL}{forecast_val:,.2f}</div><div style="font-size:12px;color:#64748b;">Trend: {slope_val:+.2f}/mo</div></div>
    </div>

    <div class="charts">
      <div class="card"><img src="{artifacts['monthly_cashflow'].name}" alt="Monthly Cashflow" /></div>
      <div class="card"><img src="{artifacts['category_breakdown'].name}" alt="Category Breakdown" /></div>
      <div class="card"><img src="{artifacts['budget_vs_actual'].name}" alt="Budget vs Actual" /></div>
      <div class="card"><img src="{artifacts['daily_anomalies'].name}" alt="Daily Spending Anomalies" /></div>
    </div>

    <div class="card section">
      <h2>Latest Month Budget Status</h2>
      <table>
        <thead><tr><th>Category</th><th>Budget Limit</th><th>Actual Spent</th><th>Utilization</th><th>Status</th></tr></thead>
        <tbody>{budget_rows}</tbody>
      </table>
    </div>

    <div class="card section">
      <h2>Flagged Spending Anomalies</h2>
      <table>
        <thead><tr><th>Date</th><th>Description</th><th>Category</th><th>Amount</th><th>Reason</th></tr></thead>
        <tbody>{anomaly_rows}</tbody>
      </table>
    </div>

    <div class="card section">
      <h2>Detected Recurring Bills &amp; Subscriptions</h2>
      <table>
        <thead><tr><th>Merchant</th><th>Category</th><th>Occurrences</th><th>Avg Amount</th><th>Last Date</th></tr></thead>
        <tbody>{recurring_rows}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
        report_path.write_text(html_content, encoding="utf-8")
        return report_path
