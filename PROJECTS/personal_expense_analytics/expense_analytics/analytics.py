"""Core analytics engine: KPIs, trends, budgets, anomalies, recurring bills, and forecasting."""

import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from expense_analytics.config import (
    ANOMALY_MODIFIED_Z_THRESHOLD,
    ANOMALY_Z_THRESHOLD,
    BUDGET_WARNING_RATIO,
)
from expense_analytics.models import (
    AnalyticsSummary,
    AnomalyRecord,
    BudgetStatus,
    RecurringBill,
)


def _normalize_merchant(description: str) -> str:
    """Strip transaction numbers/punctuation to group recurring merchant names."""
    cleaned = re.sub(r"[#\d\-_/]+", " ", description.lower())
    return re.sub(r"\s+", " ", cleaned).strip().title()


class ExpenseAnalyzer:
    """Computes financial insights from transaction history and monthly budgets."""

    def __init__(
        self,
        df: pd.DataFrame,
        budgets: Optional[Dict[str, float]] = None,
    ) -> None:
        self.df = df.copy()
        if not self.df.empty:
            self.df["date"] = pd.to_datetime(self.df["date"])
            self.df["amount"] = self.df["amount"].astype(float)
            self.df["year_month"] = self.df["date"].dt.to_period("M").astype(str)
        self.budgets = budgets or {}

    def analyze(self, target_month: Optional[str] = None) -> AnalyticsSummary:
        """Run the full analytics pipeline and return an AnalyticsSummary."""
        if self.df.empty:
            return AnalyticsSummary(
                period_start="-",
                period_end="-",
                total_income=0.0,
                total_expense=0.0,
                net_savings=0.0,
                savings_rate_pct=0.0,
                avg_daily_expense=0.0,
                transaction_count=0,
            )

        income_df = self.df[self.df["tx_type"] == "income"]
        expense_df = self.df[self.df["tx_type"] == "expense"]

        total_income = round(float(income_df["amount"].sum()), 2)
        total_expense = round(float(expense_df["amount"].sum()), 2)
        net_savings = round(total_income - total_expense, 2)
        savings_rate_pct = (
            round((net_savings / total_income) * 100.0, 2) if total_income > 0 else 0.0
        )

        period_start_dt = self.df["date"].min()
        period_end_dt = self.df["date"].max()
        span_days = max(int((period_end_dt - period_start_dt).days) + 1, 1)
        avg_daily_expense = round(total_expense / span_days, 2)

        monthly_summary = self._compute_monthly_summary()
        latest_month = target_month or (
            monthly_summary[-1]["month"] if monthly_summary else None
        )

        return AnalyticsSummary(
            period_start=period_start_dt.strftime("%Y-%m-%d"),
            period_end=period_end_dt.strftime("%Y-%m-%d"),
            total_income=total_income,
            total_expense=total_expense,
            net_savings=net_savings,
            savings_rate_pct=savings_rate_pct,
            avg_daily_expense=avg_daily_expense,
            transaction_count=len(self.df),
            monthly_summary=monthly_summary,
            category_breakdown=self._compute_category_breakdown(expense_df, total_expense),
            top_merchants=self._compute_top_merchants(expense_df),
            weekday_vs_weekend=self._compute_weekday_vs_weekend(expense_df),
            budget_statuses=self._evaluate_budgets(expense_df, latest_month),
            anomalies=self._detect_anomalies(expense_df),
            recurring_bills=self._detect_recurring_bills(expense_df),
            next_month_forecast=self._forecast_next_month(monthly_summary),
        )

    def _compute_monthly_summary(self) -> List[Dict]:
        grouped = (
            self.df.groupby(["year_month", "tx_type"])["amount"]
            .sum()
            .unstack(fill_value=0.0)
            .sort_index()
        )
        rows: List[Dict] = []
        prev_expense: Optional[float] = None
        for month, row in grouped.iterrows():
            inc = round(float(row.get("income", 0.0)), 2)
            exp = round(float(row.get("expense", 0.0)), 2)
            savings = round(inc - exp, 2)
            sav_rate = round((savings / inc) * 100.0, 2) if inc > 0 else 0.0
            mom_change = (
                round(((exp - prev_expense) / prev_expense) * 100.0, 2)
                if prev_expense and prev_expense > 0
                else 0.0
            )
            rows.append(
                {
                    "month": str(month),
                    "income": inc,
                    "expense": exp,
                    "net_savings": savings,
                    "savings_rate_pct": sav_rate,
                    "mom_expense_change_pct": mom_change,
                }
            )
            prev_expense = exp
        return rows

    @staticmethod
    def _compute_category_breakdown(
        expense_df: pd.DataFrame, total_expense: float
    ) -> List[Dict]:
        if expense_df.empty:
            return []
        grouped = (
            expense_df.groupby("category")["amount"]
            .agg(["sum", "count", "mean"])
            .sort_values("sum", ascending=False)
        )
        results: List[Dict] = []
        for cat, row in grouped.iterrows():
            cat_sum = round(float(row["sum"]), 2)
            share = round((cat_sum / total_expense) * 100.0, 2) if total_expense > 0 else 0.0
            results.append(
                {
                    "category": str(cat),
                    "total_spent": cat_sum,
                    "tx_count": int(row["count"]),
                    "avg_tx": round(float(row["mean"]), 2),
                    "share_pct": share,
                }
            )
        return results

    @staticmethod
    def _compute_top_merchants(expense_df: pd.DataFrame, top_n: int = 8) -> List[Dict]:
        if expense_df.empty:
            return []
        temp = expense_df.copy()
        temp["merchant"] = temp["description"].map(_normalize_merchant)
        grouped = (
            temp.groupby("merchant")["amount"]
            .agg(["sum", "count"])
            .sort_values("sum", ascending=False)
            .head(top_n)
        )
        return [
            {
                "merchant": str(merchant),
                "total_spent": round(float(row["sum"]), 2),
                "tx_count": int(row["count"]),
            }
            for merchant, row in grouped.iterrows()
        ]

    @staticmethod
    def _compute_weekday_vs_weekend(expense_df: pd.DataFrame) -> Dict[str, float]:
        if expense_df.empty:
            return {"weekday_avg_tx": 0.0, "weekend_avg_tx": 0.0}
        is_weekend = expense_df["date"].dt.weekday >= 5
        weekday_mean = float(expense_df.loc[~is_weekend, "amount"].mean() or 0.0)
        weekend_mean = float(expense_df.loc[is_weekend, "amount"].mean() or 0.0)
        return {
            "weekday_avg_tx": round(0.0 if np.isnan(weekday_mean) else weekday_mean, 2),
            "weekend_avg_tx": round(0.0 if np.isnan(weekend_mean) else weekend_mean, 2),
        }

    def _evaluate_budgets(
        self, expense_df: pd.DataFrame, target_month: Optional[str]
    ) -> List[BudgetStatus]:
        if not self.budgets or not target_month:
            return []

        month_df = expense_df[expense_df["year_month"] == target_month]
        spent_by_cat = month_df.groupby("category")["amount"].sum().to_dict()

        statuses: List[BudgetStatus] = []
        for category, limit in sorted(self.budgets.items()):
            actual = round(float(spent_by_cat.get(category, 0.0)), 2)
            remaining = round(limit - actual, 2)
            util = round((actual / limit) * 100.0, 2) if limit > 0 else 0.0
            if limit > 0 and actual > limit:
                status = "OVER_BUDGET"
            elif limit > 0 and (actual / limit) >= BUDGET_WARNING_RATIO:
                status = "WARNING"
            else:
                status = "OK"

            statuses.append(
                BudgetStatus(
                    category=category,
                    budget_limit=round(limit, 2),
                    actual_spent=actual,
                    remaining=remaining,
                    utilization_pct=util,
                    status=status,
                )
            )
        statuses.sort(key=lambda b: b.utilization_pct, reverse=True)
        return statuses

    @staticmethod
    def _detect_anomalies(expense_df: pd.DataFrame) -> List[AnomalyRecord]:
        """Detect category-level spending spikes using Modified Z-Score (MAD) with Z-score fallback."""
        if expense_df.empty:
            return []

        anomalies: List[AnomalyRecord] = []
        for category, group in expense_df.groupby("category"):
            if len(group) < 4:
                continue

            values = group["amount"].to_numpy(dtype=float)
            median = float(np.median(values))
            mad = float(np.median(np.abs(values - median)))

            if mad > 0:
                scores = 0.6745 * (values - median) / mad
                threshold = ANOMALY_MODIFIED_Z_THRESHOLD
                method = "Modified Z-score"
            else:
                std = float(np.std(values))
                if std <= 0:
                    continue
                mean = float(np.mean(values))
                scores = (values - mean) / std
                threshold = ANOMALY_Z_THRESHOLD
                method = "Z-score"

            for (_, row), score in zip(group.iterrows(), scores):
                amt = float(row["amount"])
                if score >= threshold and amt > median * 1.5:
                    anomalies.append(
                        AnomalyRecord(
                            date=row["date"].strftime("%Y-%m-%d"),
                            description=str(row["description"]),
                            category=str(category),
                            amount=round(amt, 2),
                            category_median=round(median, 2),
                            score=round(float(score), 2),
                            reason=f"{method} {score:.2f} vs category median {median:.0f}",
                        )
                    )

        anomalies.sort(key=lambda a: a.amount, reverse=True)
        return anomalies

    @staticmethod
    def _detect_recurring_bills(expense_df: pd.DataFrame) -> List[RecurringBill]:
        """Identify expenses occurring across >=2 distinct months with consistent amounts."""
        if expense_df.empty:
            return []

        temp = expense_df.copy()
        temp["merchant"] = temp["description"].map(_normalize_merchant)

        bills: List[RecurringBill] = []
        for merchant, group in temp.groupby("merchant"):
            distinct_months = group["year_month"].nunique()
            if distinct_months < 2:
                continue
            amounts = group["amount"].to_numpy(dtype=float)
            mean_amt = float(np.mean(amounts))
            if mean_amt <= 0:
                continue
            cv = float(np.std(amounts) / mean_amt)
            if cv <= 0.25:
                bills.append(
                    RecurringBill(
                        merchant=str(merchant),
                        category=str(group["category"].mode().iloc[0]),
                        occurrences=int(len(group)),
                        average_amount=round(mean_amt, 2),
                        last_date=group["date"].max().strftime("%Y-%m-%d"),
                    )
                )

        bills.sort(key=lambda b: b.average_amount, reverse=True)
        return bills

    @staticmethod
    def _forecast_next_month(monthly_summary: List[Dict]) -> Dict[str, float]:
        """Forecast next month's expense using OLS linear trend blended with recent average."""
        if not monthly_summary:
            return {"predicted_expense": 0.0, "trend_slope": 0.0}

        expenses = np.array([m["expense"] for m in monthly_summary], dtype=float)
        if len(expenses) == 1:
            return {"predicted_expense": round(float(expenses[0]), 2), "trend_slope": 0.0}

        x = np.arange(len(expenses), dtype=float)
        slope, intercept = np.polyfit(x, expenses, deg=1)
        ols_pred = float(slope * len(expenses) + intercept)

        recent_window = expenses[-min(3, len(expenses)) :]
        weights = np.arange(1, len(recent_window) + 1, dtype=float)
        weighted_ma = float(np.average(recent_window, weights=weights))

        # Blend OLS trend and weighted moving average to dampen single-month spikes
        blended = max(0.0, 0.5 * ols_pred + 0.5 * weighted_ma)
        return {
            "predicted_expense": round(blended, 2),
            "ols_estimate": round(max(0.0, ols_pred), 2),
            "weighted_ma_estimate": round(weighted_ma, 2),
            "trend_slope": round(float(slope), 2),
        }
