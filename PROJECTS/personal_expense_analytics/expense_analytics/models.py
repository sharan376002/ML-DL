"""Data models used across storage, categorization, analytics, and reporting."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass(frozen=True)
class Transaction:
    """Represents a single financial transaction (income or expense)."""

    date: str  # YYYY-MM-DD
    description: str
    amount: float  # Always positive magnitude
    tx_type: str  # "income" or "expense"
    category: str = "Uncategorized"
    payment_method: str = "UPI"
    tx_hash: Optional[str] = None


@dataclass(frozen=True)
class BudgetStatus:
    """Monthly budget comparison for one expense category."""

    category: str
    budget_limit: float
    actual_spent: float
    remaining: float
    utilization_pct: float
    status: str  # "OK", "WARNING", or "OVER_BUDGET"


@dataclass(frozen=True)
class AnomalyRecord:
    """Transaction flagged as an unusual expense outlier."""

    date: str
    description: str
    category: str
    amount: float
    category_median: float
    score: float
    reason: str


@dataclass(frozen=True)
class RecurringBill:
    """Detected recurring expense such as rent or a subscription."""

    merchant: str
    category: str
    occurrences: int
    average_amount: float
    last_date: str


@dataclass
class AnalyticsSummary:
    """Aggregated analytics output produced by the analytics engine."""

    period_start: str
    period_end: str
    total_income: float
    total_expense: float
    net_savings: float
    savings_rate_pct: float
    avg_daily_expense: float
    transaction_count: int
    monthly_summary: List[Dict] = field(default_factory=list)
    category_breakdown: List[Dict] = field(default_factory=list)
    top_merchants: List[Dict] = field(default_factory=list)
    weekday_vs_weekend: Dict[str, float] = field(default_factory=dict)
    budget_statuses: List[BudgetStatus] = field(default_factory=list)
    anomalies: List[AnomalyRecord] = field(default_factory=list)
    recurring_bills: List[RecurringBill] = field(default_factory=list)
    next_month_forecast: Dict[str, float] = field(default_factory=dict)
