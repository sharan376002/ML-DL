"""CSV ingestion, normalization, and synthetic sample dataset generation."""

import random
import re
from datetime import date, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

from expense_analytics.config import DEFAULT_SAMPLE_CSV
from expense_analytics.models import Transaction

_COLUMN_ALIASES = {
    "date": {"date", "tx_date", "transaction_date", "posted_date", "timestamp"},
    "description": {"description", "merchant", "narration", "details", "memo", "title"},
    "amount": {"amount", "amt", "value", "total"},
    "tx_type": {"tx_type", "type", "transaction_type", "dr_cr"},
    "category": {"category", "cat", "tag"},
    "payment_method": {"payment_method", "method", "mode", "account"},
}


def _clean_amount(raw_value: object) -> float:
    """Convert currency strings such as '₹1,250.50' or '(450.00)' into floats."""
    if pd.isna(raw_value):
        return 0.0
    text = str(raw_value).strip()
    is_negative = text.startswith("(") and text.endswith(")")
    cleaned = re.sub(r"[^\d.\-]", "", text)
    if not cleaned or cleaned in {".", "-", "-."}:
        return 0.0
    val = float(cleaned)
    return -abs(val) if is_negative else val


def _resolve_columns(columns: pd.Index) -> Dict[str, str]:
    """Map flexible CSV header names onto canonical field names."""
    normalized = {col.strip().lower().replace(" ", "_"): col for col in columns}
    resolved: Dict[str, str] = {}
    for canonical, aliases in _COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                resolved[canonical] = normalized[alias]
                break
    return resolved


def load_transactions_from_csv(csv_path: Path) -> List[Transaction]:
    """Read and validate transactions from a CSV file into Transaction objects."""
    df = pd.read_csv(csv_path)
    if df.empty:
        return []

    col_map = _resolve_columns(df.columns)
    missing_required = {"date", "description", "amount"} - set(col_map.keys())
    if missing_required:
        raise ValueError(
            f"CSV is missing required columns {sorted(missing_required)}. "
            f"Found columns: {list(df.columns)}"
        )

    df = df.reset_index(drop=True)
    parsed_dates = pd.to_datetime(df[col_map["date"]], errors="coerce", format="mixed")
    transactions: List[Transaction] = []

    for pos, (_, row) in enumerate(df.iterrows()):
        dt = parsed_dates.iloc[pos]
        if pd.isna(dt):
            continue

        desc = str(row[col_map["description"]]).strip()
        if not desc or desc.lower() == "nan":
            continue

        raw_amt = _clean_amount(row[col_map["amount"]])
        if raw_amt == 0.0:
            continue

        raw_type = (
            str(row[col_map["tx_type"]]).strip().lower()
            if "tx_type" in col_map and not pd.isna(row[col_map["tx_type"]])
            else ""
        )
        if raw_type in {"income", "credit", "cr", "deposit"}:
            tx_type = "income"
        elif raw_type in {"expense", "debit", "dr", "withdrawal"}:
            tx_type = "expense"
        else:
            tx_type = "income" if raw_amt > 0 and "salary" in desc.lower() else "expense"

        category = (
            str(row[col_map["category"]]).strip()
            if "category" in col_map and not pd.isna(row[col_map["category"]])
            else "Uncategorized"
        )
        if not category or category.lower() in {"nan", "none", ""}:
            category = "Uncategorized"

        payment_method = (
            str(row[col_map["payment_method"]]).strip()
            if "payment_method" in col_map and not pd.isna(row[col_map["payment_method"]])
            else "UPI"
        )

        transactions.append(
            Transaction(
                date=dt.strftime("%Y-%m-%d"),
                description=desc,
                amount=round(abs(raw_amt), 2),
                tx_type=tx_type,
                category=category,
                payment_method=payment_method or "UPI",
            )
        )

    return transactions


def generate_sample_dataset(
    output_path: Path = DEFAULT_SAMPLE_CSV,
    months: int = 6,
    seed: int = 42,
    end_date: Optional[date] = None,
) -> Path:
    """Generate a realistic multi-month personal finance CSV for demos and testing."""
    rng = random.Random(seed)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    anchor = end_date or date(2026, 11, 30)
    # Build first-of-month dates going back `months - 1` months
    month_starts: List[date] = []
    year, month = anchor.year, anchor.month
    for _ in range(months):
        month_starts.append(date(year, month, 1))
        month -= 1
        if month == 0:
            month = 12
            year -= 1
    month_starts.reverse()

    rows: List[Dict[str, object]] = []

    merchant_catalog = [
        ("BigBasket Groceries", "Groceries", 900, 2400, "UPI"),
        ("DMart Supermarket", "Groceries", 1100, 2900, "Debit Card"),
        ("FreshVeg Mart", "Groceries", 280, 750, "UPI"),
        ("Swiggy Food Order", "Food & Dining", 220, 780, "UPI"),
        ("Zomato Dinner", "Food & Dining", 260, 890, "Credit Card"),
        ("Third Wave Coffee", "Food & Dining", 180, 420, "UPI"),
        ("Uber Ride", "Transport", 140, 480, "UPI"),
        ("Metro Card Recharge", "Transport", 300, 600, "UPI"),
        ("IndianOil Petrol Pump", "Transport", 650, 1800, "Credit Card"),
        ("Amazon India Shopping", "Shopping", 450, 2600, "Credit Card"),
        ("Myntra Apparel", "Shopping", 700, 2400, "Credit Card"),
        ("BookMyShow Tickets", "Entertainment", 320, 950, "UPI"),
        ("Apollo Pharmacy", "Healthcare", 250, 1100, "UPI"),
        ("Udemy Course Purchase", "Education", 499, 1499, "Credit Card"),
    ]

    for m_idx, m_start in enumerate(month_starts):
        # Determine last day of this month
        if m_start.month == 12:
            next_m = date(m_start.year + 1, 1, 1)
        else:
            next_m = date(m_start.year, m_start.month + 1, 1)
        days_in_month = (next_m - m_start).days

        # Monthly salary + occasional freelance income
        rows.append(
            {
                "date": m_start.strftime("%Y-%m-%d"),
                "description": "TechCorp Monthly Salary Credit",
                "amount": 68000.00,
                "tx_type": "income",
                "category": "Income",
                "payment_method": "Bank Transfer",
            }
        )
        if m_idx % 2 == 1:
            rows.append(
                {
                    "date": (m_start + timedelta(days=14)).strftime("%Y-%m-%d"),
                    "description": "Freelance ML Consulting Payout",
                    "amount": round(rng.uniform(7500, 14000), 2),
                    "tx_type": "income",
                    "category": "Income",
                    "payment_method": "Bank Transfer",
                }
            )

        # Fixed / recurring monthly bills (great for recurring detector)
        recurring = [
            (2, "House Rent Transfer", 17500.00, "Rent & Housing", "Bank Transfer"),
            (5, "ACT Fibernet Broadband", 1099.00, "Utilities", "UPI"),
            (7, "BESCOM Electricity Bill", round(rng.uniform(1350, 1950), 2), "Utilities", "UPI"),
            (10, "Netflix Subscription", 649.00, "Entertainment", "Credit Card"),
            (12, "Spotify Premium", 119.00, "Entertainment", "UPI"),
        ]
        for day_num, desc, amt, cat, method in recurring:
            rows.append(
                {
                    "date": (m_start + timedelta(days=day_num - 1)).strftime("%Y-%m-%d"),
                    "description": desc,
                    "amount": amt,
                    "tx_type": "expense",
                    "category": cat if m_idx < months - 1 else "Uncategorized",
                    "payment_method": method,
                }
            )

        # Variable daily/weekly expenses; leave final month uncategorized to showcase ML/rules
        tx_target = rng.randint(24, 30)
        for _ in range(tx_target):
            desc, cat, lo, hi, method = rng.choice(merchant_catalog)
            day_offset = rng.randint(0, days_in_month - 1)
            tx_date = m_start + timedelta(days=day_offset)
            # Slight weekend boost for dining/entertainment
            weekend_mult = 1.18 if tx_date.weekday() >= 5 and cat in {"Food & Dining", "Entertainment"} else 1.0
            amount = round(rng.uniform(lo, hi) * weekend_mult, 2)
            rows.append(
                {
                    "date": tx_date.strftime("%Y-%m-%d"),
                    "description": desc,
                    "amount": amount,
                    "tx_type": "expense",
                    "category": "Uncategorized" if m_idx == months - 1 else cat,
                    "payment_method": method,
                }
            )

    # Inject a few realistic anomalous spikes so anomaly detection highlights them clearly
    latest_month = month_starts[-1]
    anomalies = [
        (latest_month + timedelta(days=11), "Apple Store Electronics Purchase", 28999.00, "Shopping", "Credit Card"),
        (latest_month + timedelta(days=19), "Dental Surgery & Hospital Clinic", 9800.00, "Uncategorized", "Credit Card"),
        (month_starts[-2] + timedelta(days=21), "Team Dinner Celebration Bill", 4650.00, "Food & Dining", "Credit Card"),
    ]
    for dt_val, desc, amt, cat, method in anomalies:
        rows.append(
            {
                "date": dt_val.strftime("%Y-%m-%d"),
                "description": desc,
                "amount": amt,
                "tx_type": "expense",
                "category": cat,
                "payment_method": method,
            }
        )

    out_df = pd.DataFrame(rows).sort_values("date").reset_index(drop=True)
    out_df.to_csv(output_path, index=False)
    return output_path
