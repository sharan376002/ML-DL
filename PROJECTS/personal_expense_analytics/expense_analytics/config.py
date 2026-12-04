"""Core configuration constants for the Personal Expense Analytics System."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DEFAULT_DB_PATH = DATA_DIR / "expenses.db"
DEFAULT_SAMPLE_CSV = DATA_DIR / "sample_expenses.csv"

CATEGORIES = [
    "Income",
    "Rent & Housing",
    "Groceries",
    "Food & Dining",
    "Transport",
    "Utilities",
    "Shopping",
    "Entertainment",
    "Healthcare",
    "Education",
    "Other",
]

DEFAULT_MONTHLY_BUDGETS = {
    "Rent & Housing": 18000.0,
    "Groceries": 7000.0,
    "Food & Dining": 5000.0,
    "Transport": 3500.0,
    "Utilities": 3500.0,
    "Shopping": 4500.0,
    "Entertainment": 2500.0,
    "Healthcare": 2500.0,
    "Education": 3000.0,
    "Other": 2000.0,
}

BUDGET_WARNING_RATIO = 0.80
ANOMALY_MODIFIED_Z_THRESHOLD = 3.0
ANOMALY_Z_THRESHOLD = 2.2
CURRENCY_SYMBOL = "₹"
