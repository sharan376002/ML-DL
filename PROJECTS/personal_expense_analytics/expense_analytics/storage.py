"""SQLite persistence layer for transactions and monthly category budgets."""

import hashlib
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple

import pandas as pd

from expense_analytics.config import DEFAULT_DB_PATH, DEFAULT_MONTHLY_BUDGETS
from expense_analytics.models import Transaction


class ExpenseRepository:
    """Manages SQLite storage, deduplication, and querying for expense records."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS transactions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT NOT NULL,
                    description TEXT NOT NULL,
                    amount REAL NOT NULL CHECK(amount >= 0),
                    tx_type TEXT NOT NULL CHECK(tx_type IN ('income', 'expense')),
                    category TEXT NOT NULL,
                    payment_method TEXT NOT NULL DEFAULT 'UPI',
                    tx_hash TEXT NOT NULL UNIQUE,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_date ON transactions(date)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_tx_category ON transactions(category)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS budgets (
                    category TEXT PRIMARY KEY,
                    monthly_limit REAL NOT NULL CHECK(monthly_limit >= 0),
                    updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )

    @staticmethod
    def compute_hash(tx: Transaction) -> str:
        """Build a stable SHA-256 fingerprint to prevent duplicate imports."""
        if tx.tx_hash:
            return tx.tx_hash
        payload = (
            f"{tx.date}|{tx.description.strip().lower()}|"
            f"{tx.amount:.2f}|{tx.tx_type.lower()}|{tx.payment_method.strip().lower()}"
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def add_transaction(self, tx: Transaction) -> bool:
        """Insert one transaction; returns True if inserted, False if duplicate."""
        inserted, _ = self.add_transactions([tx])
        return inserted == 1

    def add_transactions(self, transactions: Iterable[Transaction]) -> Tuple[int, int]:
        """Batch-insert transactions while skipping duplicates.

        Returns:
            Tuple of (inserted_count, skipped_duplicate_count).
        """
        rows = [
            (
                tx.date,
                tx.description.strip(),
                round(float(tx.amount), 2),
                tx.tx_type.lower(),
                tx.category.strip() or "Uncategorized",
                tx.payment_method.strip() or "UPI",
                self.compute_hash(tx),
            )
            for tx in transactions
        ]
        if not rows:
            return 0, 0

        with self._connect() as conn:
            before = conn.total_changes
            conn.executemany(
                """
                INSERT OR IGNORE INTO transactions
                    (date, description, amount, tx_type, category, payment_method, tx_hash)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            inserted = conn.total_changes - before

        skipped = len(rows) - inserted
        return inserted, skipped

    def update_categories(self, updates: List[Tuple[int, str]]) -> int:
        """Update category labels by transaction ID."""
        if not updates:
            return 0
        with self._connect() as conn:
            before = conn.total_changes
            conn.executemany(
                "UPDATE transactions SET category = ? WHERE id = ?",
                [(category, tx_id) for tx_id, category in updates],
            )
            return conn.total_changes - before

    def fetch_dataframe(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        tx_type: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load filtered transactions into a sorted pandas DataFrame."""
        query = (
            "SELECT id, date, description, amount, tx_type, category, payment_method "
            "FROM transactions WHERE 1=1"
        )
        params: List[object] = []

        if start_date:
            query += " AND date >= ?"
            params.append(start_date)
        if end_date:
            query += " AND date <= ?"
            params.append(end_date)
        if category:
            query += " AND category = ?"
            params.append(category)
        if tx_type:
            query += " AND tx_type = ?"
            params.append(tx_type.lower())

        query += " ORDER BY date ASC, id ASC"

        with self._connect() as conn:
            df = pd.read_sql_query(query, conn, params=params)

        if not df.empty:
            df["date"] = pd.to_datetime(df["date"])
            df["amount"] = df["amount"].astype(float)
        return df

    def set_budget(self, category: str, monthly_limit: float) -> None:
        """Create or update the monthly spending limit for a category."""
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO budgets (category, monthly_limit, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(category) DO UPDATE SET
                    monthly_limit = excluded.monthly_limit,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (category.strip(), round(float(monthly_limit), 2)),
            )

    def seed_default_budgets(self) -> None:
        """Populate default monthly budgets for any categories not yet configured."""
        existing = self.get_budgets()
        for category, limit in DEFAULT_MONTHLY_BUDGETS.items():
            if category not in existing:
                self.set_budget(category, limit)

    def get_budgets(self) -> Dict[str, float]:
        """Return configured monthly budgets mapped by category name."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT category, monthly_limit FROM budgets ORDER BY category"
            ).fetchall()
        return {row["category"]: float(row["monthly_limit"]) for row in rows}

    def clear_all(self) -> None:
        """Delete all transactions and budgets (used mainly for demo resets/tests)."""
        with self._connect() as conn:
            conn.execute("DELETE FROM transactions")
            conn.execute("DELETE FROM budgets")
