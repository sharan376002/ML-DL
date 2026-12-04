"""Unit and integration tests for the Personal Expense Analytics System."""

import tempfile
import unittest
from pathlib import Path

from expense_analytics.analytics import ExpenseAnalyzer
from expense_analytics.categorizer import HybridCategorizer
from expense_analytics.ingestion import (
    generate_sample_dataset,
    load_transactions_from_csv,
)
from expense_analytics.models import Transaction
from expense_analytics.storage import ExpenseRepository
from expense_analytics.visualizer import ExpenseVisualizer


class TestExpenseAnalyticsSystem(unittest.TestCase):
    """Covers storage deduplication, categorization, analytics, and report generation."""

    def test_sqlite_deduplication_and_budget_crud(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = ExpenseRepository(Path(tmp) / "test.db")
            tx = Transaction(
                date="2026-10-05",
                description="Swiggy Lunch",
                amount=350.0,
                tx_type="expense",
                category="Food & Dining",
            )
            inserted_1, skipped_1 = repo.add_transactions([tx, tx])
            self.assertEqual(inserted_1, 1)
            self.assertEqual(skipped_1, 1)

            inserted_2, skipped_2 = repo.add_transactions([tx])
            self.assertEqual(inserted_2, 0)
            self.assertEqual(skipped_2, 1)

            repo.set_budget("Food & Dining", 4000.0)
            budgets = repo.get_budgets()
            self.assertEqual(budgets["Food & Dining"], 4000.0)

    def test_hybrid_categorizer_rules_and_ml_fallback(self) -> None:
        categorizer = HybridCategorizer()
        self.assertEqual(categorizer.predict("Monthly Salary Deposit", "income"), "Income")
        self.assertEqual(categorizer.predict("Swiggy Order #8921", "expense"), "Food & Dining")
        self.assertEqual(categorizer.predict("ACT Fibernet WiFi Plan", "expense"), "Utilities")

        # Train on custom unseen merchant tokens to verify Naive Bayes fallback
        categorizer.fit(
            [
                ("vet petcare vaccination clinic", "Healthcare"),
                ("petcare checkup doctor", "Healthcare"),
            ]
        )
        self.assertEqual(categorizer.predict("petcare clinic", "expense"), "Healthcare")

    def test_csv_import_flexible_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "bank.csv"
            csv_path.write_text(
                "Transaction Date,Narration,Amt,Type\n"
                "2026-11-01,Monthly Salary,\"₹50,000.00\",Credit\n"
                "2026-11-03,Uber Airport Trip,\"1,250.50\",Debit\n",
                encoding="utf-8",
            )
            txs = load_transactions_from_csv(csv_path)
            self.assertEqual(len(txs), 2)
            self.assertEqual(txs[0].tx_type, "income")
            self.assertEqual(txs[0].amount, 50000.0)
            self.assertEqual(txs[1].tx_type, "expense")
            self.assertEqual(txs[1].amount, 1250.5)

    def test_analytics_kpis_anomalies_recurring_and_forecast(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            csv_path = generate_sample_dataset(tmp_dir / "sample.csv", months=5, seed=7)
            repo = ExpenseRepository(tmp_dir / "expenses.db")
            repo.seed_default_budgets()
            repo.add_transactions(load_transactions_from_csv(csv_path))

            categorizer = HybridCategorizer()
            updated = categorizer.categorize_uncategorized_in_repo(repo)
            self.assertGreater(updated, 0)

            df = repo.fetch_dataframe()
            self.assertTrue((df["category"] != "Uncategorized").all())

            summary = ExpenseAnalyzer(df, repo.get_budgets()).analyze()
            self.assertGreater(summary.total_income, summary.total_expense)
            self.assertGreater(summary.savings_rate_pct, 0)
            self.assertEqual(len(summary.monthly_summary), 5)
            self.assertTrue(any(a.amount >= 9800.0 for a in summary.anomalies))
            self.assertTrue(
                any("Netflix" in r.merchant or "House Rent" in r.merchant for r in summary.recurring_bills)
            )
            self.assertGreater(summary.next_month_forecast["predicted_expense"], 0)

            artifacts = ExpenseVisualizer(tmp_dir / "outputs").generate_all(df, summary)
            for path in artifacts.values():
                self.assertTrue(path.exists())
                self.assertGreater(path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
