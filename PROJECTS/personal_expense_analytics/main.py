"""CLI entry point and interactive runner for the Personal Expense Analytics System."""

import argparse
from pathlib import Path
from typing import Optional

from expense_analytics.analytics import ExpenseAnalyzer
from expense_analytics.categorizer import HybridCategorizer
from expense_analytics.config import (
    CURRENCY_SYMBOL,
    DEFAULT_DB_PATH,
    DEFAULT_SAMPLE_CSV,
    OUTPUT_DIR,
)
from expense_analytics.ingestion import (
    generate_sample_dataset,
    load_transactions_from_csv,
)
from expense_analytics.models import AnalyticsSummary, Transaction
from expense_analytics.storage import ExpenseRepository
from expense_analytics.visualizer import ExpenseVisualizer


def print_summary(summary: AnalyticsSummary) -> None:
    """Render a concise, readable analytics report to the console."""
    print("\n" + "=" * 72)
    print("PERSONAL EXPENSE ANALYTICS SUMMARY")
    print("=" * 72)
    print(f"Period           : {summary.period_start} to {summary.period_end}")
    print(f"Transactions     : {summary.transaction_count}")
    print(f"Total Income     : {CURRENCY_SYMBOL}{summary.total_income:,.2f}")
    print(f"Total Expense    : {CURRENCY_SYMBOL}{summary.total_expense:,.2f}")
    print(f"Net Savings      : {CURRENCY_SYMBOL}{summary.net_savings:,.2f} ({summary.savings_rate_pct:.1f}%)")
    print(f"Avg Daily Spend  : {CURRENCY_SYMBOL}{summary.avg_daily_expense:,.2f}")

    w = summary.weekday_vs_weekend
    print(
        f"Avg Tx Amount    : Weekday {CURRENCY_SYMBOL}{w.get('weekday_avg_tx', 0):,.2f} | "
        f"Weekend {CURRENCY_SYMBOL}{w.get('weekend_avg_tx', 0):,.2f}"
    )

    if summary.next_month_forecast:
        fcast = summary.next_month_forecast
        print(
            f"Next Month Est.  : {CURRENCY_SYMBOL}{fcast.get('predicted_expense', 0):,.2f} "
            f"(trend slope: {fcast.get('trend_slope', 0):+,.2f}/month)"
        )

    print("\n--- Monthly Trend ---")
    for row in summary.monthly_summary:
        print(
            f"  {row['month']}: Income {CURRENCY_SYMBOL}{row['income']:>9,.2f} | "
            f"Expense {CURRENCY_SYMBOL}{row['expense']:>9,.2f} | "
            f"Savings {CURRENCY_SYMBOL}{row['net_savings']:>9,.2f} "
            f"(MoM Exp: {row['mom_expense_change_pct']:+.1f}%)"
        )

    print("\n--- Top Categories ---")
    for row in summary.category_breakdown[:6]:
        print(
            f"  {row['category']:<16} {CURRENCY_SYMBOL}{row['total_spent']:>10,.2f} "
            f"({row['share_pct']:>5.1f}%, {row['tx_count']} tx)"
        )

    if summary.budget_statuses:
        print("\n--- Latest Month Budget Alerts ---")
        for b in summary.budget_statuses:
            if b.status != "OK":
                print(
                    f"  [{b.status:<11}] {b.category:<16} "
                    f"{CURRENCY_SYMBOL}{b.actual_spent:,.2f} / {CURRENCY_SYMBOL}{b.budget_limit:,.2f} "
                    f"({b.utilization_pct:.1f}%)"
                )

    if summary.anomalies:
        print("\n--- Flagged Spending Anomalies ---")
        for a in summary.anomalies[:5]:
            print(
                f"  {a.date} | {a.category:<14} | {CURRENCY_SYMBOL}{a.amount:>9,.2f} | "
                f"{a.description} ({a.reason})"
            )

    if summary.recurring_bills:
        print("\n--- Detected Recurring Bills ---")
        for r in summary.recurring_bills[:6]:
            print(
                f"  {r.merchant:<30} | {r.category:<14} | "
                f"{r.occurrences}x | avg {CURRENCY_SYMBOL}{r.average_amount:,.2f}"
            )
    print("=" * 72 + "\n")


def run_demo(
    db_path: Path = DEFAULT_DB_PATH,
    csv_path: Path = DEFAULT_SAMPLE_CSV,
    output_dir: Path = OUTPUT_DIR,
) -> AnalyticsSummary:
    """Execute a full end-to-end demo pipeline: generate -> import -> categorize -> analyze -> report."""
    generated_csv = generate_sample_dataset(csv_path)
    repo = ExpenseRepository(db_path)
    repo.clear_all()
    repo.seed_default_budgets()

    transactions = load_transactions_from_csv(generated_csv)
    inserted, skipped = repo.add_transactions(transactions)

    categorizer = HybridCategorizer()
    categorized_count = categorizer.categorize_uncategorized_in_repo(repo)

    df = repo.fetch_dataframe()
    analyzer = ExpenseAnalyzer(df, repo.get_budgets())
    summary = analyzer.analyze()

    visualizer = ExpenseVisualizer(output_dir)
    artifacts = visualizer.generate_all(df, summary)

    print(f"Sample CSV generated : {generated_csv}")
    print(f"SQLite Database      : {db_path} (inserted={inserted}, skipped={skipped})")
    print(f"Auto-categorized     : {categorized_count} uncategorized transactions")
    print_summary(summary)
    print("Generated Visuals & Report:")
    for name, path in artifacts.items():
        print(f"  - {name}: {path}")
    return summary


def run_interactive(repo: ExpenseRepository, output_dir: Path) -> None:
    """Simple interactive terminal menu for day-to-day personal use."""
    categorizer = HybridCategorizer()
    while True:
        print("\n=== Personal Expense Analytics CLI ===")
        print("1. Import CSV file")
        print("2. Add single transaction")
        print("3. Set category budget")
        print("4. Run auto-categorizer")
        print("5. View analytics & generate HTML report")
        print("6. Run full demo dataset")
        print("0. Exit")
        choice = input("Select an option: ").strip()

        if choice == "1":
            raw_path = input("Enter CSV path: ").strip().strip('"')
            txs = load_transactions_from_csv(Path(raw_path))
            ins, skip = repo.add_transactions(txs)
            print(f"Imported {ins} transactions ({skip} duplicates skipped).")
        elif choice == "2":
            tx_date = input("Date (YYYY-MM-DD): ").strip()
            desc = input("Description: ").strip()
            amt = float(input("Amount: ").strip())
            tx_type = input("Type (income/expense) [expense]: ").strip() or "expense"
            cat = input("Category (leave blank to auto-categorize): ").strip()
            if not cat:
                cat = categorizer.predict(desc, tx_type)
            added = repo.add_transaction(
                Transaction(date=tx_date, description=desc, amount=amt, tx_type=tx_type, category=cat)
            )
            print(f"Saved as '{cat}'." if added else "Duplicate transaction skipped.")
        elif choice == "3":
            cat = input("Category name: ").strip()
            limit = float(input("Monthly limit: ").strip())
            repo.set_budget(cat, limit)
            print(f"Budget set: {cat} -> {CURRENCY_SYMBOL}{limit:,.2f}")
        elif choice == "4":
            updated = categorizer.categorize_uncategorized_in_repo(repo)
            print(f"Auto-categorized {updated} transactions.")
        elif choice == "5":
            df = repo.fetch_dataframe()
            summary = ExpenseAnalyzer(df, repo.get_budgets()).analyze()
            print_summary(summary)
            artifacts = ExpenseVisualizer(output_dir).generate_all(df, summary)
            print(f"Report saved to: {artifacts['html_report']}")
        elif choice == "6":
            run_demo(repo.db_path, DEFAULT_SAMPLE_CSV, output_dir)
        elif choice == "0":
            break
        else:
            print("Invalid choice. Please try again.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Personal Expense Analytics System")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB_PATH, help="SQLite DB path")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR, help="Output directory for charts/report")
    sub = parser.add_subparsers(dest="command")

    sub.add_parser("demo", help="Generate sample data and run the full pipeline")
    imp = sub.add_parser("import", help="Import transactions from a CSV file")
    imp.add_argument("csv_path", type=Path, help="Path to CSV file")

    rep = sub.add_parser("report", help="Run analytics and generate charts/HTML report")
    rep.add_argument("--month", type=str, default=None, help="Target month (YYYY-MM) for budget evaluation")

    sub.add_parser("interactive", help="Launch interactive CLI menu")
    return parser


def main(argv: Optional[list] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo = ExpenseRepository(args.db)
    repo.seed_default_budgets()

    if args.command == "demo" or args.command is None:
        run_demo(args.db, DEFAULT_SAMPLE_CSV, args.out)
    elif args.command == "import":
        txs = load_transactions_from_csv(args.csv_path)
        ins, skip = repo.add_transactions(txs)
        updated = HybridCategorizer().categorize_uncategorized_in_repo(repo)
        print(f"Imported {ins} transactions ({skip} skipped), auto-categorized {updated}.")
    elif args.command == "report":
        df = repo.fetch_dataframe()
        summary = ExpenseAnalyzer(df, repo.get_budgets()).analyze(target_month=args.month)
        print_summary(summary)
        artifacts = ExpenseVisualizer(args.out).generate_all(df, summary)
        print(f"HTML report generated at: {artifacts['html_report']}")
    elif args.command == "interactive":
        run_interactive(repo, args.out)


if __name__ == "__main__":
    main()
