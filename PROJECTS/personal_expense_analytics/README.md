# Personal Expense Analytics System

An end-to-end Python personal finance & expense analytics system with SQLite persistence, hybrid rule + Naive Bayes auto-categorization, anomaly detection, recurring bill detection, budget alerts, OLS expense forecasting, and visual PNG + HTML reporting.

## Project Structure

```
personal_expense_analytics/
├── main.py                         # CLI & interactive entry point
├── requirements.txt                # Python dependencies
├── README.md
├── expense_analytics/
│   ├── __init__.py
│   ├── config.py                   # Categories, default budgets, thresholds
│   ├── models.py                   # Typed dataclasses (Transaction, AnalyticsSummary, etc.)
│   ├── storage.py                  # SQLite repository & SHA-256 deduplication
│   ├── ingestion.py                # Flexible CSV cleaner/importer + sample generator
│   ├── categorizer.py              # Hybrid keyword rules + Multinomial Naive Bayes classifier
│   ├── analytics.py                # KPIs, trends, budgets, anomaly & recurring detection, forecast
│   └── visualizer.py               # Matplotlib charts & self-contained HTML dashboard
└── tests/
    └── test_expense_analytics.py   # Unit & end-to-end integration tests
```

## Quick Start

```powershell
# 1. Run full end-to-end demo (generates sample data, categorizes, analyzes, builds HTML report)
python main.py demo

# 2. Import your own bank/expense CSV
python main.py import path\to\your_expenses.csv

# 3. Generate analytics & HTML report from existing database
python main.py report

# 4. Launch interactive terminal menu
python main.py interactive

# 5. Run automated tests
python -m unittest discover -s tests -v
```
