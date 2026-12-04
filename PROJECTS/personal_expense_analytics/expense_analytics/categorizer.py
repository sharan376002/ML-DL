"""Hybrid rule-based + Multinomial Naive Bayes transaction categorizer."""

import math
import re
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Optional, Tuple

import pandas as pd

from expense_analytics.storage import ExpenseRepository

_KEYWORD_RULES: Dict[str, Tuple[str, ...]] = {
    "Rent & Housing": ("rent", "landlord", "lease", "maintenance", "housing", "society"),
    "Groceries": ("grocery", "groceries", "bigbasket", "dmart", "supermarket", "freshveg", "mart", "milk", "vegetables"),
    "Food & Dining": ("swiggy", "zomato", "restaurant", "cafe", "coffee", "dinner", "lunch", "pizza", "burger", "bakery"),
    "Transport": ("uber", "ola", "rapido", "metro", "petrol", "diesel", "fuel", "indianoil", "toll", "flight", "train", "irctc"),
    "Utilities": ("electricity", "bescom", "water bill", "gas bill", "broadband", "fibernet", "wifi", "recharge", "mobile bill"),
    "Shopping": ("amazon", "flipkart", "myntra", "ajio", "mall", "electronics", "apple store", "apparel", "shoes"),
    "Entertainment": ("netflix", "spotify", "prime video", "hotstar", "bookmyshow", "movie", "cinema", "gaming", "concert"),
    "Healthcare": ("pharmacy", "apollo", "hospital", "clinic", "dental", "doctor", "medical", "lab test", "medicine"),
    "Education": ("udemy", "coursera", "tuition", "books", "course", "workshop", "exam", "certification"),
}

_SEED_TRAINING_EXAMPLES: List[Tuple[str, str]] = [
    ("house rent monthly transfer", "Rent & Housing"),
    ("apartment maintenance fee", "Rent & Housing"),
    ("supermarket fresh produce groceries", "Groceries"),
    ("organic vegetables dairy store", "Groceries"),
    ("restaurant dinner takeout meal", "Food & Dining"),
    ("artisan coffee pastry cafe", "Food & Dining"),
    ("cab ride airport commute", "Transport"),
    ("petrol station fuel refill", "Transport"),
    ("power electricity utility bill", "Utilities"),
    ("fiber internet monthly plan", "Utilities"),
    ("online electronics gadget purchase", "Shopping"),
    ("clothing fashion store order", "Shopping"),
    ("streaming video music subscription", "Entertainment"),
    ("weekend cinema movie tickets", "Entertainment"),
    ("pharmacy prescription doctor consultation", "Healthcare"),
    ("dental clinic checkup medicine", "Healthcare"),
    ("online programming course textbook", "Education"),
    ("certification exam study material", "Education"),
]


def _tokenize(text: str) -> List[str]:
    """Extract lowercase alphanumeric word tokens from a transaction description."""
    return re.findall(r"[a-z]{2,}", text.lower())


class HybridCategorizer:
    """Two-stage expense classifier: deterministic rules first, Naive Bayes fallback second."""

    def __init__(self, alpha: float = 1.0) -> None:
        self.alpha = alpha
        self._class_counts: Counter = Counter()
        self._word_counts: Dict[str, Counter] = defaultdict(Counter)
        self._total_words_per_class: Counter = Counter()
        self._vocab: set = set()
        self._total_docs: int = 0
        self.fit(_SEED_TRAINING_EXAMPLES)

    def fit(self, samples: Iterable[Tuple[str, str]]) -> None:
        """Train (or incrementally update) the Multinomial Naive Bayes model."""
        for description, category in samples:
            if not category or category in {"Uncategorized", "Income"}:
                continue
            tokens = _tokenize(description)
            if not tokens:
                continue
            self._class_counts[category] += 1
            self._total_docs += 1
            for tok in tokens:
                self._word_counts[category][tok] += 1
                self._total_words_per_class[category] += 1
                self._vocab.add(tok)

    def fit_from_dataframe(self, df: pd.DataFrame) -> int:
        """Train on already-labeled expense rows from a DataFrame."""
        if df.empty:
            return 0
        labeled = df[
            (df["tx_type"] == "expense")
            & (df["category"].notna())
            & (~df["category"].isin(["Uncategorized", "Income", ""]))
        ]
        pairs = list(zip(labeled["description"], labeled["category"]))
        self.fit(pairs)
        return len(pairs)

    def _rule_match(self, description: str) -> Optional[str]:
        desc_lower = description.lower()
        for category, keywords in _KEYWORD_RULES.items():
            if any(kw in desc_lower for kw in keywords):
                return category
        return None

    def _ml_predict(self, description: str) -> str:
        tokens = _tokenize(description)
        if not tokens or self._total_docs == 0 or not self._vocab:
            return "Other"

        vocab_size = len(self._vocab)
        best_category = "Other"
        best_log_prob = -math.inf

        for category, doc_count in self._class_counts.items():
            log_prob = math.log(doc_count / self._total_docs)
            denom = self._total_words_per_class[category] + self.alpha * vocab_size
            for tok in tokens:
                word_freq = self._word_counts[category].get(tok, 0)
                log_prob += math.log((word_freq + self.alpha) / denom)

            if log_prob > best_log_prob:
                best_log_prob = log_prob
                best_category = category

        return best_category

    def predict(self, description: str, tx_type: str = "expense") -> str:
        """Predict category for a single transaction."""
        if tx_type.lower() == "income":
            return "Income"
        rule_cat = self._rule_match(description)
        if rule_cat is not None:
            return rule_cat
        return self._ml_predict(description)

    def categorize_uncategorized_in_repo(self, repo: ExpenseRepository) -> int:
        """Train on existing labeled records and classify uncategorized rows in SQLite."""
        df = repo.fetch_dataframe()
        if df.empty:
            return 0

        self.fit_from_dataframe(df)
        mask = df["category"].isna() | df["category"].isin(["Uncategorized", ""])
        pending = df[mask]
        if pending.empty:
            return 0

        updates = [
            (int(row["id"]), self.predict(str(row["description"]), str(row["tx_type"])))
            for _, row in pending.iterrows()
        ]
        return repo.update_categories(updates)
