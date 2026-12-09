"""Module 2: SMS-aware preprocessing, TF-IDF vectorization, and structural spam signals."""

import math  # Provides natural logarithm for smooth IDF calculation
import re  # Provides regex patterns for URLs, phones, money, and tokenization
from collections import Counter  # Counts term frequencies and document frequencies quickly
from typing import Any, Dict, List, Tuple  # Type hints for clarity

import numpy as np  # Numerical arrays for TF-IDF matrices and feature standardization

# Regex patterns compiled once at import time for fast SMS entity normalization
_URL_RE = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)  # Matches http/https/www links
_PHONE_RE = re.compile(r"(?:\+?\d{1,3}[\s\-]?)?(?:\(?\d{3,5}\)?[\s\-]?)\d{5,8}")  # Matches phone numbers
_MONEY_RE = re.compile(r"(?:rs\.?|inr|usd|\$|₹|€|£)\s*[\d,]+(?:\.\d+)?", flags=re.IGNORECASE)  # Currency
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")  # Matches remaining standalone integers/decimals
_TOKEN_RE = re.compile(r"<url>|<phone>|<money>|<num>|[a-z0-9]+")  # Preserves special tokens & words

SIGNAL_NAMES: List[str] = [  # Names of the 5 handcrafted structural spam-indicator features
    "sig_char_len",  # Total character length of the raw SMS
    "sig_upper_ratio",  # Fraction of letters written in UPPERCASE (e.g., URGENT, WIN)
    "sig_exclam_count",  # Number of exclamation marks ('!') in the message
    "sig_has_url",  # Binary flag (1 or 0) indicating presence of a web link
    "sig_has_money_or_phone",  # Binary flag (1 or 0) for currency amounts or phone numbers
]


def preprocess_sms(text: str) -> str:
    """Normalize SMS entities (<URL>, <PHONE>, <MONEY>, <NUM>), lowercase, and strip punctuation."""
    cleaned = _URL_RE.sub(" URLTOKEN ", text)  # Replace URLs with safe temporary marker first
    cleaned = _MONEY_RE.sub(" MONEYTOKEN ", cleaned)  # Replace currency amounts before phone/number regex
    cleaned = _PHONE_RE.sub(" PHONETOKEN ", cleaned)  # Replace phone numbers with marker
    cleaned = _NUM_RE.sub(" NUMTOKEN ", cleaned)  # Replace leftover standalone digits with marker
    cleaned = cleaned.lower()  # Lowercase text so 'URGENT' and 'urgent' map to the same token
    cleaned = re.sub(r"[^\w\s]", " ", cleaned)  # Strip punctuation while keeping word characters
    cleaned = cleaned.replace("urltoken", "<url>")  # Restore canonical <url> token
    cleaned = cleaned.replace("moneytoken", "<money>")  # Restore canonical <money> token
    cleaned = cleaned.replace("phonetoken", "<phone>")  # Restore canonical <phone> token
    cleaned = cleaned.replace("numtoken", "<num>")  # Restore canonical <num> token
    return re.sub(r"\s+", " ", cleaned).strip()  # Collapse extra spaces and trim edges


def tokenize_sms(text: str, include_bigrams: bool = True) -> List[str]:
    """Preprocess an SMS and split it into unigrams plus optional underscore-joined bigrams."""
    normalized = preprocess_sms(text)  # Clean and normalize entities first
    unigrams = _TOKEN_RE.findall(normalized)  # Extract single word and placeholder tokens
    if not include_bigrams or len(unigrams) < 2:  # Return unigrams only if bigrams disabled or short
        return unigrams  # Return list of unigram strings
    bigrams = [f"{unigrams[i]}_{unigrams[i + 1]}" for i in range(len(unigrams) - 1)]  # Adjacent pairs
    return unigrams + bigrams  # Combine unigrams and bigrams into one token list


def extract_structural_signals(texts: List[str]) -> np.ndarray:
    """Extract 5 numerical structural cues from raw SMS strings (shape: N x 5)."""
    rows: List[List[float]] = []  # Accumulate one 5-element feature vector per SMS
    for raw in texts:  # Inspect raw text BEFORE lowercasing/stripping so caps and '!' survive
        char_len = float(len(raw))  # Total raw message length
        alpha_chars = [ch for ch in raw if ch.isalpha()]  # Collect only alphabetic characters
        upper_count = sum(1 for ch in alpha_chars if ch.isupper())  # Count uppercase letters
        upper_ratio = upper_count / len(alpha_chars) if alpha_chars else 0.0  # Safe division
        exclam_count = float(raw.count("!"))  # Count exclamation marks
        has_url = 1.0 if _URL_RE.search(raw) else 0.0  # Detect URL presence
        has_money_or_phone = 1.0 if (_MONEY_RE.search(raw) or _PHONE_RE.search(raw)) else 0.0  # Detect lure
        rows.append([char_len, upper_ratio, exclam_count, has_url, has_money_or_phone])  # Append vector
    return np.array(rows, dtype=np.float64)  # Convert nested list to 2D float64 NumPy array


class TfidfVectorizer:
    """L2-normalized TF-IDF vectorizer implemented cleanly with NumPy and Python stdlib."""

    def __init__(
        self,
        min_df: int = 2,
        max_features: int = 2000,
        include_bigrams: bool = True,
    ) -> None:
        self.min_df = min_df  # Ignore rare terms appearing in fewer than min_df training messages
        self.max_features = max_features  # Cap vocabulary size to keep vectors compact
        self.include_bigrams = include_bigrams  # Whether to include 2-word phrases
        self.vocabulary_: Dict[str, int] = {}  # Maps token string -> column index in matrix
        self.idf_: np.ndarray = np.array([], dtype=np.float64)  # Learned IDF weight per term

    def fit(self, texts: List[str]) -> "TfidfVectorizer":
        """Learn vocabulary and smooth IDF weights strictly from training texts."""
        n_docs = len(texts)  # Total number of training documents
        doc_freq: Counter = Counter()  # Track how many documents contain each token

        for text in texts:  # Scan each training SMS
            unique_tokens = set(tokenize_sms(text, include_bigrams=self.include_bigrams))  # Unique per doc
            doc_freq.update(unique_tokens)  # Increment document frequency once per document

        filtered = [  # Keep tokens meeting min_df, sorted by frequency then alphabetically
            (tok, df)
            for tok, df in doc_freq.items()
            if df >= self.min_df
        ]
        filtered.sort(key=lambda item: (-item[1], item[0]))  # Highest frequency first, deterministic tiebreak
        selected = filtered[: self.max_features]  # Keep up to max_features terms

        self.vocabulary_ = {tok: idx for idx, (tok, _) in enumerate(selected)}  # Assign column indices
        self.idf_ = np.array(  # Compute smooth IDF: log((1 + N) / (1 + df)) + 1
            [math.log((1.0 + n_docs) / (1.0 + df)) + 1.0 for _, df in selected],
            dtype=np.float64,
        )
        return self  # Return self for convenient method chaining

    def transform(self, texts: List[str]) -> np.ndarray:
        """Convert SMS texts into an L2-normalized (N x V) TF-IDF matrix."""
        if not self.vocabulary_:  # Ensure fit() was called before transform()
            raise RuntimeError("TfidfVectorizer must be fitted before calling transform().")  # Fail clearly

        n_docs = len(texts)  # Number of texts to vectorize
        vocab_size = len(self.vocabulary_)  # Number of vocabulary columns
        matrix = np.zeros((n_docs, vocab_size), dtype=np.float64)  # Pre-allocate dense output matrix

        for row_idx, text in enumerate(texts):  # Vectorize one SMS at a time
            counts = Counter(tokenize_sms(text, include_bigrams=self.include_bigrams))  # Raw term counts
            for tok, tf in counts.items():  # Populate known vocabulary columns
                col_idx = self.vocabulary_.get(tok)  # Look up column index
                if col_idx is not None:  # Ignore out-of-vocabulary words unseen in training
                    sublinear_tf = 1.0 + math.log(tf)  # Dampen repeated identical words in one SMS
                    matrix[row_idx, col_idx] = sublinear_tf * self.idf_[col_idx]  # Multiply TF by IDF

        norms = np.linalg.norm(matrix, axis=1, keepdims=True)  # Compute L2 length of each row vector
        safe_norms = np.where(norms == 0.0, 1.0, norms)  # Avoid division by zero for empty vectors
        return matrix / safe_norms  # Normalize every document vector to unit L2 length

    def fit_transform(self, texts: List[str]) -> np.ndarray:
        """Fit vocabulary/IDF on training texts and return their TF-IDF matrix."""
        return self.fit(texts).transform(texts)  # Fit then transform in one call

    def get_feature_names(self) -> List[str]:
        """Return vocabulary tokens ordered by their column index."""
        ordered = [""] * len(self.vocabulary_)  # Pre-allocate list matching vocab size
        for tok, idx in self.vocabulary_.items():  # Place each token at its column slot
            ordered[idx] = tok  # Assign token string
        return ordered  # Return ordered feature names

    def to_state(self) -> Dict[str, Any]:
        """Serialize fitted vectorizer state into plain JSON-compatible structures."""
        return {
            "min_df": self.min_df,  # Save min_df setting
            "max_features": self.max_features,  # Save max_features cap
            "include_bigrams": self.include_bigrams,  # Save bigram toggle
            "vocabulary": self.vocabulary_,  # Save token -> index mapping
            "idf": self.idf_.tolist(),  # Save IDF weights as Python float list
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "TfidfVectorizer":
        """Reconstruct a fitted TfidfVectorizer from serialized state."""
        vec = cls(
            min_df=int(state["min_df"]),  # Restore min_df
            max_features=int(state["max_features"]),  # Restore max_features
            include_bigrams=bool(state["include_bigrams"]),  # Restore bigram flag
        )
        vec.vocabulary_ = {str(k): int(v) for k, v in state["vocabulary"].items()}  # Restore vocab map
        vec.idf_ = np.array(state["idf"], dtype=np.float64)  # Restore IDF array
        return vec  # Return ready-to-transform vectorizer


class FeaturePipeline:
    """Combines TF-IDF text features with Z-score standardized structural SMS signals."""

    def __init__(
        self,
        min_df: int = 2,
        max_features: int = 2000,
        include_bigrams: bool = True,
    ) -> None:
        self.tfidf = TfidfVectorizer(  # Instantiate underlying TF-IDF vectorizer
            min_df=min_df,
            max_features=max_features,
            include_bigrams=include_bigrams,
        )
        self.signal_mean_: np.ndarray = np.zeros(len(SIGNAL_NAMES), dtype=np.float64)  # Scaler means
        self.signal_std_: np.ndarray = np.ones(len(SIGNAL_NAMES), dtype=np.float64)  # Scaler stds

    def fit(self, texts: List[str]) -> "FeaturePipeline":
        """Fit TF-IDF vocabulary and structural signal scaler ONLY on training texts."""
        self.tfidf.fit(texts)  # Learn vocabulary and IDF from training data
        raw_signals = extract_structural_signals(texts)  # Extract structural features on training data
        self.signal_mean_ = raw_signals.mean(axis=0)  # Compute training mean per structural signal
        stds = raw_signals.std(axis=0)  # Compute training std per structural signal
        self.signal_std_ = np.where(stds == 0.0, 1.0, stds)  # Guard against zero-variance signals
        return self  # Return fitted pipeline

    def transform_tfidf(self, texts: List[str]) -> np.ndarray:
        """Return only non-negative TF-IDF features (ideal for Multinomial Naive Bayes)."""
        return self.tfidf.transform(texts)  # Delegate directly to fitted TF-IDF vectorizer

    def transform_combined(self, texts: List[str]) -> np.ndarray:
        """Return TF-IDF + standardized structural signals (ideal for Logistic Regression)."""
        tfidf_mat = self.tfidf.transform(texts)  # Compute L2-normalized TF-IDF matrix
        raw_signals = extract_structural_signals(texts)  # Extract structural features
        scaled_signals = (raw_signals - self.signal_mean_) / self.signal_std_  # Standardize using train stats
        return np.hstack([tfidf_mat, scaled_signals])  # Concatenate horizontally into (N, V + 5)

    def fit_transform_combined(self, texts: List[str]) -> Tuple[np.ndarray, np.ndarray]:
        """Fit on training texts and return both (tfidf_matrix, combined_matrix)."""
        self.fit(texts)  # Fit both TF-IDF and structural signal scaler
        return self.transform_tfidf(texts), self.transform_combined(texts)  # Return both matrices

    def get_combined_feature_names(self) -> List[str]:
        """Return ordered names for all columns in the combined feature matrix."""
        return self.tfidf.get_feature_names() + list(SIGNAL_NAMES)  # Vocab terms followed by signal names

    def to_state(self) -> Dict[str, Any]:
        """Serialize the complete FeaturePipeline state for saving to disk."""
        return {
            "tfidf": self.tfidf.to_state(),  # Nested TF-IDF state
            "signal_mean": self.signal_mean_.tolist(),  # Training signal means
            "signal_std": self.signal_std_.tolist(),  # Training signal standard deviations
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "FeaturePipeline":
        """Restore a fitted FeaturePipeline from a saved dictionary."""
        tfidf_obj = TfidfVectorizer.from_state(state["tfidf"])  # Restore TF-IDF first
        pipe = cls(  # Create pipeline shell matching saved config
            min_df=tfidf_obj.min_df,
            max_features=tfidf_obj.max_features,
            include_bigrams=tfidf_obj.include_bigrams,
        )
        pipe.tfidf = tfidf_obj  # Attach restored TF-IDF
        pipe.signal_mean_ = np.array(state["signal_mean"], dtype=np.float64)  # Restore signal means
        pipe.signal_std_ = np.array(state["signal_std"], dtype=np.float64)  # Restore signal stds
        return pipe  # Return ready-to-use pipeline


if __name__ == "__main__":  # Quick standalone smoke test using Module 1 (dataset.py)
    from dataset import generate_sms_dataset, stratified_train_test_split  # Import Module 1

    sample_spam = "URGENT! Claim Rs.5000 cash NOW at http://bit.ly/claim-now99 or call +91-9876543210!"
    print("Preprocessed:", preprocess_sms(sample_spam))  # Show normalized entity tokens
    print("Tokens      :", tokenize_sms(sample_spam, include_bigrams=True)[:10])  # Show unigrams + bigrams

    texts, labels = generate_sms_dataset(n_samples=300, seed=42)  # Generate synthetic SMS data
    X_tr, _, X_te, _ = stratified_train_test_split(texts, labels, test_ratio=0.2)  # Split safely
    pipeline = FeaturePipeline(min_df=2, max_features=500)  # Build pipeline
    tr_tfidf, tr_comb = pipeline.fit_transform_combined(X_tr)  # Fit ONLY on training texts
    te_comb = pipeline.transform_combined(X_te)  # Transform unseen test texts
    print(f"Vocab size: {len(pipeline.tfidf.vocabulary_)}")  # Print learned vocab size
    print(f"Train TF-IDF shape: {tr_tfidf.shape} | Combined shape: {tr_comb.shape}")  # Print train shapes
    print(f"Test Combined shape: {te_comb.shape}")  # Print test shape
