"""Module 4: Classification metrics, threshold tuning, ROC-AUC, and prediction explainability."""

from typing import Any, Dict, List, Optional, Tuple, Union  # Type hints for clean interfaces

import numpy as np  # Vectorized array math for metrics and feature contributions

from features import FeaturePipeline  # Used to transform single SMS texts for explanation
from models import LogisticRegressionClassifier, MultinomialNaiveBayes  # Supported classifiers

ModelType = Union[MultinomialNaiveBayes, LogisticRegressionClassifier]  # Union of both model types


def compute_confusion_matrix(
    y_true: Union[List[int], np.ndarray],
    y_pred: Union[List[int], np.ndarray],
) -> Dict[str, int]:
    """Compute TN, FP, FN, and TP counts for binary classification (0=ham, 1=spam)."""
    yt = np.asarray(y_true, dtype=int)  # Ground-truth binary labels
    yp = np.asarray(y_pred, dtype=int)  # Predicted binary labels
    tp = int(np.sum((yt == 1) & (yp == 1)))  # Spam correctly caught as spam
    tn = int(np.sum((yt == 0) & (yp == 0)))  # Ham correctly kept as ham
    fp = int(np.sum((yt == 0) & (yp == 1)))  # False alarm: ham wrongly blocked as spam
    fn = int(np.sum((yt == 1) & (yp == 0)))  # Missed spam: spam that slipped into inbox
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}  # Return standard 2x2 counts


def compute_roc_auc(
    y_true: Union[List[int], np.ndarray],
    y_prob: Union[List[float], np.ndarray],
) -> float:
    """Compute ROC-AUC across all probability thresholds using trapezoidal integration."""
    yt = np.asarray(y_true, dtype=int)  # True binary labels
    yp = np.asarray(y_prob, dtype=float)  # Predicted spam probabilities
    n_pos = int(np.sum(yt == 1))  # Total spam samples
    n_neg = int(np.sum(yt == 0))  # Total ham samples
    if n_pos == 0 or n_neg == 0:  # ROC-AUC is undefined if only one class exists
        return 0.0  # Return neutral fallback

    order = np.argsort(-yp, kind="mergesort")  # Sort predictions from highest spam prob to lowest
    sorted_y = yt[order]  # Reorder ground-truth labels to match descending probabilities
    tps = np.cumsum(sorted_y == 1)  # Cumulative true positives as threshold lowers
    fps = np.cumsum(sorted_y == 0)  # Cumulative false positives as threshold lowers

    tpr = np.concatenate([[0.0], tps / n_pos])  # True Positive Rate starting at (0, 0)
    fpr = np.concatenate([[0.0], fps / n_neg])  # False Positive Rate starting at (0, 0)
    auc = float(np.trapezoid(tpr, fpr))  # Compute area under ROC curve via trapezoidal rule
    return round(auc, 4)  # Return rounded AUC score in [0.0, 1.0]


def compute_classification_metrics(
    y_true: Union[List[int], np.ndarray],
    y_prob: Union[List[float], np.ndarray],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Compute imbalance-aware metrics (Precision, Recall, F1, ROC-AUC, and Confusion Matrix)."""
    yt = np.asarray(y_true, dtype=int)  # True labels
    yp_prob = np.asarray(y_prob, dtype=float)  # Predicted spam probabilities
    y_pred = (yp_prob >= threshold).astype(int)  # Apply cutoff threshold to get 0/1 decisions

    cm = compute_confusion_matrix(yt, y_pred)  # Calculate TN, FP, FN, TP
    tp, tn, fp, fn = cm["tp"], cm["tn"], cm["fp"], cm["fn"]  # Unpack confusion counts
    total = max(len(yt), 1)  # Guard against empty input arrays

    accuracy = (tp + tn) / total  # Overall fraction correct (can mislead when imbalanced)
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0  # Of flagged spam, how much was real spam
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Of all real spam, how much did we catch
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0  # Fraction of ham kept safe from false alarms

    return {  # Return structured metrics dictionary
        "threshold": round(float(threshold), 3),  # Threshold used for binary decision
        "accuracy": round(accuracy, 4),  # Overall accuracy
        "precision": round(precision, 4),  # Spam precision (controls false alarms)
        "recall": round(recall, 4),  # Spam recall (controls missed spam)
        "f1_score": round(f1, 4),  # Harmonic mean of precision and recall
        "specificity": round(specificity, 4),  # Ham preservation rate
        "roc_auc": compute_roc_auc(yt, yp_prob),  # Threshold-independent ranking quality
        "confusion_matrix": cm,  # Nested TN/FP/FN/TP dict
    }


def sweep_thresholds(
    y_true: Union[List[int], np.ndarray],
    y_prob: Union[List[float], np.ndarray],
    thresholds: Optional[List[float]] = None,
) -> List[Dict[str, Any]]:
    """Evaluate Precision, Recall, F1, FP, and FN across candidate probability cutoffs."""
    grid = thresholds or [round(0.10 + 0.05 * i, 2) for i in range(17)]  # 0.10 to 0.90 step 0.05
    return [compute_classification_metrics(y_true, y_prob, threshold=t) for t in grid]  # Score each cutoff


def find_best_threshold(
    y_true: Union[List[int], np.ndarray],
    y_prob: Union[List[float], np.ndarray],
    min_precision: float = 0.95,
) -> Dict[str, Any]:
    """Select threshold maximizing F1 while keeping precision >= min_precision when possible."""
    candidates = sweep_thresholds(y_true, y_prob)  # Evaluate all candidate thresholds
    high_prec = [c for c in candidates if c["precision"] >= min_precision]  # Filter safe-precision cutoffs
    pool = high_prec if high_prec else candidates  # Fall back to full pool if min_precision unreachable
    best = max(pool, key=lambda c: (c["f1_score"], c["precision"], -abs(c["threshold"] - 0.5)))
    return best  # Return winning threshold metrics dictionary


def top_indicative_features(
    feature_names: List[str],
    scores: np.ndarray,
    top_k: int = 10,
) -> Dict[str, List[Tuple[str, float]]]:
    """Extract the strongest positive (spam) and negative (ham) features learned by a model."""
    if len(feature_names) != len(scores):  # Verify feature names align with weight vector length
        raise ValueError("feature_names length must match scores length.")  # Fail on mismatch

    spam_idx = np.argsort(scores)[::-1][:top_k]  # Indices with largest positive spam weights
    ham_idx = np.argsort(scores)[:top_k]  # Indices with most negative ham weights
    return {
        "spam_indicators": [(feature_names[i], round(float(scores[i]), 4)) for i in spam_idx],
        "ham_indicators": [(feature_names[i], round(float(scores[i]), 4)) for i in ham_idx],
    }


def explain_prediction(
    text: str,
    pipeline: FeaturePipeline,
    model: ModelType,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Explain which words or structural signals drove the prediction for one SMS message."""
    if isinstance(model, LogisticRegressionClassifier):  # Use combined vector x * w contributions
        vec = pipeline.transform_combined([text])[0]  # Transform single SMS into (V + 5) vector
        names = pipeline.get_combined_feature_names()  # Matching names for TF-IDF + 5 signals
        tfidf_dim = len(pipeline.tfidf.vocabulary_)  # Boundary separating TF-IDF from structural signals
        contribs = vec * model.weights_  # Linear log-odds contribution per feature
        # Keep only active TF-IDF words (vec > 0) or any structural signal (index >= tfidf_dim)
        active_idx = [i for i in range(len(vec)) if i >= tfidf_dim or vec[i] > 0.0]
    elif isinstance(model, MultinomialNaiveBayes):  # Use TF-IDF weight * log-odds ratio
        vec = pipeline.transform_tfidf([text])[0]  # Transform SMS into (V,) TF-IDF vector
        names = pipeline.tfidf.get_feature_names()  # Vocabulary names
        contribs = vec * model.feature_log_odds()  # Weighted log-likelihood difference per token
        active_idx = [i for i in range(len(vec)) if vec[i] > 0.0]  # Only words present in this SMS
    else:  # Reject unsupported classifier objects cleanly
        raise TypeError(f"Unsupported model type for explanation: {type(model).__name__}")

    active_idx.sort(key=lambda i: abs(contribs[i]), reverse=True)  # Rank by strongest absolute impact
    explanations: List[Dict[str, Any]] = []  # Build human-readable top-k factor list
    for i in active_idx[:top_k]:  # Take top_k strongest contributors
        val = float(contribs[i])  # Contribution magnitude and sign
        explanations.append(
            {
                "feature": names[i],  # Word, bigram, or structural signal name
                "contribution": round(val, 4),  # Signed contribution to spam log-odds
                "direction": "pushes_spam" if val >= 0 else "pushes_ham",  # Direction of influence
            }
        )
    return explanations  # Return ordered explanation list


if __name__ == "__main__":  # Standalone integration test connecting Modules 1, 2, 3, and 4
    from dataset import generate_sms_dataset, stratified_train_test_split  # Module 1
    from models import LogisticRegressionClassifier, MultinomialNaiveBayes  # Module 3

    texts, labels = generate_sms_dataset(n_samples=600, spam_ratio=0.18, seed=42)  # Generate corpus
    X_tr, y_tr, X_te, y_te = stratified_train_test_split(texts, labels, test_ratio=0.2)  # Split safely

    pipe = FeaturePipeline(min_df=2, max_features=1000)  # Initialize Module 2 feature pipeline
    X_tr_tfidf, X_tr_comb = pipe.fit_transform_combined(X_tr)  # Fit ONLY on train split
    X_te_tfidf = pipe.transform_tfidf(X_te)  # Transform test set for Naive Bayes
    X_te_comb = pipe.transform_combined(X_te)  # Transform test set for Logistic Regression

    nb = MultinomialNaiveBayes(alpha=1.0).fit(X_tr_tfidf, y_tr)  # Train Naive Bayes
    lr = LogisticRegressionClassifier(lr=0.8, l2_reg=0.005, epochs=400).fit(X_tr_comb, y_tr)  # Train LogReg

    nb_probs = nb.predict_proba(X_te_tfidf)  # Predicted probabilities on test set (NB)
    lr_probs = lr.predict_proba(X_te_comb)  # Predicted probabilities on test set (LogReg)

    print("Naive Bayes Metrics       :", compute_classification_metrics(y_te, nb_probs, threshold=0.5))
    print("Logistic Regression Metrics:", compute_classification_metrics(y_te, lr_probs, threshold=0.5))
    print("Best Threshold (LogReg)   :", find_best_threshold(y_te, lr_probs, min_precision=0.95))

    top_words = top_indicative_features(pipe.get_combined_feature_names(), lr.weights_, top_k=5)
    print("\nTop 5 Spam Indicators:", top_words["spam_indicators"])  # Words/signals driving spam
    print("Top 5 Ham Indicators :", top_words["ham_indicators"])  # Words/signals driving ham

    sample_msg = "URGENT! Claim Rs.5000 cash prize at http://bit.ly/claim-now99!"
    print(f"\nExplanation for: {sample_msg!r}")  # Show why sample SMS was flagged
    for item in explain_prediction(sample_msg, pipe, lr, top_k=5):
        print(" ", item)  # Print each top contributing feature
