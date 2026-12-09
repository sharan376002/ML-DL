"""Module 3: Multinomial Naive Bayes, L2 Logistic Regression, and model bundle persistence."""

import json  # Serializes trained model weights and feature pipeline cleanly to JSON
from pathlib import Path  # Handles artifact paths across operating systems
from typing import Any, Dict, List, Tuple  # Type hints for clarity

import numpy as np  # Vectorized linear algebra for fast training and inference

from features import FeaturePipeline  # Used by save/load bundle helpers


def _sigmoid(z: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid mapping logits to probabilities in (0, 1)."""
    z_clip = np.clip(z, -35.0, 35.0)  # Prevent exp overflow on extreme positive/negative logits
    return 1.0 / (1.0 + np.exp(-z_clip))  # Standard sigmoid formula


class MultinomialNaiveBayes:
    """Probabilistic text classifier using Laplace smoothing in log-probability space."""

    def __init__(self, alpha: float = 1.0) -> None:
        if alpha <= 0.0:  # Require positive smoothing constant so log(0) never happens
            raise ValueError("alpha must be > 0 for Laplace smoothing.")  # Fail fast on invalid alpha
        self.alpha = alpha  # Additive smoothing hyperparameter (1.0 = Laplace smoothing)
        self.class_log_prior_: np.ndarray = np.zeros(2, dtype=np.float64)  # [log P(ham), log P(spam)]
        self.feature_log_prob_: np.ndarray = np.array([], dtype=np.float64)  # Shape (2, V)

    def fit(self, X_tfidf: np.ndarray, y: List[int] | np.ndarray) -> "MultinomialNaiveBayes":
        """Learn class priors and smoothed word likelihoods from non-negative TF-IDF features."""
        y_arr = np.asarray(y, dtype=int)  # Convert labels list into integer NumPy array
        if np.any(X_tfidf < 0):  # Multinomial NB requires non-negative feature weights
            raise ValueError("MultinomialNaiveBayes requires non-negative features (use TF-IDF).")
        n_samples, n_features = X_tfidf.shape  # Extract document count and vocabulary size

        priors = np.zeros(2, dtype=np.float64)  # Allocate array for log-priors of classes 0 and 1
        likelihoods = np.zeros((2, n_features), dtype=np.float64)  # Allocate (2 x V) matrix

        for cls in (0, 1):  # Estimate parameters separately for ham (0) and spam (1)
            mask = y_arr == cls  # Select rows belonging to current class
            cls_count = int(np.sum(mask))  # Count samples in this class
            if cls_count == 0:  # Guard against missing class in training data
                raise ValueError(f"Class {cls} has 0 training samples.")  # Require both classes
            priors[cls] = np.log(cls_count / n_samples)  # Log prior probability log P(c)

            feature_sums = X_tfidf[mask].sum(axis=0)  # Sum TF-IDF weights per word in this class
            total_weight = float(feature_sums.sum())  # Total TF-IDF mass for this class
            smoothed_num = feature_sums + self.alpha  # Add alpha to every feature count
            smoothed_den = total_weight + self.alpha * n_features  # Normalize across vocabulary
            likelihoods[cls] = np.log(smoothed_num / smoothed_den)  # Store log P(word | class)

        self.class_log_prior_ = priors  # Save learned log-priors
        self.feature_log_prob_ = likelihoods  # Save learned log-likelihood matrix
        return self  # Return fitted estimator

    def predict_proba(self, X_tfidf: np.ndarray) -> np.ndarray:
        """Return P(spam | x) for each row in X_tfidf using log-sum-exp normalization."""
        if self.feature_log_prob_.size == 0:  # Ensure fit() ran before prediction
            raise RuntimeError("MultinomialNaiveBayes must be fitted before predict_proba().")
        joint_log = X_tfidf @ self.feature_log_prob_.T + self.class_log_prior_  # Shape (N, 2)
        max_log = np.max(joint_log, axis=1, keepdims=True)  # Subtract row max for numerical stability
        exp_scores = np.exp(joint_log - max_log)  # Convert stabilized log-scores back to linear space
        probs = exp_scores / np.sum(exp_scores, axis=1, keepdims=True)  # Normalize rows to sum to 1
        return probs[:, 1]  # Return column 1 = probability of spam

    def predict(self, X_tfidf: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Convert spam probabilities into binary class predictions using a decision threshold."""
        return (self.predict_proba(X_tfidf) >= threshold).astype(int)  # 1 if >= threshold else 0

    def feature_log_odds(self) -> np.ndarray:
        """Return log P(w|spam) - log P(w|ham) per word (>0 indicates spam, <0 indicates ham)."""
        return self.feature_log_prob_[1] - self.feature_log_prob_[0]  # Positive means spam indicator

    def to_state(self) -> Dict[str, Any]:
        """Serialize model parameters to JSON-friendly dictionary."""
        return {
            "alpha": self.alpha,  # Smoothing hyperparameter
            "class_log_prior": self.class_log_prior_.tolist(),  # Priors list
            "feature_log_prob": self.feature_log_prob_.tolist(),  # Likelihood matrix as nested list
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "MultinomialNaiveBayes":
        """Restore a fitted MultinomialNaiveBayes instance from saved state."""
        model = cls(alpha=float(state["alpha"]))  # Re-create with saved alpha
        model.class_log_prior_ = np.array(state["class_log_prior"], dtype=np.float64)  # Restore priors
        model.feature_log_prob_ = np.array(state["feature_log_prob"], dtype=np.float64)  # Restore weights
        return model  # Return ready-to-predict model


class LogisticRegressionClassifier:
    """L2-regularized binary Logistic Regression with optional class-balance weighting."""

    def __init__(
        self,
        lr: float = 0.8,
        l2_reg: float = 0.005,
        epochs: int = 400,
        balanced_weights: bool = True,
    ) -> None:
        self.lr = lr  # Gradient descent step size
        self.l2_reg = l2_reg  # L2 penalty strength to prevent overfitting on rare words
        self.epochs = epochs  # Number of full passes over training data
        self.balanced_weights = balanced_weights  # Upweight minority spam samples during training
        self.weights_: np.ndarray = np.array([], dtype=np.float64)  # Learned feature weights
        self.bias_: float = 0.0  # Learned intercept term

    def fit(self, X: np.ndarray, y: List[int] | np.ndarray) -> "LogisticRegressionClassifier":
        """Optimize Binary Cross-Entropy + L2 penalty using batch gradient descent."""
        y_arr = np.asarray(y, dtype=np.float64)  # Convert labels to float64 array (0.0 or 1.0)
        n_samples, n_features = X.shape  # Get dataset dimensions

        if self.balanced_weights:  # Compute inverse-frequency class weights for imbalanced SMS data
            n_pos = max(float(np.sum(y_arr == 1.0)), 1.0)  # Count spam examples
            n_neg = max(float(np.sum(y_arr == 0.0)), 1.0)  # Count ham examples
            w_pos = n_samples / (2.0 * n_pos)  # Higher weight for minority spam class
            w_neg = n_samples / (2.0 * n_neg)  # Weight for majority ham class
            sample_weights = np.where(y_arr == 1.0, w_pos, w_neg)  # Assign per-sample weight
        else:  # Equal weight (1.0) for every sample
            sample_weights = np.ones(n_samples, dtype=np.float64)  # Uniform weights

        weights = np.zeros(n_features, dtype=np.float64)  # Initialize feature weights to zero
        bias = 0.0  # Initialize bias term to zero
        weight_sum = float(np.sum(sample_weights))  # Sum of sample weights for normalized gradients

        for _ in range(self.epochs):  # Run gradient descent iterations
            logits = X @ weights + bias  # Linear combination z = w^T x + b
            probs = _sigmoid(logits)  # Convert logits to probabilities in (0, 1)
            weighted_err = sample_weights * (probs - y_arr)  # Weighted prediction residuals
            grad_w = (X.T @ weighted_err) / weight_sum + self.l2_reg * weights  # Gradient + L2 decay
            grad_b = float(np.sum(weighted_err)) / weight_sum  # Bias gradient (unregularized)
            weights -= self.lr * grad_w  # Update feature weights opposite to gradient
            bias -= self.lr * grad_b  # Update intercept

        self.weights_ = weights  # Store final learned weights
        self.bias_ = bias  # Store final learned bias
        return self  # Return fitted classifier

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict P(spam | x) for each row in feature matrix X."""
        if self.weights_.size == 0:  # Ensure model was fitted before inference
            raise RuntimeError("LogisticRegressionClassifier must be fitted before predict_proba().")
        return _sigmoid(X @ self.weights_ + self.bias_)  # Apply sigmoid to linear logits

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        """Convert predicted probabilities into 0/1 labels using the given threshold."""
        return (self.predict_proba(X) >= threshold).astype(int)  # 1 if >= threshold else 0

    def to_state(self) -> Dict[str, Any]:
        """Serialize model hyperparameters and learned weights into JSON-safe types."""
        return {
            "lr": self.lr,  # Learning rate
            "l2_reg": self.l2_reg,  # L2 penalty
            "epochs": self.epochs,  # Training epochs
            "balanced_weights": self.balanced_weights,  # Class weighting toggle
            "weights": self.weights_.tolist(),  # Weight vector as Python float list
            "bias": self.bias_,  # Scalar intercept
        }

    @classmethod
    def from_state(cls, state: Dict[str, Any]) -> "LogisticRegressionClassifier":
        """Reconstruct a fitted LogisticRegressionClassifier from saved state."""
        model = cls(
            lr=float(state["lr"]),  # Restore learning rate
            l2_reg=float(state["l2_reg"]),  # Restore L2 penalty
            epochs=int(state["epochs"]),  # Restore epochs
            balanced_weights=bool(state["balanced_weights"]),  # Restore weighting flag
        )
        model.weights_ = np.array(state["weights"], dtype=np.float64)  # Restore weight vector
        model.bias_ = float(state["bias"])  # Restore bias scalar
        return model  # Return ready-to-predict model


def save_model_bundle(
    bundle_path: Path,
    pipeline: FeaturePipeline,
    nb_model: MultinomialNaiveBayes,
    lr_model: LogisticRegressionClassifier,
    threshold: float = 0.5,
) -> Path:
    """Save the fitted FeaturePipeline, both trained classifiers, and threshold to one JSON file."""
    path = Path(bundle_path)  # Ensure Path object
    path.parent.mkdir(parents=True, exist_ok=True)  # Create artifacts directory if missing
    bundle = {  # Assemble complete serving bundle
        "threshold": float(threshold),  # Recommended decision threshold
        "pipeline": pipeline.to_state(),  # Vocabulary, IDF, and structural signal scaler
        "naive_bayes": nb_model.to_state(),  # Fitted Multinomial NB state
        "logistic_regression": lr_model.to_state(),  # Fitted Logistic Regression state
    }
    path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")  # Persist cleanly as UTF-8 JSON
    return path  # Return saved file path


def load_model_bundle(
    bundle_path: Path,
) -> Tuple[FeaturePipeline, MultinomialNaiveBayes, LogisticRegressionClassifier, float]:
    """Load the saved FeaturePipeline, both trained classifiers, and threshold from disk."""
    path = Path(bundle_path)  # Ensure Path object
    if not path.exists():  # Fail clearly if bundle has not been trained yet
        raise FileNotFoundError(f"Model bundle not found: {path}")  # Report missing file
    raw = json.loads(path.read_text(encoding="utf-8"))  # Parse JSON bundle
    pipeline = FeaturePipeline.from_state(raw["pipeline"])  # Restore fitted feature pipeline
    nb_model = MultinomialNaiveBayes.from_state(raw["naive_bayes"])  # Restore Naive Bayes model
    lr_model = LogisticRegressionClassifier.from_state(raw["logistic_regression"])  # Restore LogReg
    threshold = float(raw.get("threshold", 0.5))  # Restore saved probability threshold
    return pipeline, nb_model, lr_model, threshold  # Return complete restored bundle


if __name__ == "__main__":  # Standalone integration test connecting Modules 1, 2, and 3
    import tempfile  # Creates temporary folder so test save/load leaves workspace clean
    from dataset import generate_sms_dataset, stratified_train_test_split  # Module 1

    texts, labels = generate_sms_dataset(n_samples=600, spam_ratio=0.18, seed=42)  # Generate SMS data
    X_tr, y_tr, X_te, y_te = stratified_train_test_split(texts, labels, test_ratio=0.2)  # Split data

    pipe = FeaturePipeline(min_df=2, max_features=1000)  # Initialize feature extractor (Module 2)
    X_tr_tfidf, X_tr_comb = pipe.fit_transform_combined(X_tr)  # Fit only on training messages
    X_te_tfidf = pipe.transform_tfidf(X_te)  # Transform unseen test messages for NB
    X_te_comb = pipe.transform_combined(X_te)  # Transform unseen test messages for LogReg

    nb = MultinomialNaiveBayes(alpha=1.0).fit(X_tr_tfidf, y_tr)  # Train Naive Bayes
    lr = LogisticRegressionClassifier(lr=0.8, l2_reg=0.005, epochs=400).fit(X_tr_comb, y_tr)  # Train LogReg

    nb_acc = float(np.mean(nb.predict(X_te_tfidf) == np.asarray(y_te)))  # Evaluate NB accuracy
    lr_acc = float(np.mean(lr.predict(X_te_comb) == np.asarray(y_te)))  # Evaluate LogReg accuracy
    print(f"Test Accuracy -> Naive Bayes: {nb_acc:.4f} | Logistic Regression: {lr_acc:.4f}")

    with tempfile.TemporaryDirectory() as tmp:  # Test save & load round-trip
        saved = save_model_bundle(Path(tmp) / "bundle.json", pipe, nb, lr, threshold=0.55)
        r_pipe, r_nb, r_lr, r_th = load_model_bundle(saved)  # Reload saved models
        sample_msgs = [
            "Your OTP for SBI NetBanking is 491022. Do not share it.",  # Legitimate OTP (ham)
            "CONGRATULATIONS! Claim Rs.5000 cash prize at http://bit.ly/claim-now99!",  # Spam lure
        ]
        p_nb = r_nb.predict_proba(r_pipe.transform_tfidf(sample_msgs))  # Run restored NB
        p_lr = r_lr.predict_proba(r_pipe.transform_combined(sample_msgs))  # Run restored LogReg
        print(f"Saved threshold: {r_th}")  # Confirm threshold persisted
        print(f"Sample Ham  spam prob -> NB: {p_nb[0]:.4f}, LogReg: {p_lr[0]:.4f}")
        print(f"Sample Spam spam prob -> NB: {p_nb[1]:.4f}, LogReg: {p_lr[1]:.4f}")
