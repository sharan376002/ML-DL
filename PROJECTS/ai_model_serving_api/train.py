"""Training pipeline for ML (NumPy Logistic Regression) and DL (PyTorch MLP) models."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from serving.config import ARTIFACTS_DIR


class ChurnMLP(nn.Module):
    """Multi-Layer Perceptron for non-linear customer churn prediction."""

    def __init__(self, input_dim: int = 6, hidden_dims: Tuple[int, int] = (32, 16)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.ReLU(),
            nn.Dropout(p=0.15),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.ReLU(),
            nn.Linear(hidden_dims[1], 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


def _binary_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    y_pred = (y_prob >= 0.5).astype(int)
    accuracy = float(np.mean(y_pred == y_true))
    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    eps = 1e-7
    p_clip = np.clip(y_prob, eps, 1.0 - eps)
    bce = float(-np.mean(y_true * np.log(p_clip) + (1 - y_true) * np.log(1 - p_clip)))
    return {
        "accuracy": round(accuracy, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
        "log_loss": round(bce, 4),
    }


def train_credit_risk_ml(artifacts_dir: Path = ARTIFACTS_DIR, seed: int = 42) -> Path:
    """Train a NumPy L2-regularized Logistic Regression model and export artifacts."""
    rng = np.random.default_rng(seed)
    n_samples = 1800

    age = rng.uniform(21, 68, n_samples)
    annual_income = rng.uniform(20_000, 220_000, n_samples)
    credit_score = rng.uniform(350, 850, n_samples)
    debt_to_income = rng.uniform(0.05, 0.75, n_samples)
    loan_amount = rng.uniform(2_000, 80_000, n_samples)
    employment_years = rng.uniform(0, 35, n_samples)

    X = np.column_stack(
        [age, annual_income, credit_score, debt_to_income, loan_amount, employment_years]
    )

    # Underlying ground-truth log-odds for loan default risk
    logits = (
        -0.02 * (age - 38)
        - 0.015 * ((annual_income - 75_000) / 1_000)
        - 0.014 * (credit_score - 650)
        + 4.5 * (debt_to_income - 0.35)
        + 0.035 * ((loan_amount - 25_000) / 1_000)
        - 0.06 * (employment_years - 5)
        + rng.normal(0.0, 0.35, n_samples)
    )
    probs_true = _sigmoid(logits)
    y = (rng.uniform(0, 1, n_samples) < probs_true).astype(float)

    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) == 0, 1.0, X_train.std(axis=0))
    X_train_s = (X_train - mean) / std
    X_test_s = (X_test - mean) / std

    weights = np.zeros(X_train_s.shape[1], dtype=np.float64)
    bias = 0.0
    lr = 0.15
    l2_reg = 0.01

    for _ in range(700):
        preds = _sigmoid(X_train_s @ weights + bias)
        err = preds - y_train
        grad_w = (X_train_s.T @ err) / len(y_train) + l2_reg * weights
        grad_b = float(np.mean(err))
        weights -= lr * grad_w
        bias -= lr * grad_b

    test_probs = _sigmoid(X_test_s @ weights + bias)
    metrics = _binary_metrics(y_test, test_probs)

    model_dir = Path(artifacts_dir) / "credit_risk_logreg" / "1.0.0"
    model_dir.mkdir(parents=True, exist_ok=True)
    np.savez(model_dir / "weights.npz", weights=weights, bias=np.array([bias]), mean=mean, std=std)

    metadata = {
        "model_name": "credit_risk_logreg",
        "version": "1.0.0",
        "framework": "numpy_ml",
        "task": "binary_classification",
        "artifact_format": "weights.npz",
        "is_default": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "labels": {"0": "Low Default Risk", "1": "High Default Risk"},
        "features": [
            {"name": "age", "min_value": 18.0, "max_value": 100.0, "description": "Applicant age in years"},
            {"name": "annual_income", "min_value": 0.0, "max_value": 10000000.0, "description": "Annual gross income"},
            {"name": "credit_score", "min_value": 300.0, "max_value": 900.0, "description": "Credit bureau score"},
            {"name": "debt_to_income", "min_value": 0.0, "max_value": 2.0, "description": "Debt-to-income ratio (0-1 typical)"},
            {"name": "loan_amount", "min_value": 100.0, "max_value": 5000000.0, "description": "Requested loan amount"},
            {"name": "employment_years", "min_value": 0.0, "max_value": 60.0, "description": "Years at current/recent job"},
        ],
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_dir


def train_customer_churn_dl(artifacts_dir: Path = ARTIFACTS_DIR, seed: int = 42) -> Path:
    """Train a PyTorch MLP neural network for customer churn prediction and export artifacts."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    n_samples = 2200

    tenure_months = rng.uniform(1, 72, n_samples)
    monthly_spend = rng.uniform(15, 250, n_samples)
    support_tickets = rng.integers(0, 12, n_samples).astype(float)
    login_frequency = rng.uniform(0, 30, n_samples)
    contract_months = rng.choice([1.0, 12.0, 24.0], size=n_samples)
    satisfaction_score = rng.uniform(1.0, 5.0, n_samples)

    X = np.column_stack(
        [
            tenure_months,
            monthly_spend,
            support_tickets,
            login_frequency,
            contract_months,
            satisfaction_score,
        ]
    )

    # Non-linear churn dynamics (interactions + thresholds)
    risk_score = (
        0.55 * (support_tickets >= 4).astype(float) * (5.0 - satisfaction_score)
        - 0.045 * tenure_months
        - 0.08 * login_frequency
        - 0.06 * contract_months
        + 0.012 * np.maximum(monthly_spend - 130.0, 0.0)
        - 0.8 * (satisfaction_score - 2.8)
        + 1.15
        + rng.normal(0.0, 0.3, n_samples)
    )
    y = (rng.uniform(0, 1, n_samples) < _sigmoid(risk_score)).astype(np.float32)

    split = int(0.8 * n_samples)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    mean = X_train.mean(axis=0)
    std = np.where(X_train.std(axis=0) == 0, 1.0, X_train.std(axis=0))
    X_train_t = torch.tensor((X_train - mean) / std, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32)
    X_test_t = torch.tensor((X_test - mean) / std, dtype=torch.float32)

    model = ChurnMLP(input_dim=6, hidden_dims=(32, 16))
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.015, weight_decay=1e-4)

    model.train()
    batch_size = 128
    for _ in range(45):
        perm = torch.randperm(len(X_train_t))
        for start in range(0, len(X_train_t), batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(X_train_t[idx])
            loss = criterion(logits, y_train_t[idx])
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        test_probs = torch.sigmoid(model(X_test_t)).numpy()
    metrics = _binary_metrics(y_test, test_probs)

    model_dir = Path(artifacts_dir) / "customer_churn_mlp" / "1.0.0"
    model_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {
            "state_dict": model.state_dict(),
            "input_dim": 6,
            "hidden_dims": [32, 16],
            "mean": torch.tensor(mean, dtype=torch.float32),
            "std": torch.tensor(std, dtype=torch.float32),
        },
        model_dir / "model.pt",
    )

    metadata = {
        "model_name": "customer_churn_mlp",
        "version": "1.0.0",
        "framework": "pytorch_dl",
        "task": "binary_classification",
        "artifact_format": "model.pt",
        "is_default": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metrics": metrics,
        "labels": {"0": "Retained", "1": "Likely to Churn"},
        "features": [
            {"name": "tenure_months", "min_value": 0.0, "max_value": 240.0, "description": "Months as an active customer"},
            {"name": "monthly_spend", "min_value": 0.0, "max_value": 50000.0, "description": "Average monthly subscription spend"},
            {"name": "support_tickets", "min_value": 0.0, "max_value": 200.0, "description": "Support tickets opened in last 90 days"},
            {"name": "login_frequency", "min_value": 0.0, "max_value": 500.0, "description": "Monthly active logins"},
            {"name": "contract_months", "min_value": 1.0, "max_value": 60.0, "description": "Contract commitment length (1, 12, 24)"},
            {"name": "satisfaction_score", "min_value": 1.0, "max_value": 5.0, "description": "Customer CSAT score (1-5)"},
        ],
    }
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model_dir


def train_all_models(artifacts_dir: Path = ARTIFACTS_DIR) -> List[Path]:
    """Train and export both ML and PyTorch DL models."""
    ml_dir = train_credit_risk_ml(artifacts_dir=artifacts_dir)
    dl_dir = train_customer_churn_dl(artifacts_dir=artifacts_dir)
    return [ml_dir, dl_dir]


if __name__ == "__main__":
    paths = train_all_models()
    for p in paths:
        print(f"Trained & exported artifact: {p}")
