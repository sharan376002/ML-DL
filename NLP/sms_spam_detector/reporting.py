"""Module 5: Matplotlib evaluation charts and standalone HTML report generation."""

import html  # Safely escapes SMS text and labels before inserting into HTML
from pathlib import Path  # Manages output chart and report paths cleanly
from typing import Any, Dict, List, Tuple  # Type hints for structured inputs and outputs

import matplotlib  # Plotting library used to generate PNG evaluation figures

matplotlib.use("Agg")  # Use non-GUI backend so charts save cleanly without opening windows
import matplotlib.pyplot as plt  # Pyplot interface for creating figures and axes
import numpy as np  # Builds 2x2 numeric arrays for confusion matrix heatmaps


def plot_confusion_matrices(
    nb_metrics: Dict[str, Any],
    lr_metrics: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Save side-by-side 2x2 confusion matrix heatmaps for Naive Bayes and Logistic Regression."""
    path = Path(output_path)  # Ensure Path object
    path.parent.mkdir(parents=True, exist_ok=True)  # Create output directory if missing

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), dpi=140)  # Create 1x2 subplot grid
    panels = [  # Pair subplot axis, chart title, and metrics dictionary
        (axes[0], "Multinomial Naive Bayes", nb_metrics),
        (axes[1], "Logistic Regression", lr_metrics),
    ]
    class_labels = ["Ham (0)", "Spam (1)"]  # Axis tick labels for actual and predicted classes

    for ax, title, metrics in panels:  # Render one confusion matrix per classifier
        cm = metrics["confusion_matrix"]  # Extract TN, FP, FN, TP counts
        matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=int)  # 2x2 grid
        ax.imshow(matrix, cmap="Blues", aspect="auto")  # Draw shaded cells proportional to count
        ax.set_title(f"{title}\n(F1={metrics['f1_score']:.3f}, AUC={metrics['roc_auc']:.3f})", fontweight="bold")
        ax.set_xticks([0, 1])  # Set x-axis positions for predicted classes
        ax.set_xticklabels(class_labels)  # Label predicted columns
        ax.set_yticks([0, 1])  # Set y-axis positions for true classes
        ax.set_yticklabels(class_labels)  # Label actual rows
        ax.set_xlabel("Predicted Label")  # X-axis title
        ax.set_ylabel("Actual Label")  # Y-axis title

        max_val = max(int(matrix.max()), 1)  # Used to pick contrasting text color on dark cells
        cell_names = [["TN", "FP"], ["FN", "TP"]]  # Standard quadrant labels
        for r in range(2):  # Loop over actual rows
            for c in range(2):  # Loop over predicted columns
                val = int(matrix[r, c])  # Cell count
                txt_color = "white" if val > max_val * 0.55 else "#0f172a"  # Keep text readable
                ax.text(  # Annotate cell with quadrant name and count
                    c, r, f"{cell_names[r][c]}\n{val}",
                    ha="center", va="center", color=txt_color, fontweight="bold", fontsize=11,
                )

    fig.tight_layout()  # Adjust subplot spacing so titles and labels do not overlap
    fig.savefig(path, bbox_inches="tight")  # Write PNG image to disk
    plt.close(fig)  # Free figure memory immediately
    return path  # Return path to saved image


def plot_threshold_tradeoff(
    sweep_results: List[Dict[str, Any]],
    chosen_threshold: float,
    output_path: Path,
) -> Path:
    """Plot Precision, Recall, and F1-score curves across probability cutoff thresholds."""
    path = Path(output_path)  # Ensure Path object
    path.parent.mkdir(parents=True, exist_ok=True)  # Ensure directory exists

    thresholds = [r["threshold"] for r in sweep_results]  # X-axis threshold values
    precisions = [r["precision"] for r in sweep_results]  # Precision curve values
    recalls = [r["recall"] for r in sweep_results]  # Recall curve values
    f1s = [r["f1_score"] for r in sweep_results]  # F1 curve values

    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=140)  # Create single chart figure
    ax.plot(thresholds, precisions, marker="o", linewidth=2, color="#10b981", label="Precision (Ham Safety)")
    ax.plot(thresholds, recalls, marker="s", linewidth=2, color="#ef4444", label="Recall (Spam Caught)")
    ax.plot(thresholds, f1s, marker="^", linewidth=2.2, color="#2563eb", label="F1-Score (Balance)")
    ax.axvline(  # Mark the selected optimal threshold with a vertical dashed line
        chosen_threshold, color="#f59e0b", linestyle="--", linewidth=2,
        label=f"Chosen Threshold ({chosen_threshold:.2f})",
    )

    ax.set_title("Precision / Recall / F1 Trade-Off Across Thresholds", fontweight="bold")  # Title
    ax.set_xlabel("Spam Probability Threshold")  # X-axis label
    ax.set_ylabel("Score (0.0 to 1.0)")  # Y-axis label
    ax.set_ylim(-0.05, 1.08)  # Leave slight margin above 1.0
    ax.grid(True, linestyle="--", alpha=0.5)  # Subtle background grid
    ax.legend(frameon=True)  # Show legend box
    fig.tight_layout()  # Tidy layout
    fig.savefig(path, bbox_inches="tight")  # Save PNG chart
    plt.close(fig)  # Release figure memory
    return path  # Return output path


def plot_top_indicators(
    top_features: Dict[str, List[Tuple[str, float]]],
    output_path: Path,
) -> Path:
    """Draw a horizontal bar chart comparing top Spam vs. Ham indicator weights."""
    path = Path(output_path)  # Ensure Path object
    path.parent.mkdir(parents=True, exist_ok=True)  # Ensure directory exists

    ham_items = list(reversed(top_features["ham_indicators"]))  # Put strongest negative at bottom
    spam_items = list(reversed(top_features["spam_indicators"]))  # Put strongest positive at top
    combined = ham_items + spam_items  # Merge ham (negative) and spam (positive) features

    names = [item[0] for item in combined]  # Feature names for y-axis
    weights = [item[1] for item in combined]  # Learned signed weights for bar lengths
    colors = ["#10b981" if w < 0 else "#ef4444" for w in weights]  # Green=Ham, Red=Spam

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=140)  # Create figure sized for readable labels
    ax.barh(names, weights, color=colors, alpha=0.9)  # Draw horizontal bars
    ax.axvline(0.0, color="#334155", linewidth=1.0)  # Zero reference line separating ham vs spam
    ax.set_title("Top Learned Indicators: Ham (Green) vs. Spam (Red)", fontweight="bold")  # Title
    ax.set_xlabel("Learned Weight / Log-Odds Contribution")  # X-axis label
    ax.grid(axis="x", linestyle="--", alpha=0.5)  # Vertical grid lines
    fig.tight_layout()  # Prevent label clipping
    fig.savefig(path, bbox_inches="tight")  # Write PNG to disk
    plt.close(fig)  # Free memory
    return path  # Return saved file path


def generate_full_report(
    nb_metrics: Dict[str, Any],
    lr_metrics: Dict[str, Any],
    sweep_results: List[Dict[str, Any]],
    chosen_threshold: float,
    top_features: Dict[str, List[Tuple[str, float]]],
    sample_predictions: List[Dict[str, Any]],
    output_dir: Path,
) -> Dict[str, Path]:
    """Create all 3 evaluation charts and compile a standalone HTML dashboard report."""
    out_dir = Path(output_dir)  # Ensure Path object
    out_dir.mkdir(parents=True, exist_ok=True)  # Create outputs folder if missing

    cm_path = plot_confusion_matrices(nb_metrics, lr_metrics, out_dir / "confusion_matrix.png")
    thresh_path = plot_threshold_tradeoff(sweep_results, chosen_threshold, out_dir / "threshold_tradeoff.png")
    ind_path = plot_top_indicators(top_features, out_dir / "top_spam_indicators.png")

    def _model_row(name: str, m: Dict[str, Any]) -> str:  # Format one HTML table row per model
        cm = m["confusion_matrix"]  # Extract confusion matrix counts
        return (
            f"<tr><td><strong>{html.escape(name)}</strong></td>"
            f"<td>{m['threshold']:.2f}</td><td>{m['accuracy']:.4f}</td>"
            f"<td>{m['precision']:.4f}</td><td>{m['recall']:.4f}</td>"
            f"<td>{m['f1_score']:.4f}</td><td>{m['roc_auc']:.4f}</td>"
            f"<td>TP={cm['tp']}, FP={cm['fp']}, FN={cm['fn']}, TN={cm['tn']}</td></tr>"
        )

    sample_rows = "".join(  # Build HTML rows for sample SMS predictions and explanations
        f"<tr><td>{html.escape(item['text'])}</td>"
        f"<td><span class='badge badge-{item['label']}'>{html.escape(item['label'].upper())}</span></td>"
        f"<td>{item['probability'] * 100:.1f}%</td>"
        f"<td><code>{html.escape(', '.join(f['feature'] for f in item['top_factors']))}</code></td></tr>"
        for item in sample_predictions
    ) or "<tr><td colspan='4'>No sample predictions supplied.</td></tr>"

    report_path = out_dir / "spam_report.html"  # Destination HTML dashboard path
    html_text = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>SMS Spam Detector Evaluation Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; padding: 24px; }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    h1 {{ color: #38bdf8; margin-bottom: 4px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 14px; }}
    th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #334155; }}
    th {{ color: #94a3b8; text-transform: uppercase; font-size: 12px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(440px, 1fr)); gap: 16px; margin-bottom: 18px; }}
    img {{ width: 100%; border-radius: 8px; background: #fff; }}
    .badge {{ padding: 3px 9px; border-radius: 999px; font-size: 12px; font-weight: 700; }}
    .badge-ham {{ background: #dcfce7; color: #166534; }}
    .badge-spam {{ background: #fee2e2; color: #991b1b; }}
    code {{ color: #a7f3d0; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>SMS Spam Message Detector &mdash; Evaluation Report</h1>
    <p>Selected Decision Threshold: <strong>{chosen_threshold:.2f}</strong></p>

    <div class="card">
      <h2>Model Comparison (Test Split)</h2>
      <table>
        <thead><tr><th>Model</th><th>Threshold</th><th>Accuracy</th><th>Precision</th><th>Recall</th><th>F1</th><th>ROC-AUC</th><th>Confusion Matrix</th></tr></thead>
        <tbody>
          {_model_row("Multinomial Naive Bayes", nb_metrics)}
          {_model_row("Logistic Regression", lr_metrics)}
        </tbody>
      </table>
    </div>

    <div class="grid">
      <div class="card"><img src="{cm_path.name}" alt="Confusion Matrix" /></div>
      <div class="card"><img src="{thresh_path.name}" alt="Threshold Tradeoff" /></div>
    </div>
    <div class="card"><img src="{ind_path.name}" alt="Top Spam vs Ham Indicators" /></div>

    <div class="card">
      <h2>Sample Message Predictions &amp; Explanations</h2>
      <table>
        <thead><tr><th>SMS Message</th><th>Prediction</th><th>Spam Prob</th><th>Top Trigger Features</th></tr></thead>
        <tbody>{sample_rows}</tbody>
      </table>
    </div>
  </div>
</body>
</html>"""  # Complete HTML report document
    report_path.write_text(html_text, encoding="utf-8")  # Save HTML report to disk

    return {  # Return paths of all generated visualization and report artifacts
        "confusion_matrix": cm_path,
        "threshold_tradeoff": thresh_path,
        "top_indicators": ind_path,
        "html_report": report_path,
    }


if __name__ == "__main__":  # Standalone smoke test connecting Modules 1 through 5
    import tempfile  # Temporary output folder so smoke test leaves workspace clean
    from dataset import generate_sms_dataset, stratified_train_test_split  # Module 1
    from evaluation import (  # Module 4
        compute_classification_metrics,
        explain_prediction,
        find_best_threshold,
        sweep_thresholds,
        top_indicative_features,
    )
    from features import FeaturePipeline  # Module 2
    from models import LogisticRegressionClassifier, MultinomialNaiveBayes  # Module 3

    texts, labels = generate_sms_dataset(n_samples=600, spam_ratio=0.18, seed=42)  # Generate data
    X_tr, y_tr, X_te, y_te = stratified_train_test_split(texts, labels, test_ratio=0.2)  # Split

    pipe = FeaturePipeline(min_df=2, max_features=1000)  # Fit feature extractor on train split
    X_tr_tfidf, X_tr_comb = pipe.fit_transform_combined(X_tr)  # Build training matrices
    nb = MultinomialNaiveBayes().fit(X_tr_tfidf, y_tr)  # Train Naive Bayes
    lr = LogisticRegressionClassifier().fit(X_tr_comb, y_tr)  # Train Logistic Regression

    nb_probs = nb.predict_proba(pipe.transform_tfidf(X_te))  # Test probabilities (NB)
    lr_probs = lr.predict_proba(pipe.transform_combined(X_te))  # Test probabilities (LogReg)

    best_info = find_best_threshold(y_te, lr_probs, min_precision=0.95)  # Tune threshold
    chosen_t = float(best_info["threshold"])  # Extract winning threshold
    nb_m = compute_classification_metrics(y_te, nb_probs, threshold=chosen_t)  # Score NB
    lr_m = compute_classification_metrics(y_te, lr_probs, threshold=chosen_t)  # Score LogReg
    sweep = sweep_thresholds(y_te, lr_probs)  # Build curve points
    top_ind = top_indicative_features(pipe.get_combined_feature_names(), lr.weights_, top_k=6)

    demo_sms = [
        "Your OTP for HDFC Bank login is 884210. Do not share it.",
        "CONGRATULATIONS! Claim Rs.5000 cash prize at http://bit.ly/claim-now99!",
    ]
    demo_probs = lr.predict_proba(pipe.transform_combined(demo_sms))  # Predict demo SMS messages
    samples = [
        {
            "text": msg,
            "label": "spam" if prob >= chosen_t else "ham",
            "probability": float(prob),
            "top_factors": explain_prediction(msg, pipe, lr, top_k=3),
        }
        for msg, prob in zip(demo_sms, demo_probs)
    ]

    with tempfile.TemporaryDirectory() as tmp:  # Write charts + HTML into temp folder and verify
        artifacts = generate_full_report(nb_m, lr_m, sweep, chosen_t, top_ind, samples, Path(tmp))
        for name, artifact_path in artifacts.items():
            print(f"{name:<20}: {artifact_path.name} ({artifact_path.stat().st_size} bytes)")
