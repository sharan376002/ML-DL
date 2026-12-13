"""Module 6: CLI entrypoint, training orchestrator, and live SMS spam detector."""

import argparse  # Parses command-line flags (--demo, --train, --check, --csv)
from pathlib import Path  # Handles artifact and report directory paths cleanly
from typing import Any, Dict, List, Optional  # Type hints for clean function signatures

from dataset import (  # Module 1: Data loading, generation, stats, and stratified splitting
    dataset_stats,
    generate_sms_dataset,
    load_csv_dataset,
    stratified_train_test_split,
)
from evaluation import (  # Module 4: Metrics, threshold tuning, and prediction explainability
    compute_classification_metrics,
    explain_prediction,
    find_best_threshold,
    sweep_thresholds,
    top_indicative_features,
)
from features import FeaturePipeline  # Module 2: SMS preprocessing + TF-IDF + structural signals
from models import (  # Module 3: Naive Bayes, Logistic Regression, and JSON bundle persistence
    LogisticRegressionClassifier,
    MultinomialNaiveBayes,
    load_model_bundle,
    save_model_bundle,
)
from reporting import generate_full_report  # Module 5: Matplotlib charts and HTML dashboard

PROJECT_ROOT = Path(__file__).resolve().parent  # Base directory of sms_spam_detector
DEFAULT_BUNDLE_PATH = PROJECT_ROOT / "artifacts" / "spam_model.json"  # Saved model bundle location
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "outputs"  # Directory for PNG charts and HTML report

_DEMO_MESSAGES: List[str] = [  # Sample messages evaluated at the end of --demo / --train
    "Your OTP for HDFC Bank login is 482910. Do not share it with anyone.",  # Legitimate bank OTP
    "Hey Priya, are we still meeting at 17:30 near Coffee Day?",  # Casual personal ham
    "CONGRATULATIONS! You WON $1000 cash prize! Claim NOW at http://bit.ly/claim-now99!",  # Prize spam
    "URGENT: Your SBI NetBanking KYC expired! Update immediately: https://secure-verify-kyc.xyz/login",
]


def train_and_evaluate(
    csv_path: Optional[Path] = None,
    n_samples: int = 800,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
) -> Dict[str, Any]:
    """Run the full training, evaluation, threshold-tuning, saving, and reporting pipeline."""
    if csv_path is not None:  # Load user-supplied CSV dataset if --csv was provided
        texts, labels = load_csv_dataset(csv_path)  # Parse custom SMS CSV
        source_name = str(csv_path)  # Track dataset origin for display
    else:  # Otherwise generate synthetic imbalanced SMS corpus
        texts, labels = generate_sms_dataset(n_samples=n_samples, spam_ratio=0.18, seed=42)
        source_name = f"synthetic ({n_samples} samples)"  # Record synthetic source

    X_tr, y_tr, X_te, y_te = stratified_train_test_split(texts, labels, test_ratio=0.2, seed=42)

    pipeline = FeaturePipeline(min_df=2, max_features=1500, include_bigrams=True)  # Init features
    X_tr_tfidf, X_tr_comb = pipeline.fit_transform_combined(X_tr)  # Fit ONLY on training split
    X_te_tfidf = pipeline.transform_tfidf(X_te)  # Transform test split for Naive Bayes
    X_te_comb = pipeline.transform_combined(X_te)  # Transform test split for Logistic Regression

    nb_model = MultinomialNaiveBayes(alpha=1.0).fit(X_tr_tfidf, y_tr)  # Train Naive Bayes baseline
    lr_model = LogisticRegressionClassifier(  # Train balanced L2 Logistic Regression
        lr=0.8, l2_reg=0.005, epochs=400, balanced_weights=True
    ).fit(X_tr_comb, y_tr)

    nb_probs = nb_model.predict_proba(X_te_tfidf)  # Predicted probabilities from Naive Bayes
    lr_probs = lr_model.predict_proba(X_te_comb)  # Predicted probabilities from Logistic Regression

    best_info = find_best_threshold(y_te, lr_probs, min_precision=0.95)  # Tune safe threshold
    chosen_threshold = float(best_info["threshold"])  # Optimal cutoff balancing F1 and Precision

    nb_metrics = compute_classification_metrics(y_te, nb_probs, threshold=chosen_threshold)
    lr_metrics = compute_classification_metrics(y_te, lr_probs, threshold=chosen_threshold)
    sweep = sweep_thresholds(y_te, lr_probs)  # Precision/Recall/F1 across thresholds
    top_features = top_indicative_features(
        pipeline.get_combined_feature_names(), lr_model.weights_, top_k=8
    )

    saved_bundle = save_model_bundle(  # Save fitted pipeline, models, and threshold to disk
        bundle_path, pipeline, nb_model, lr_model, threshold=chosen_threshold
    )

    demo_probs = lr_model.predict_proba(pipeline.transform_combined(_DEMO_MESSAGES))  # Score samples
    sample_predictions = [  # Package sample predictions + explanations for HTML report & console
        {
            "text": msg,
            "label": "spam" if float(prob) >= chosen_threshold else "ham",
            "probability": float(prob),
            "top_factors": explain_prediction(msg, pipeline, lr_model, top_k=4),
        }
        for msg, prob in zip(_DEMO_MESSAGES, demo_probs)
    ]

    artifacts = generate_full_report(  # Write 3 PNG charts and spam_report.html
        nb_metrics=nb_metrics,
        lr_metrics=lr_metrics,
        sweep_results=sweep,
        chosen_threshold=chosen_threshold,
        top_features=top_features,
        sample_predictions=sample_predictions,
        output_dir=output_dir,
    )

    return {  # Return structured summary for CLI printing and tests
        "source": source_name,
        "dataset_stats": dataset_stats(labels),
        "chosen_threshold": chosen_threshold,
        "nb_metrics": nb_metrics,
        "lr_metrics": lr_metrics,
        "bundle_path": saved_bundle,
        "artifacts": artifacts,
        "sample_predictions": sample_predictions,
    }


def predict_message(
    text: str,
    bundle_path: Path = DEFAULT_BUNDLE_PATH,
    model_choice: str = "logistic_regression",
) -> Dict[str, Any]:
    """Classify one SMS message using the saved bundle and explain the top trigger features."""
    if not Path(bundle_path).exists():  # Auto-train default bundle if user runs --check first
        train_and_evaluate(bundle_path=bundle_path)  # Build initial model bundle automatically

    pipeline, nb_model, lr_model, threshold = load_model_bundle(bundle_path)  # Load saved bundle
    nb_prob = float(nb_model.predict_proba(pipeline.transform_tfidf([text]))[0])  # NB probability
    lr_prob = float(lr_model.predict_proba(pipeline.transform_combined([text]))[0])  # LogReg prob

    if model_choice == "naive_bayes":  # Select chosen model's probability and explainer
        active_prob = nb_prob  # Use Naive Bayes spam probability
        factors = explain_prediction(text, pipeline, nb_model, top_k=5)  # NB log-odds factors
    else:  # Default to Logistic Regression (uses both TF-IDF + structural cues)
        active_prob = lr_prob  # Use Logistic Regression spam probability
        factors = explain_prediction(text, pipeline, lr_model, top_k=5)  # LogReg x * w factors

    verdict = "spam" if active_prob >= threshold else "ham"  # Apply saved cutoff threshold
    return {  # Return complete prediction payload
        "text": text,
        "verdict": verdict,
        "threshold": threshold,
        "model_used": model_choice,
        "spam_probability": round(active_prob, 4),
        "naive_bayes_probability": round(nb_prob, 4),
        "logistic_regression_probability": round(lr_prob, 4),
        "top_factors": factors,
    }


def print_training_summary(summary: Dict[str, Any]) -> None:
    """Display training metrics, sample predictions, and output file paths in the console."""
    stats = summary["dataset_stats"]  # Unpack overall dataset counts
    print("\n" + "=" * 74)
    print("SMS SPAM MESSAGE DETECTOR - TRAINING & EVALUATION SUMMARY")
    print("=" * 74)
    print(
        f"Dataset : {summary['source']} | Total={stats['total']} "
        f"(Ham={stats['ham']}, Spam={stats['spam']}, Spam%={stats['spam_pct']}%)"
    )
    print(f"Threshold: {summary['chosen_threshold']:.2f} (tuned for high precision)")

    for title, m in (
        ("Multinomial Naive Bayes", summary["nb_metrics"]),
        ("Logistic Regression    ", summary["lr_metrics"]),
    ):
        cm = m["confusion_matrix"]  # Unpack confusion matrix
        print(
            f"  {title} -> Acc={m['accuracy']:.4f} | Prec={m['precision']:.4f} | "
            f"Rec={m['recall']:.4f} | F1={m['f1_score']:.4f} | AUC={m['roc_auc']:.4f} | "
            f"TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}"
        )

    print("\n--- Sample Predictions ---")
    for item in summary["sample_predictions"]:
        triggers = ", ".join(f"{f['feature']}({f['contribution']:+.2f})" for f in item["top_factors"])
        print(f"  [{item['label'].upper():<4} {item['probability']*100:5.1f}%] {item['text']}")
        print(f"      Triggers: {triggers}")

    print(f"\nSaved Model Bundle : {summary['bundle_path']}")
    print(f"HTML Eval Report   : {summary['artifacts']['html_report']}")
    print("=" * 74 + "\n")


def print_prediction(result: Dict[str, Any]) -> None:
    """Format a single SMS prediction result clearly in the terminal."""
    print("\n" + "-" * 68)
    print(f"Message : {result['text']}")
    print(
        f"Verdict : {result['verdict'].upper()} "
        f"(Spam Prob: {result['spam_probability']*100:.2f}%, Threshold: {result['threshold']:.2f})"
    )
    print(
        f"Models  : LogReg={result['logistic_regression_probability']*100:.2f}% | "
        f"NaiveBayes={result['naive_bayes_probability']*100:.2f}%"
    )
    print("Top Trigger Features:")
    for f in result["top_factors"]:
        print(f"  - {f['feature']:<22} {f['contribution']:+.4f} ({f['direction']})")
    print("-" * 68)


def run_interactive(bundle_path: Path, model_choice: str) -> None:
    """Interactive terminal loop for testing arbitrary SMS messages in real time."""
    if not Path(bundle_path).exists():  # Ensure trained model bundle exists before prompting
        print("No saved model bundle found. Training default SMS Spam Detector first...")
        summary = train_and_evaluate(bundle_path=bundle_path)  # Train initial model
        print_training_summary(summary)  # Show evaluation summary

    print("Interactive SMS Spam Detector (type 'exit' or 'quit' to stop)")
    while True:  # Prompt user repeatedly until quit command
        msg = input("\nEnter SMS message: ").strip()  # Read user input SMS
        if not msg:  # Ignore blank enter presses
            continue  # Ask again
        if msg.lower() in {"exit", "quit", "q"}:  # Exit cleanly on quit keyword
            break  # Leave interactive loop
        res = predict_message(msg, bundle_path=bundle_path, model_choice=model_choice)
        print_prediction(res)  # Display verdict and top triggers


def build_parser() -> argparse.ArgumentParser:
    """Define CLI flags for training, demo, single-message check, and interactive mode."""
    parser = argparse.ArgumentParser(description="SMS Spam Message Detector (NLP)")
    parser.add_argument("--demo", action="store_true", help="Train, evaluate, report, and run demo checks")
    parser.add_argument("--train", action="store_true", help="Train models and save bundle + HTML report")
    parser.add_argument("--csv", type=Path, default=None, help="Optional CSV file path for training")
    parser.add_argument("--check", type=str, default=None, help="Classify a single SMS message string")
    parser.add_argument(
        "--model",
        choices=["logistic_regression", "naive_bayes"],
        default="logistic_regression",
        help="Model used for final verdict in --check / interactive mode",
    )
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE_PATH, help="Model bundle JSON path")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUTPUT_DIR, help="Report output directory")
    return parser


def main() -> None:
    """Dispatch CLI flags to training, single check, or interactive mode."""
    parser = build_parser()  # Build argument parser
    args = parser.parse_args()  # Parse CLI arguments

    if args.demo or args.train:  # Run full train + evaluate + report pipeline
        summary = train_and_evaluate(
            csv_path=args.csv, bundle_path=args.bundle, output_dir=args.out
        )
        print_training_summary(summary)  # Print summary in console
    elif args.check is not None:  # Classify one SMS directly from CLI
        res = predict_message(args.check, bundle_path=args.bundle, model_choice=args.model)
        print_prediction(res)  # Print verdict and explanation
    else:  # Default to interactive SMS tester when no flags given
        run_interactive(bundle_path=args.bundle, model_choice=args.model)


if __name__ == "__main__":  # Run CLI entrypoint only when executed directly
    main()
