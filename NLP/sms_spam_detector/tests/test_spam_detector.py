"""Module 7: Automated unit and integration tests for the SMS Spam Message Detector."""

import tempfile  # Creates isolated temporary directories so tests leave workspace clean
import unittest  # Python's built-in unit testing framework
from pathlib import Path  # Handles temporary file paths cleanly

import numpy as np  # Verifies array shapes, norms, and numeric assertions

from dataset import (  # Module 1 functions under test
    dataset_stats,
    generate_sms_dataset,
    load_csv_dataset,
    stratified_train_test_split,
)
from detector import predict_message, train_and_evaluate  # Module 6 end-to-end functions
from evaluation import (  # Module 4 metrics and explainability functions
    compute_classification_metrics,
    explain_prediction,
    find_best_threshold,
)
from features import FeaturePipeline, extract_structural_signals, preprocess_sms  # Module 2
from models import (  # Module 3 classifiers and bundle persistence
    LogisticRegressionClassifier,
    MultinomialNaiveBayes,
    load_model_bundle,
    save_model_bundle,
)


class TestSmsSpamDetector(unittest.TestCase):
    """Covers dataset loading, SMS features, ML models, evaluation, reporting, and CLI flow."""

    def test_dataset_csv_and_stratified_split(self) -> None:
        texts, labels = generate_sms_dataset(n_samples=200, spam_ratio=0.20, seed=7)  # Build corpus
        stats = dataset_stats(labels)  # Compute summary counts
        self.assertEqual(stats["total"], 200)  # Verify total message count
        self.assertEqual(stats["spam"], 40)  # Verify 20% spam count

        _, y_tr, _, y_te = stratified_train_test_split(texts, labels, test_ratio=0.25, seed=7)
        self.assertEqual(dataset_stats(y_tr)["spam_pct"], 20.0)  # Train preserves 20% ratio
        self.assertEqual(dataset_stats(y_te)["spam_pct"], 20.0)  # Test preserves 20% ratio

        with tempfile.TemporaryDirectory() as tmp:  # Test loading external UCI-style v1/v2 CSV
            csv_file = Path(tmp) / "sms.csv"  # Temp CSV path
            csv_file.write_text(
                "v1,v2\n"
                "ham,See you at 5pm today\n"
                "spam,WIN cash NOW at http://bit.ly/win99!\n",
                encoding="utf-8",
            )
            loaded_texts, loaded_labels = load_csv_dataset(csv_file)  # Parse CSV
            self.assertEqual(len(loaded_texts), 2)  # Verify both rows loaded
            self.assertEqual(loaded_labels, [0, 1])  # Verify ham=0, spam=1 mapping

    def test_sms_preprocessing_tfidf_and_signals(self) -> None:
        raw = "URGENT! Claim Rs.2500 at http://bit.ly/go or call +91-9876543210!"  # Messy spam SMS
        norm = preprocess_sms(raw)  # Normalize SMS entities
        self.assertIn("<money>", norm)  # Currency normalized
        self.assertIn("<url>", norm)  # URL normalized
        self.assertIn("<phone>", norm)  # Phone number normalized

        signals = extract_structural_signals([raw])  # Extract 5 structural features
        self.assertEqual(signals.shape, (1, 5))  # Check exact shape
        self.assertEqual(signals[0, 2], 2.0)  # Exclamation mark count == 2
        self.assertEqual(signals[0, 3], 1.0)  # URL presence flag == 1
        self.assertEqual(signals[0, 4], 1.0)  # Money/phone flag == 1

        pipe = FeaturePipeline(min_df=1, max_features=100)  # Fit pipeline on small batch
        tfidf, comb = pipe.fit_transform_combined([raw, "Hey are we meeting at 5pm"])
        self.assertEqual(comb.shape[1], tfidf.shape[1] + 5)  # Combined adds 5 structural columns
        row_norms = np.linalg.norm(tfidf, axis=1)  # Verify L2 normalization of TF-IDF vectors
        self.assertTrue(np.allclose(row_norms, 1.0))  # Unit length == 1.0

    def test_models_metrics_and_explainability(self) -> None:
        texts, labels = generate_sms_dataset(n_samples=300, spam_ratio=0.18, seed=11)  # Corpus
        X_tr, y_tr, X_te, y_te = stratified_train_test_split(texts, labels, test_ratio=0.2, seed=11)

        pipe = FeaturePipeline(min_df=2, max_features=600)  # Fit only on training messages
        X_tr_tfidf, X_tr_comb = pipe.fit_transform_combined(X_tr)  # Build training features
        nb = MultinomialNaiveBayes(alpha=1.0).fit(X_tr_tfidf, y_tr)  # Train Naive Bayes
        lr = LogisticRegressionClassifier(epochs=350).fit(X_tr_comb, y_tr)  # Train LogReg

        lr_probs = lr.predict_proba(pipe.transform_combined(X_te))  # Test predictions
        best = find_best_threshold(y_te, lr_probs, min_precision=0.95)  # Tune cutoff
        metrics = compute_classification_metrics(y_te, lr_probs, threshold=best["threshold"])
        self.assertGreaterEqual(metrics["f1_score"], 0.90)  # Expect strong F1 on test split
        self.assertGreaterEqual(metrics["roc_auc"], 0.95)  # Expect high ROC-AUC

        spam_sample = "CONGRATULATIONS! Claim Rs.5000 cash at http://bit.ly/claim-now99!"
        lr_exp = explain_prediction(spam_sample, pipe, lr, top_k=3)  # Explain LogReg decision
        nb_exp = explain_prediction(spam_sample, pipe, nb, top_k=3)  # Explain Naive Bayes decision
        self.assertEqual(len(lr_exp), 3)  # Top 3 triggers returned
        self.assertEqual(len(nb_exp), 3)  # Top 3 triggers returned

        with tempfile.TemporaryDirectory() as tmp:  # Verify save/load round-trip
            bundle_path = save_model_bundle(Path(tmp) / "m.json", pipe, nb, lr, threshold=0.55)
            r_pipe, r_nb, r_lr, r_th = load_model_bundle(bundle_path)  # Reload bundle
            self.assertEqual(r_th, 0.55)  # Threshold preserved
            p_orig = lr.predict_proba(pipe.transform_combined([spam_sample]))[0]  # Original score
            p_load = r_lr.predict_proba(r_pipe.transform_combined([spam_sample]))[0]  # Reloaded score
            self.assertAlmostEqual(float(p_orig), float(p_load), places=6)  # Exact match

    def test_end_to_end_pipeline_reporting_and_predict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:  # Isolated temp workspace for artifacts/reports
            tmp_dir = Path(tmp)  # Base temp folder
            bundle_path = tmp_dir / "artifacts" / "spam_model.json"  # Temp bundle path
            out_dir = tmp_dir / "outputs"  # Temp chart/HTML output folder

            summary = train_and_evaluate(  # Run full end-to-end training & reporting pipeline
                n_samples=320,
                bundle_path=bundle_path,
                output_dir=out_dir,
            )
            self.assertTrue(bundle_path.exists())  # Saved JSON model bundle exists
            for artifact in summary["artifacts"].values():  # All 3 PNGs + HTML report exist
                self.assertTrue(artifact.exists())  # File exists on disk
                self.assertGreater(artifact.stat().st_size, 0)  # Non-empty output

            ham_res = predict_message(
                "Hey Sam, see you at 16:00 near Central Mall!",
                bundle_path=bundle_path,
            )
            spam_res = predict_message(
                "URGENT! Claim Rs.10000 prize NOW at http://bit.ly/claim-now99!",
                bundle_path=bundle_path,
            )
            self.assertEqual(ham_res["verdict"], "ham")  # Legitimate SMS classified as ham
            self.assertEqual(spam_res["verdict"], "spam")  # Scam SMS classified as spam


if __name__ == "__main__":  # Allow executing test file directly
    unittest.main()  # Run test suite
