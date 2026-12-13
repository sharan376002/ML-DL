# SMS Spam Message Detector (Modular NLP Project)

A modular, zero-extra-dependency Python NLP project that classifies SMS messages into **Ham (0)** or **Spam (1)** using custom SMS entity preprocessing, TF-IDF + structural signals, Multinomial Naive Bayes, L2-regularized Logistic Regression, threshold tuning, explainability, and Matplotlib/HTML reporting.

## Modules
1. `dataset.py` — Synthetic imbalanced SMS generator, external CSV loader (`label/text`, `v1/v2`), and stratified train/test splitter.
2. `features.py` — SMS entity normalization (`<url>`, `<money>`, `<phone>`, `<num>`), unigram+bigram `TfidfVectorizer`, and 5 structural spam signals combined in `FeaturePipeline`.
3. `models.py` — `MultinomialNaiveBayes`, `LogisticRegressionClassifier` (with balanced class weighting), and JSON bundle persistence.
4. `evaluation.py` — Confusion matrix, Precision/Recall/F1, Specificity, ROC-AUC, threshold tuning, and per-prediction feature explanations.
5. `reporting.py` — Generates `confusion_matrix.png`, `threshold_tradeoff.png`, `top_spam_indicators.png`, and `spam_report.html`.
6. `detector.py` — CLI and interactive live SMS detector.
7. `tests/test_spam_detector.py` — Unit & end-to-end integration tests.

## How to Run

```powershell
cd D:\ML-DL-learns\NLP\sms_spam_detector

# 1. Train, evaluate, save model bundle, and build charts + HTML report
python detector.py --demo

# 2. Check a single SMS message
python detector.py --check "URGENT! Claim Rs.5000 cash at http://bit.ly/claim-now99!"

# 3. Launch interactive live SMS tester
python detector.py

# 4. Run all automated tests
python -m unittest discover -s tests -v
```
