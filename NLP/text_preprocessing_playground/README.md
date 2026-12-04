# NLP Text Preprocessing Playground

A beginner-friendly, zero-dependency Python NLP project that walks raw messy text through every classic preprocessing step—with line-by-line comments across the entire codebase, an interactive terminal playground, and a standalone HTML visual trace report.

## Files
- `preprocessor.py` — Pure-Python NLP functions (noise cleaning, Unicode normalization, contraction expansion, lowercasing, punctuation/number handling, sentence & word tokenization, stopword removal, stemming, lemmatization, n-grams, word frequencies).
- `pipeline.py` — Configurable step-by-step pipeline runner + HTML trace exporter.
- `playground.py` — Interactive CLI menu and `--demo` runner.
- `tests/test_preprocessor.py` — Unit tests for every preprocessing stage.

## How to Run

```powershell
cd D:\ML-DL-learns\NLP\text_preprocessing_playground

# Run the demo (prints step-by-step trace + generates outputs/playground_trace.html)
python playground.py --demo

# Test your own text from the CLI
python playground.py --text "I'm loving NLP!! Visit https://nlp.dev for 2026 updates."

# Launch the interactive menu to toggle steps on/off
python playground.py

# Run automated unit tests
python -m unittest discover -s tests -v
```
