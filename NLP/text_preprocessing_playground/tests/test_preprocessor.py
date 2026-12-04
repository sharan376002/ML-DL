"""Unit tests for the NLP Text Preprocessing Playground with line-by-line comments."""

import tempfile  # Creates temporary folders so test files do not clutter the project
import unittest  # Python's built-in unit testing framework
from pathlib import Path  # Handles temporary file paths cleanly

from pipeline import PipelineConfig, export_html_trace, run_pipeline  # Pipeline runner and HTML exporter
from preprocessor import (  # Individual NLP preprocessing functions under test
    clean_noise,  # Noise cleaner
    expand_contractions,  # Contraction expander
    generate_ngrams,  # N-gram builder
    handle_numbers_and_punctuation,  # Number & punctuation handler
    lemmatize_word,  # Lemmatizer
    normalize_unicode,  # Unicode normalizer
    remove_stopwords,  # Stopword filter
    stem_word,  # Stemmer
    word_tokenize,  # Word tokenizer
)


class TestTextPreprocessingPlayground(unittest.TestCase):
    """Tests each NLP stage individually and as an integrated pipeline."""

    def test_noise_unicode_and_contractions(self) -> None:
        raw = "<p>Hey @sam! I'm at café https://nlp.ai &amp; #Python</p>"  # Messy sample input
        cleaned = clean_noise(raw)  # Strip HTML, mention, URL, and '#' symbol
        self.assertEqual(cleaned, "Hey ! I'm at café & Python")  # Verify clean readable text remains

        ascii_text = normalize_unicode(cleaned)  # Normalize accented character 'é' -> 'e'
        self.assertEqual(ascii_text, "Hey ! I'm at cafe & Python")  # Confirm ASCII conversion

        expanded = expand_contractions(ascii_text)  # Expand contraction "I'm" -> "i am"
        self.assertIn("i am", expanded.lower())  # Verify expansion succeeded

    def test_numbers_tokens_stopwords_stem_and_lemma(self) -> None:
        text = handle_numbers_and_punctuation("bought 3 better books!", number_mode="token")  # Replace 3
        self.assertEqual(text, "bought <NUM> better books")  # Confirm <NUM> placeholder survived

        tokens = word_tokenize(text)  # Split into tokens
        self.assertEqual(tokens, ["bought", "<NUM>", "better", "books"])  # Check exact token list

        filtered = remove_stopwords(["the", "books", "are", "better"])  # Remove stopwords 'the', 'are'
        self.assertEqual(filtered, ["books", "better"])  # Verify only meaningful tokens remain

        self.assertEqual(stem_word("studies"), "studi")  # Verify classic suffix-stripping stem
        self.assertEqual(lemmatize_word("studies"), "study")  # Verify dictionary lemma root
        self.assertEqual(lemmatize_word("better"), "good")  # Verify irregular lemma lookup
        self.assertEqual(lemmatize_word("running"), "run")  # Verify doubled-consonant handling

    def test_ngrams_pipeline_and_html_export(self) -> None:
        bigrams = generate_ngrams(["nlp", "is", "fun"], n=2)  # Generate 2-word pairs
        self.assertEqual(bigrams, [("nlp", "is"), ("is", "fun")])  # Check sliding window output

        cfg = PipelineConfig(number_mode="token", normalization_mode="lemmatize")  # Configure pipeline
        result = run_pipeline("I'm running 2 NLP experiments happily!", cfg)  # Execute full pipeline
        self.assertIn("run", result.final_tokens)  # Verify 'running' lemmatized to 'run'
        self.assertIn("<NUM>", result.final_tokens)  # Verify '2' became '<NUM>'
        self.assertGreaterEqual(len(result.steps), 7)  # Confirm step trace was recorded

        with tempfile.TemporaryDirectory() as tmp:  # Create temporary folder for HTML test
            out = export_html_trace(result, Path(tmp) / "trace.html")  # Export HTML report
            self.assertTrue(out.exists())  # Confirm file was created
            content = out.read_text(encoding="utf-8")  # Read generated HTML content
            self.assertIn("NLP Text Preprocessing Playground", content)  # Verify expected heading


if __name__ == "__main__":  # Allow running this test file directly
    unittest.main()  # Run all test cases
