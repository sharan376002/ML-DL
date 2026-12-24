"""Unit tests for the Simple Sentiment Analyzer."""

import unittest

from analyzer import analyze_sentiment


class TestSentimentAnalyzer(unittest.TestCase):
    def test_positive_negative_and_neutral(self) -> None:
        self.assertEqual(analyze_sentiment("I really love this amazing app!")["sentiment"], "Positive")
        self.assertEqual(analyze_sentiment("Terrible experience and very slow.")["sentiment"], "Negative")
        self.assertEqual(analyze_sentiment("The meeting is at 4 PM.")["sentiment"], "Neutral")

    def test_negation_flips_polarity(self) -> None:
        self.assertEqual(analyze_sentiment("The food was not good")["sentiment"], "Negative")
        self.assertEqual(analyze_sentiment("Actually, it was not bad")["sentiment"], "Positive")


if __name__ == "__main__":
    unittest.main()
