"""Simple, easy-to-read Rule & Lexicon-based Sentiment Analyzer with negation and boosters."""

import argparse
import re
from typing import Dict, List, Tuple

# Sentiment word scores: positive > 0, negative < 0
LEXICON: Dict[str, float] = {
    "amazing": 2.0, "awesome": 2.0, "excellent": 2.0, "fantastic": 2.0, "love": 2.0,
    "great": 1.5, "happy": 1.5, "wonderful": 1.5, "enjoyed": 1.5, "helpful": 1.5,
    "good": 1.0, "nice": 1.0, "clean": 1.0, "fast": 1.0, "like": 1.0, "smooth": 1.0,
    "terrible": -2.0, "awful": -2.0, "horrible": -2.0, "hate": -2.0, "worst": -2.0,
    "disappointed": -1.5, "broken": -1.5, "useless": -1.5, "boring": -1.5, "poor": -1.5,
    "bad": -1.0, "slow": -1.0, "buggy": -1.0, "expensive": -1.0, "sad": -1.0,
}

NEGATIONS = {"not", "no", "never", "neither", "hardly", "dont", "don't", "isnt", "isn't", "wasnt", "wasn't"}
BOOSTERS = {"very": 1.5, "really": 1.5, "super": 1.5, "extremely": 1.8, "quite": 1.2}


def tokenize(text: str) -> List[str]:
    """Lowercase text and extract word tokens (keeping apostrophes like don't)."""
    return re.findall(r"[a-z']+", text.lower())


def analyze_sentiment(text: str) -> Dict[str, object]:
    """Score sentence sentiment using lexicon weights, negations, and boosters."""
    tokens = tokenize(text)
    total_score = 0.0
    highlights: List[Tuple[str, float]] = []

    negate_next = False
    boost_factor = 1.0

    for tok in tokens:
        if tok in NEGATIONS:
            negate_next = True
            continue
        if tok in BOOSTERS:
            boost_factor = BOOSTERS[tok]
            continue

        if tok in LEXICON:
            weight = LEXICON[tok] * boost_factor
            label = tok
            if negate_next:
                weight = -0.8 * weight  # Flip polarity (e.g., "not good" -> negative, "not bad" -> positive)
                label = f"not {tok}"
            total_score += weight
            highlights.append((label, round(weight, 2)))

        # Reset modifiers after checking a content word
        negate_next = False
        boost_factor = 1.0

    # Slight extra emphasis if user ended with '!'
    if "!" in text and total_score != 0:
        total_score *= 1.1

    if total_score >= 0.4:
        sentiment = "Positive"
    elif total_score <= -0.4:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    confidence = min(1.0, round(abs(total_score) / 4.0, 2))
    return {
        "text": text,
        "sentiment": sentiment,
        "score": round(total_score, 2),
        "confidence": confidence,
        "highlights": highlights,
    }


def print_result(res: Dict[str, object]) -> None:
    """Print sentiment result cleanly in the terminal."""
    print(f"\nText       : {res['text']}")
    print(f"Sentiment  : {res['sentiment']} (score={res['score']:+.2f}, confidence={res['confidence']*100:.0f}%)")
    print(f"Highlights : {res['highlights'] or 'No strong sentiment words found'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple NLP Sentiment Analyzer")
    parser.add_argument("--demo", action="store_true", help="Run on sample sentences")
    parser.add_argument("--text", type=str, default=None, help="Analyze one sentence")
    args = parser.parse_args()

    if args.demo:
        samples = [
            "I really love this Python course, it is super helpful and clean!",
            "The app is not good and customer support was terrible.",
            "The movie was not bad at all, actually quite nice.",
            "I received the package on Monday afternoon.",
        ]
        for s in samples:
            print_result(analyze_sentiment(s))
    elif args.text is not None:
        print_result(analyze_sentiment(args.text))
    else:
        print("Simple Sentiment Analyzer (type 'quit' to exit)")
        while True:
            user_text = input("\nEnter text: ").strip()
            if user_text.lower() in {"quit", "exit", "q"}:
                break
            if user_text:
                print_result(analyze_sentiment(user_text))


if __name__ == "__main__":
    main()
