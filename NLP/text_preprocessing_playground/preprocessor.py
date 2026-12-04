"""Core NLP text preprocessing functions with line-by-line educational comments."""

import html  # Decodes HTML entities like &amp; or &quot; back into normal text
import re  # Provides regular expressions for pattern matching and text replacement
import unicodedata  # Normalizes accented Unicode characters (e.g., café -> cafe)
from collections import Counter  # Counts token and n-gram frequencies efficiently
from typing import Dict, List, Set, Tuple  # Type hints for clear function signatures

# Common English contractions mapped to their expanded forms for cleaner tokenization
CONTRACTIONS: Dict[str, str] = {
    "ain't": "is not",  # Expand informal negative contraction
    "aren't": "are not",  # Expand 'are not'
    "can't": "cannot",  # Expand 'cannot'
    "couldn't": "could not",  # Expand 'could not'
    "didn't": "did not",  # Expand 'did not'
    "doesn't": "does not",  # Expand 'does not'
    "don't": "do not",  # Expand 'do not'
    "hadn't": "had not",  # Expand 'had not'
    "hasn't": "has not",  # Expand 'has not'
    "haven't": "have not",  # Expand 'have not'
    "he's": "he is",  # Expand 'he is'
    "i'd": "i would",  # Expand 'i would'
    "i'll": "i will",  # Expand 'i will'
    "i'm": "i am",  # Expand 'i am'
    "i've": "i have",  # Expand 'i have'
    "isn't": "is not",  # Expand 'is not'
    "it's": "it is",  # Expand 'it is'
    "let's": "let us",  # Expand 'let us'
    "shouldn't": "should not",  # Expand 'should not'
    "that's": "that is",  # Expand 'that is'
    "there's": "there is",  # Expand 'there is'
    "they're": "they are",  # Expand 'they are'
    "wasn't": "was not",  # Expand 'was not'
    "we're": "we are",  # Expand 'we are'
    "weren't": "were not",  # Expand 'were not'
    "what's": "what is",  # Expand 'what is'
    "won't": "will not",  # Expand 'will not'
    "wouldn't": "would not",  # Expand 'would not'
    "you'd": "you would",  # Expand 'you would'
    "you'll": "you will",  # Expand 'you will'
    "you're": "you are",  # Expand 'you are'
    "you've": "you have",  # Expand 'you have'
}

# Built-in set of high-frequency English stopwords that carry little semantic weight
STOPWORDS: Set[str] = {
    "a", "am", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by",  # Articles & conjunctions
    "can", "could", "did", "do", "does", "doing", "for", "from", "had", "has",  # Auxiliary verbs & prepositions
    "have", "having", "he", "her", "here", "hers", "him", "his", "how", "i",  # Pronouns & adverbs
    "if", "in", "into", "is", "it", "its", "just", "me", "more", "most", "my",  # Common fillers & determiners
    "no", "not", "now", "of", "on", "or", "other", "our", "out", "over", "own",  # Prepositions & negations
    "same", "she", "should", "so", "some", "such", "than", "that", "the", "their",  # Demonstratives & articles
    "them", "then", "there", "these", "they", "this", "those", "through", "to",  # Pronouns & directionals
    "too", "under", "until", "up", "very", "was", "we", "were", "what", "when",  # Modifiers & question words
    "where", "which", "while", "who", "whom", "why", "will", "with", "you", "your",  # Question & linking words
}

# Small dictionary of irregular forms for accurate rule-based lemmatization
IRREGULAR_LEMMAS: Dict[str, str] = {
    "am": "be", "are": "be", "is": "be", "was": "be", "were": "be",  # Forms of 'to be'
    "better": "good", "best": "good", "worse": "bad", "worst": "bad",  # Irregular comparatives/superlatives
    "bought": "buy", "brought": "bring", "built": "build", "caught": "catch",  # Irregular past-tense verbs
    "children": "child", "feet": "foot", "geese": "goose", "men": "man",  # Irregular plural nouns
    "mice": "mouse", "people": "person", "teeth": "tooth", "women": "woman",  # More irregular plurals
    "did": "do", "does": "do", "done": "do", "went": "go", "gone": "go",  # Forms of 'do' and 'go'
    "had": "have", "has": "have", "ran": "run", "running": "run", "saw": "see",  # Common irregular verbs
    "studies": "study", "studying": "study", "taught": "teach", "wrote": "write",  # Study/teach/write forms
}


def clean_noise(text: str) -> str:
    """Remove HTML tags, URLs, emails, @mentions, and # symbols while keeping readable words."""
    decoded = html.unescape(text)  # Convert HTML entities (e.g., &amp;) to plain characters
    no_html = re.sub(r"<[^>]+>", " ", decoded)  # Strip HTML tags like <br>, <p>, <div>
    no_urls = re.sub(r"https?://\S+|www\.\S+", " ", no_html)  # Remove http/https/www web links
    no_emails = re.sub(r"\b[\w.\-]+@[\w.\-]+\.\w+\b", " ", no_urls)  # Remove email addresses
    no_mentions = re.sub(r"@\w+", " ", no_emails)  # Remove social media @username mentions
    clean_hashtags = re.sub(r"#(\w+)", r"\1", no_mentions)  # Keep hashtag text, drop the '#' symbol
    return re.sub(r"\s+", " ", clean_hashtags).strip()  # Collapse repeated spaces and trim edges


def normalize_unicode(text: str) -> str:
    """Convert accented characters (café) to plain ASCII equivalents (cafe)."""
    decomposed = unicodedata.normalize("NFKD", text)  # Split accented characters into base + accent mark
    ascii_bytes = decomposed.encode("ascii", "ignore")  # Drop non-ASCII accent marks/combining bytes
    return ascii_bytes.decode("ascii")  # Decode clean ASCII bytes back into a Python string


def expand_contractions(text: str) -> str:
    """Expand English contractions like don't -> do not using word boundaries."""
    normalized_quotes = text.replace("’", "'")  # Convert curly apostrophes to standard straight apostrophes
    pattern = re.compile(  # Compile a regex matching any known contraction as a whole word
        r"\b(" + "|".join(re.escape(k) for k in CONTRACTIONS) + r")\b",  # Join keys safely with '|'
        flags=re.IGNORECASE,  # Match regardless of uppercase/lowercase letters
    )
    return pattern.sub(  # Replace every matched contraction using a lookup callback
        lambda m: CONTRACTIONS[m.group(0).lower()],  # Look up the lowercase expanded phrase
        normalized_quotes,  # Apply replacement across the normalized text
    )


def to_lowercase(text: str) -> str:
    """Convert all characters in the text to lowercase."""
    return text.lower()  # Lowercase text so 'NLP' and 'nlp' match as the same word


def handle_numbers_and_punctuation(text: str, number_mode: str = "remove") -> str:
    """Clean punctuation and either remove, keep, or replace numbers with a <NUM> token."""
    if number_mode == "token":  # Check if caller wants numbers replaced with a placeholder token
        text = re.sub(r"\b\d+(?:\.\d+)?\b", " NUMTOKEN ", text)  # Swap digits for temporary safe marker
    elif number_mode == "remove":  # Check if caller wants all digits stripped out
        text = re.sub(r"\d+", " ", text)  # Replace numeric digits with spaces
    cleaned = re.sub(r"[^\w\s]", " ", text)  # Remove punctuation and symbols, keeping letters/digits/spaces
    if number_mode == "token":  # Restore temporary marker after punctuation removal
        cleaned = cleaned.replace("NUMTOKEN", "<NUM>")  # Convert marker into standard <NUM> NLP token
    return re.sub(r"\s+", " ", cleaned).strip()  # Normalize whitespace and strip leading/trailing spaces


def sentence_tokenize(text: str) -> List[str]:
    """Split text into sentences at '.', '!', or '?' boundaries."""
    parts = re.split(r"(?<=[.!?])\s+", text.strip())  # Split right after sentence-ending punctuation
    return [s.strip() for s in parts if s.strip()]  # Return non-empty trimmed sentences


def word_tokenize(text: str) -> List[str]:
    """Split cleaned text into individual word tokens (preserving <NUM> placeholders)."""
    return re.findall(r"<NUM>|[a-zA-Z0-9_]+", text)  # Extract <NUM> tokens or alphanumeric words


def remove_stopwords(tokens: List[str], custom_stopwords: Set[str] | None = None) -> List[str]:
    """Filter out common stopwords and single-character noise tokens."""
    stop_set = STOPWORDS | (custom_stopwords or set())  # Combine default stopwords with optional custom ones
    return [tok for tok in tokens if tok.lower() not in stop_set and len(tok) > 1]  # Keep meaningful words


def stem_word(word: str) -> str:
    """Apply lightweight Porter-style suffix stripping to reduce a word to its stem."""
    if word == "<NUM>" or len(word) <= 3:  # Skip special tokens and very short words
        return word  # Return unchanged to avoid over-stemming short words
    for suffix, replacement in (  # Ordered list of common English suffixes from longest to shortest
        ("ational", "ate"),  # e.g., relational -> relate
        ("ization", "ize"),  # e.g., organization -> organize
        ("fulness", "ful"),  # e.g., helpfulness -> helpful
        ("iveness", "ive"),  # e.g., effectiveness -> effective
        ("ousness", "ous"),  # e.g., nervousness -> nervous
        ("ies", "i"),  # e.g., studies -> studi (classic Porter stemmer behavior)
        ("ing", ""),  # e.g., running -> runn / playing -> play
        ("ied", "i"),  # e.g., tried -> tri
        ("ed", ""),  # e.g., jumped -> jump
        ("ly", ""),  # e.g., quickly -> quick
        ("es", ""),  # e.g., boxes -> box
        ("s", ""),  # e.g., cats -> cat
    ):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:  # Ensure stem keeps at least 3 chars
            return word[: -len(suffix)] + replacement  # Strip suffix and attach replacement
    return word  # Return word as-is if no suffix rule matched


def lemmatize_word(word: str) -> str:
    """Reduce a word to its dictionary base form (lemma) using irregulars + safe rules."""
    lower = word.lower()  # Normalize word to lowercase for dictionary lookup
    if word == "<NUM>" or len(lower) <= 2:  # Preserve special tokens and 1-2 letter words
        return word  # Return without modification
    if lower in IRREGULAR_LEMMAS:  # Check irregular words first (e.g., better -> good, went -> go)
        return IRREGULAR_LEMMAS[lower]  # Return the true dictionary root form
    if lower.endswith("ies") and len(lower) > 4:  # Handle plural nouns/verbs ending in -ies
        return lower[:-3] + "y"  # Convert e.g. 'stories' -> 'story'
    if lower.endswith("ves") and len(lower) > 4:  # Handle plurals ending in -ves
        return lower[:-3] + "f"  # Convert e.g. 'leaves' -> 'leaf'
    if lower.endswith("ing") and len(lower) > 5:  # Handle progressive -ing verbs
        stem = lower[:-3]  # Strip 'ing' suffix
        if len(stem) >= 2 and stem[-1] == stem[-2]:  # Check for doubled consonant like 'runn'
            return stem[:-1]  # Drop extra consonant ('running' -> 'run')
        return stem  # Return clean verb stem ('playing' -> 'play')
    if lower.endswith("ed") and len(lower) > 4:  # Handle regular past-tense -ed verbs
        stem = lower[:-2]  # Strip 'ed' suffix
        if len(stem) >= 2 and stem[-1] == stem[-2]:  # Check for doubled consonant like 'stopp'
            return stem[:-1]  # Drop extra consonant ('stopped' -> 'stop')
        return stem  # Return base verb ('walked' -> 'walk')
    if lower.endswith("s") and not lower.endswith("ss") and len(lower) > 3:  # Strip regular plural -s
        return lower[:-1]  # Avoid stripping words like 'class' or 'boss'
    return lower  # Return unchanged if already in base dictionary form


def stem_tokens(tokens: List[str]) -> List[str]:
    """Apply stemming to every token in a list."""
    return [stem_word(tok) for tok in tokens]  # Transform each token into its stem


def lemmatize_tokens(tokens: List[str]) -> List[str]:
    """Apply lemmatization to every token in a list."""
    return [lemmatize_word(tok) for tok in tokens]  # Transform each token into its lemma


def generate_ngrams(tokens: List[str], n: int = 2) -> List[Tuple[str, ...]]:
    """Build sliding windows of n consecutive tokens (unigrams, bigrams, trigrams)."""
    if n < 1 or len(tokens) < n:  # Return empty list if n is invalid or text is too short
        return []  # Cannot form any n-grams of size n
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]  # Slide window across tokens


def build_frequency_table(tokens: List[str], top_k: int = 10) -> List[Tuple[str, int]]:
    """Return the top_k most frequent tokens sorted by descending count."""
    counts = Counter(tokens)  # Count how many times each token appears
    return counts.most_common(top_k)  # Return the top_k (token, count) pairs
