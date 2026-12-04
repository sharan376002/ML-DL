"""Step-by-step NLP pipeline runner and HTML visual trace exporter."""

import html  # Escapes text safely before embedding inside HTML output
from dataclasses import dataclass, field  # Simplifies creating configuration and result classes
from pathlib import Path  # Handles file paths cleanly across Windows, macOS, and Linux
from typing import List, Tuple  # Provides type hints for lists and tuples

from preprocessor import (  # Import all individual preprocessing building blocks
    build_frequency_table,  # Computes top-k token frequency counts
    clean_noise,  # Strips HTML, URLs, emails, and @mentions
    expand_contractions,  # Expands contractions like don't -> do not
    generate_ngrams,  # Generates bigrams and trigrams from final tokens
    handle_numbers_and_punctuation,  # Handles digits and removes punctuation
    lemmatize_tokens,  # Reduces tokens to dictionary base forms
    normalize_unicode,  # Converts accented Unicode chars to ASCII
    remove_stopwords,  # Filters out common filler words
    sentence_tokenize,  # Splits paragraph into sentences before cleaning punctuation
    stem_tokens,  # Reduces tokens using suffix stripping
    to_lowercase,  # Converts text to lowercase
    word_tokenize,  # Splits cleaned string into word tokens
)


@dataclass
class PipelineConfig:
    """Toggleable settings letting users experiment with each NLP preprocessing step."""

    clean_noise: bool = True  # Toggle HTML/URL/email/@mention removal
    normalize_unicode: bool = True  # Toggle accent/Unicode normalization
    expand_contractions: bool = True  # Toggle contraction expansion (can't -> cannot)
    lowercase: bool = True  # Toggle lowercasing
    number_mode: str = "token"  # Choose 'remove', 'token' (<NUM>), or 'keep'
    remove_stopwords: bool = True  # Toggle stopword filtering
    normalization_mode: str = "lemmatize"  # Choose 'lemmatize', 'stem', or 'none'


@dataclass
class PipelineResult:
    """Stores the full step-by-step trace and NLP statistics for one run."""

    raw_text: str  # Original unmodified input string
    sentences: List[str] = field(default_factory=list)  # Sentences extracted before punctuation removal
    steps: List[Tuple[str, str]] = field(default_factory=list)  # Ordered (stage_name, output_text) trace
    tokens_clean: List[str] = field(default_factory=list)  # Tokens after stopword removal
    stemmed_tokens: List[str] = field(default_factory=list)  # Tokens after stemming (for comparison)
    lemmatized_tokens: List[str] = field(default_factory=list)  # Tokens after lemmatization (for comparison)
    final_tokens: List[str] = field(default_factory=list)  # Final chosen output tokens
    bigrams: List[Tuple[str, ...]] = field(default_factory=list)  # 2-word sliding window pairs
    trigrams: List[Tuple[str, ...]] = field(default_factory=list)  # 3-word sliding window triples
    word_frequencies: List[Tuple[str, int]] = field(default_factory=list)  # Most frequent final tokens
    stem_vs_lemma_diffs: List[Tuple[str, str, str]] = field(default_factory=list)  # (original, stem, lemma)


def run_pipeline(text: str, config: PipelineConfig | None = None) -> PipelineResult:
    """Execute the configured NLP preprocessing steps and record every intermediate state."""
    cfg = config or PipelineConfig()  # Use default configuration if caller passed None
    steps: List[Tuple[str, str]] = [("0. Raw Input", text)]  # Start trace with raw input
    current = text  # Track working text as it moves through each stage

    if cfg.clean_noise:  # Run noise removal if enabled
        current = clean_noise(current)  # Strip HTML, URLs, emails, and mentions
        steps.append(("1. Clean Noise (HTML/URL/Email)", current))  # Record stage output

    if cfg.normalize_unicode:  # Run Unicode normalization if enabled
        current = normalize_unicode(current)  # Convert accented chars like café -> cafe
        steps.append(("2. Unicode Normalization", current))  # Record stage output

    sentences = sentence_tokenize(current)  # Split into sentences while '.', '!', '?' still exist

    if cfg.expand_contractions:  # Run contraction expansion if enabled
        current = expand_contractions(current)  # Expand words like don't -> do not
        steps.append(("3. Expand Contractions", current))  # Record stage output

    if cfg.lowercase:  # Run lowercasing if enabled
        current = to_lowercase(current)  # Normalize case so 'Data' and 'data' match
        steps.append(("4. Lowercase", current))  # Record stage output

    current = handle_numbers_and_punctuation(current, number_mode=cfg.number_mode)  # Clean symbols/digits
    steps.append((f"5. Punctuation & Numbers ({cfg.number_mode})", current))  # Record stage output

    tokens = word_tokenize(current)  # Split cleaned string into a list of word tokens
    steps.append(("6. Word Tokenization", str(tokens)))  # Record tokenized list

    if cfg.remove_stopwords:  # Run stopword filtering if enabled
        tokens = remove_stopwords(tokens)  # Remove common words like 'the', 'is', 'and'
        steps.append(("7. Stopword Removal", str(tokens)))  # Record filtered tokens

    stemmed = stem_tokens(tokens)  # Compute stemmed version for side-by-side comparison
    lemmatized = lemmatize_tokens(tokens)  # Compute lemmatized version for comparison

    if cfg.normalization_mode == "stem":  # Check if user selected stemming as final normalizer
        final_tokens = stemmed  # Use stemmed tokens as final pipeline output
    elif cfg.normalization_mode == "lemmatize":  # Check if user selected lemmatization
        final_tokens = lemmatized  # Use lemmatized tokens as final pipeline output
    else:  # Otherwise keep tokens un-normalized ('none')
        final_tokens = list(tokens)  # Copy token list directly

    steps.append((f"8. Final Normalization ({cfg.normalization_mode})", str(final_tokens)))  # Record final tokens

    diffs = [  # Collect words where stemming and lemmatization produced different results
        (orig, st, lm)  # Store original word, stem, and lemma together
        for orig, st, lm in zip(tokens, stemmed, lemmatized)  # Iterate in parallel
        if st != lm  # Keep only interesting differences for educational display
    ]

    return PipelineResult(  # Package all intermediate traces and statistics into one object
        raw_text=text,  # Original input text
        sentences=sentences,  # Extracted sentence list
        steps=steps,  # Full ordered trace of every stage
        tokens_clean=tokens,  # Pre-normalization clean tokens
        stemmed_tokens=stemmed,  # Stemmed token list
        lemmatized_tokens=lemmatized,  # Lemmatized token list
        final_tokens=final_tokens,  # Final output tokens
        bigrams=generate_ngrams(final_tokens, n=2),  # 2-gram pairs
        trigrams=generate_ngrams(final_tokens, n=3),  # 3-gram triples
        word_frequencies=build_frequency_table(final_tokens, top_k=10),  # Top 10 token counts
        stem_vs_lemma_diffs=diffs,  # Side-by-side stem vs lemma differences
    )


def export_html_trace(result: PipelineResult, output_path: Path) -> Path:
    """Render the step-by-step preprocessing trace into a standalone HTML file."""
    output_path.parent.mkdir(parents=True, exist_ok=True)  # Create output directory if missing
    step_rows = "".join(  # Build HTML table rows for every preprocessing stage
        f"<tr><td class='step'>{html.escape(name)}</td>"  # Escape stage label safely
        f"<td><code>{html.escape(val)}</code></td></tr>"  # Escape stage output safely
        for name, val in result.steps  # Loop over all recorded stages
    )
    diff_rows = "".join(  # Build HTML rows comparing stemming vs lemmatization
        f"<tr><td>{html.escape(o)}</td><td><code>{html.escape(s)}</code></td>"  # Original & stem
        f"<td><code>{html.escape(lm)}</code></td></tr>"  # Lemma column
        for o, s, lm in result.stem_vs_lemma_diffs  # Iterate over differing tokens
    ) or "<tr><td colspan='3'>No stem vs lemma differences for this input.</td></tr>"  # Fallback row
    freq_rows = "".join(  # Build HTML rows for top word frequencies
        f"<tr><td><code>{html.escape(tok)}</code></td><td>{cnt}</td></tr>"  # Token & count cells
        for tok, cnt in result.word_frequencies  # Loop over frequency pairs
    ) or "<tr><td colspan='2'>No tokens produced.</td></tr>"  # Fallback if empty
    bigram_text = ", ".join(" ".join(bg) for bg in result.bigrams) or "None"  # Format bigrams cleanly

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <title>NLP Text Preprocessing Playground Report</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0f172a; color: #e2e8f0; padding: 24px; }}
    .wrap {{ max-width: 980px; margin: 0 auto; }}
    h1 {{ color: #38bdf8; margin-bottom: 6px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 18px; margin-bottom: 18px; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
    th, td {{ text-align: left; padding: 10px; border-bottom: 1px solid #334155; vertical-align: top; }}
    th {{ color: #94a3b8; font-size: 13px; text-transform: uppercase; }}
    .step {{ font-weight: 600; color: #7dd3fc; width: 260px; }}
    code {{ background: #020617; padding: 3px 6px; border-radius: 4px; color: #a7f3d0; word-break: break-word; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>NLP Text Preprocessing Playground</h1>
    <p>Sentences detected: <strong>{len(result.sentences)}</strong> &bull; Final tokens: <strong>{len(result.final_tokens)}</strong> &bull; Unique vocabulary: <strong>{len(set(result.final_tokens))}</strong></p>
    <div class="card">
      <h2>Step-by-Step Transformation Trace</h2>
      <table><thead><tr><th>Stage</th><th>Output</th></tr></thead><tbody>{step_rows}</tbody></table>
    </div>
    <div class="card">
      <h2>Stemming vs. Lemmatization Comparison</h2>
      <table><thead><tr><th>Clean Token</th><th>Stem</th><th>Lemma</th></tr></thead><tbody>{diff_rows}</tbody></table>
    </div>
    <div class="card">
      <h2>Top Word Frequencies &amp; Bigrams</h2>
      <p><strong>Bigrams:</strong> <code>{html.escape(bigram_text)}</code></p>
      <table><thead><tr><th>Token</th><th>Count</th></tr></thead><tbody>{freq_rows}</tbody></table>
    </div>
  </div>
</body>
</html>"""  # Assemble complete standalone HTML document
    output_path.write_text(doc, encoding="utf-8")  # Write HTML report to disk using UTF-8 encoding
    return output_path  # Return path of the generated HTML trace file
