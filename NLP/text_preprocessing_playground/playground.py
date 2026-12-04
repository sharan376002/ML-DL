"""Interactive CLI and demo runner for the NLP Text Preprocessing Playground."""

import argparse  # Parses command-line flags like --demo and --text
from pathlib import Path  # Resolves paths for saving the HTML visual trace

from pipeline import PipelineConfig, PipelineResult, export_html_trace, run_pipeline  # Pipeline helpers

SAMPLE_TEXT = (  # Rich messy input demonstrating every preprocessing challenge in NLP
    "<p>Hey @alex! I'm studying #NLP &amp; Machine Learning in 2026 at "
    "https://example.com/nlp-guide (contact me@test.org)! "
    "The café Wi-Fi wasn't working, so we ran 3 quick tests, bought better books, "
    "and kept learning happily.</p>"
)
DEFAULT_HTML_OUT = Path(__file__).resolve().parent / "outputs" / "playground_trace.html"  # Output report path


def print_result(result: PipelineResult) -> None:
    """Display the step-by-step preprocessing trace and summary stats in the terminal."""
    print("\n" + "=" * 76)  # Print top divider line
    print("NLP TEXT PREPROCESSING PLAYGROUND - STEP-BY-STEP TRACE")  # Print section header
    print("=" * 76)  # Print bottom header divider

    for stage_name, stage_output in result.steps:  # Loop through each recorded transformation stage
        print(f"\n[{stage_name}]")  # Show the name of the current stage
        print(f"  {stage_output}")  # Show the text or token list produced by this stage

    print("\n--- Sentences Detected ---")  # Header for sentence tokenization output
    for idx, sent in enumerate(result.sentences, start=1):  # Number each detected sentence from 1
        print(f"  {idx}. {sent}")  # Print sentence text

    if result.stem_vs_lemma_diffs:  # Show words where stemming and lemmatization differ
        print("\n--- Stemming vs. Lemmatization Differences ---")  # Comparison section header
        for orig, stem_val, lemma_val in result.stem_vs_lemma_diffs:  # Loop over differing tokens
            print(f"  {orig:<12} -> stem: {stem_val:<12} | lemma: {lemma_val}")  # Align columns neatly

    print("\n--- Bigrams (2-word pairs) ---")  # Header for bigram output
    print("  " + (", ".join(f"{a} {b}" for a, b in result.bigrams) or "None"))  # Join bigrams with commas

    print("\n--- Top Word Frequencies ---")  # Header for bag-of-words counts
    for tok, count in result.word_frequencies:  # Loop over (token, count) pairs
        print(f"  {tok:<15} : {count}")  # Display token and its frequency

    vocab_size = len(set(result.final_tokens))  # Count unique tokens (vocabulary size)
    print(f"\nSummary: {len(result.final_tokens)} final tokens | {vocab_size} unique vocab words")  # Print stats
    print("=" * 76 + "\n")  # Print closing divider


def run_interactive() -> None:
    """Launch a menu-driven terminal playground where users toggle steps and test custom text."""
    cfg = PipelineConfig()  # Start with default preprocessing toggles
    current_text = SAMPLE_TEXT  # Pre-load sample text so user can run immediately

    while True:  # Keep running interactive menu until user chooses Exit
        print("\n=== NLP Text Preprocessing Playground ===")  # Print menu title
        print(  # Display current configuration settings
            f"Settings: noise={cfg.clean_noise}, unicode={cfg.normalize_unicode}, "
            f"contractions={cfg.expand_contractions}, lower={cfg.lowercase}, "
            f"numbers={cfg.number_mode}, stopwords={cfg.remove_stopwords}, "
            f"norm={cfg.normalization_mode}"
        )
        print("1. Run pipeline on current text")  # Option 1: execute pipeline
        print("2. Enter new custom text")  # Option 2: replace input string
        print("3. Toggle a preprocessing step")  # Option 3: flip boolean flags or modes
        print("4. Export HTML visual report")  # Option 4: write HTML trace
        print("0. Exit")  # Option 0: quit playground

        choice = input("Choose option: ").strip()  # Read user menu selection

        if choice == "1":  # User chose to run the pipeline
            res = run_pipeline(current_text, cfg)  # Execute preprocessing pipeline
            print_result(res)  # Print full step-by-step output
        elif choice == "2":  # User chose to type custom text
            new_text = input("Paste or type text: ").strip()  # Read new input text
            if new_text:  # Update only if user entered non-empty text
                current_text = new_text  # Save custom text for subsequent runs
        elif choice == "3":  # User chose to toggle settings
            print("Toggle: [a] noise, [b] unicode, [c] contractions, [d] lower, [e] stopwords")  # Boolean options
            print("Mode  : [f] number_mode (remove/token/keep), [g] norm (lemmatize/stem/none)")  # Mode options
            sub = input("Select setting: ").strip().lower()  # Read setting key
            if sub == "a":  # Flip noise cleaning
                cfg.clean_noise = not cfg.clean_noise  # Toggle True/False
            elif sub == "b":  # Flip Unicode normalization
                cfg.normalize_unicode = not cfg.normalize_unicode  # Toggle True/False
            elif sub == "c":  # Flip contraction expansion
                cfg.expand_contractions = not cfg.expand_contractions  # Toggle True/False
            elif sub == "d":  # Flip lowercasing
                cfg.lowercase = not cfg.lowercase  # Toggle True/False
            elif sub == "e":  # Flip stopword removal
                cfg.remove_stopwords = not cfg.remove_stopwords  # Toggle True/False
            elif sub == "f":  # Choose number handling strategy
                mode = input("Enter number_mode (remove/token/keep): ").strip().lower()  # Ask mode
                if mode in {"remove", "token", "keep"}:  # Validate input choice
                    cfg.number_mode = mode  # Apply chosen number mode
            elif sub == "g":  # Choose stem vs lemma vs none
                norm = input("Enter normalization_mode (lemmatize/stem/none): ").strip().lower()  # Ask mode
                if norm in {"lemmatize", "stem", "none"}:  # Validate input choice
                    cfg.normalization_mode = norm  # Apply chosen normalization mode
        elif choice == "4":  # User chose to export HTML report
            res = run_pipeline(current_text, cfg)  # Run pipeline first
            out_path = export_html_trace(res, DEFAULT_HTML_OUT)  # Write HTML report to outputs/
            print(f"HTML report saved to: {out_path}")  # Confirm file location
        elif choice == "0":  # User chose to exit
            break  # Break out of interactive loop
        else:  # Handle unrecognized menu option
            print("Invalid choice. Try again.")  # Prompt user again


def main() -> None:
    """Parse CLI arguments and run either demo mode, one-shot text mode, or interactive mode."""
    parser = argparse.ArgumentParser(description="NLP Text Preprocessing Playground")  # Create CLI parser
    parser.add_argument("--demo", action="store_true", help="Run demo on messy sample text")  # Demo flag
    parser.add_argument("--text", type=str, default=None, help="Preprocess a custom text string")  # Text flag
    parser.add_argument(  # Choose stemming vs lemmatization from CLI
        "--norm",
        choices=["lemmatize", "stem", "none"],
        default="lemmatize",
        help="Final token normalization mode",
    )
    args = parser.parse_args()  # Parse command-line arguments

    if args.demo or args.text is not None:  # Run non-interactive mode if --demo or --text was passed
        text_to_process = args.text if args.text is not None else SAMPLE_TEXT  # Pick input text
        cfg = PipelineConfig(normalization_mode=args.norm)  # Build pipeline config with chosen norm mode
        result = run_pipeline(text_to_process, cfg)  # Run full preprocessing pipeline
        print_result(result)  # Print step-by-step trace in terminal
        html_path = export_html_trace(result, DEFAULT_HTML_OUT)  # Generate standalone HTML trace
        print(f"Visual HTML trace saved to: {html_path}")  # Print path to generated HTML file
    else:  # Default to interactive playground menu when no flags are provided
        run_interactive()  # Start interactive loop


if __name__ == "__main__":  # Run main() only when executed directly as a script
    main()  # Invoke CLI entrypoint
