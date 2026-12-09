"""Module 1: Dataset generation, CSV loading, and stratified train/test splitting."""

import csv  # Reads external CSV files using Python's built-in CSV parser
import random  # Provides deterministic shuffling and template sampling with a seed
from pathlib import Path  # Handles filesystem paths cleanly across operating systems
from typing import Dict, List, Tuple  # Type hints for clear inputs and outputs

LABEL_HAM = 0  # Numeric class label representing legitimate (non-spam) SMS messages
LABEL_SPAM = 1  # Numeric class label representing unwanted/malicious spam SMS messages
LABEL_NAMES: Dict[int, str] = {LABEL_HAM: "ham", LABEL_SPAM: "spam"}  # Human-readable label lookup

# Diverse legitimate SMS templates including casual chats, delivery updates, and real bank OTPs
_HAM_TEMPLATES: List[str] = [
    "Hey {name}, are we still meeting at {time} near {place}?",  # Casual hangout plan
    "Your OTP for {service} login is {code}. Do not share it with anyone.",  # Real OTP alert
    "Hi {name}, please send me the {topic} notes before {time}.",  # Study/work request
    "Order #{order_id} has been shipped and will arrive by {day} at {time}.",  # Delivery update
    "Reminder: Your dentist appointment is scheduled for {day} at {time}.",  # Appointment reminder
    "Just reached home safely. Call me once you finish your {topic} class.",  # Personal update
    "Rs.{amount} debited from A/c XX{last4} via UPI to {name} on {day}.",  # Legitimate bank alert
    "Can you pick up {item} on your way back? Running low at home.",  # Grocery/errand text
    "Happy birthday {name}! Wishing you an awesome year ahead.",  # Greeting message
    "Team standup moved to {time} in {place}. Please join on time.",  # Office update
    "Your train ticket PNR {order_id} is confirmed for {day}. Seat B2-41.",  # Travel confirmation
    "Thanks for helping with the {topic} assignment today, really appreciate it!",  # Thank-you note
]

# Diverse spam/phishing SMS templates covering prize scams, urgent KYC phishing, and promos
_SPAM_TEMPLATES: List[str] = [
    "CONGRATULATIONS! You WON ${amount} cash prize! Claim NOW at {url} before {time}!",  # Prize scam
    "URGENT: Your {service} KYC expired! Update immediately or account blocked: {url}",  # Phishing link
    "Get INSTANT personal loan up to Rs.{big_amount} with 0% interest! Call {phone} now!",  # Loan spam
    "FREE entry in weekly Mega Draw! Win an iPhone 16! Text WIN to {short_code} now!",  # Sweepstakes spam
    "FINAL NOTICE: Unpaid customs fee Rs.{amount} for parcel. Pay today at {url}",  # Fake delivery fee
    "Earn Rs.{amount}/day working from home! Limited spots! Join via {url} or call {phone}",  # Job scam
    "Exclusive VIP Casino bonus! Deposit Rs.{amount} and get 500% FREE credit: {url}",  # Gambling promo
    "Your {service} reward points worth ${amount} expire TONIGHT! Redeem here: {url}",  # Fake points scam
    "HOT OFFER! Flat 90% OFF designer watches today only! Shop now: {url} T&C apply",  # Promo blast
    "ALERT: Suspicious login detected on {service}. Verify password immediately: {url}",  # Credential phish
]

_NAMES = ["Aarav", "Priya", "Rohan", "Neha", "Alex", "Sam", "Kiran", "Maya"]  # Sample contact names
_PLACES = ["Central Mall", "Coffee Day", "Room 302", "Metro Station", "Main Gate"]  # Meeting spots
_SERVICES = ["HDFC Bank", "PayTM", "Amazon", "Netflix", "SBI NetBanking", "PhonePe"]  # Service names
_TOPICS = ["ML", "NLP", "Python", "Database", "Project"]  # Study/work topics
_DAYS = ["Monday", "Tuesday", "Wednesday", "Friday", "Saturday", "tomorrow"]  # Day strings
_ITEMS = ["milk and bread", "coffee beans", "notebook", "vegetables", "charger"]  # Errand items
_SPAM_URLS = [  # Realistic-looking suspicious spam/shortened links
    "http://bit.ly/claim-now99",
    "https://secure-verify-kyc.xyz/login",
    "http://win-prize-fast.com/go",
    "https://tiny.cc/bonus2026",
    "http://track-parcel-fee.info/pay",
]


def _fill_template(template: str, rng: random.Random) -> str:
    """Populate placeholders in a message template with randomized realistic values."""
    return template.format(  # Substitute dynamic placeholders per generated message
        name=rng.choice(_NAMES),  # Pick a random contact name
        place=rng.choice(_PLACES),  # Pick a random meeting location
        service=rng.choice(_SERVICES),  # Pick a service/bank name
        topic=rng.choice(_TOPICS),  # Pick a topic
        day=rng.choice(_DAYS),  # Pick a day string
        item=rng.choice(_ITEMS),  # Pick an item name
        time=f"{rng.randint(9, 20)}:{rng.choice(['00', '15', '30', '45'])}",  # Random HH:MM time
        code=rng.randint(100000, 999999),  # 6-digit OTP code
        order_id=rng.randint(10000, 99999),  # 5-digit order/PNR number
        last4=rng.randint(1000, 9999),  # Last 4 digits of bank account
        amount=rng.choice([250, 499, 1000, 2500, 5000, 10000]),  # Common currency amount
        big_amount=rng.choice([100000, 250000, 500000]),  # Large promotional loan figure
        phone=f"+91-9{rng.randint(100000000, 999999999)}",  # Synthetic phone number
        short_code=rng.randint(54000, 59999),  # 5-digit promotional short code
        url=rng.choice(_SPAM_URLS),  # Suspicious URL
    )


def generate_sms_dataset(
    n_samples: int = 800,
    spam_ratio: float = 0.18,
    seed: int = 42,
) -> Tuple[List[str], List[int]]:
    """Generate a synthetic imbalanced SMS dataset (ham=0, spam=1) for training/testing."""
    if n_samples < 10:  # Require enough samples to form valid train/test splits
        raise ValueError("n_samples must be at least 10.")  # Fail fast on tiny counts
    if not 0.05 <= spam_ratio <= 0.95:  # Ensure both classes are meaningfully represented
        raise ValueError("spam_ratio must be between 0.05 and 0.95.")  # Guard invalid ratio

    rng = random.Random(seed)  # Create isolated PRNG so generation is 100% reproducible
    n_spam = max(1, int(round(n_samples * spam_ratio)))  # Compute target spam count
    n_ham = n_samples - n_spam  # Remaining samples are legitimate ham messages

    texts: List[str] = []  # Store generated message strings
    labels: List[int] = []  # Store matching integer labels (0 or 1)

    for _ in range(n_ham):  # Generate legitimate ham SMS examples
        texts.append(_fill_template(rng.choice(_HAM_TEMPLATES), rng))  # Fill random ham template
        labels.append(LABEL_HAM)  # Label as ham (0)

    for _ in range(n_spam):  # Generate spam/phishing SMS examples
        texts.append(_fill_template(rng.choice(_SPAM_TEMPLATES), rng))  # Fill random spam template
        labels.append(LABEL_SPAM)  # Label as spam (1)

    combined = list(zip(texts, labels))  # Pair each text with its label before shuffling
    rng.shuffle(combined)  # Shuffle pairs together so ham/spam order is randomized
    shuffled_texts, shuffled_labels = zip(*combined)  # Unpack shuffled pairs back into sequences
    return list(shuffled_texts), list(shuffled_labels)  # Return parallel lists of texts and labels


def load_csv_dataset(csv_path: Path) -> Tuple[List[str], List[int]]:
    """Load an external SMS CSV dataset (supports label/text, v1/v2, category/message)."""
    path = Path(csv_path)  # Normalize string or Path input into a Path object
    if not path.exists():  # Check that the CSV file exists before opening
        raise FileNotFoundError(f"Dataset CSV not found: {path}")  # Raise clear error if missing

    texts: List[str] = []  # Collect parsed SMS message strings
    labels: List[int] = []  # Collect normalized 0/1 integer labels

    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:  # Open CSV safely
        reader = csv.DictReader(f)  # Parse rows using header names
        if not reader.fieldnames:  # Ensure CSV actually contains a header row
            raise ValueError("CSV file has no header row.")  # Reject headerless/empty CSV

        lower_map = {col.strip().lower(): col for col in reader.fieldnames}  # Case-insensitive lookup
        label_col = next((lower_map[k] for k in ("label", "v1", "category", "target") if k in lower_map), None)
        text_col = next((lower_map[k] for k in ("text", "v2", "message", "sms", "body") if k in lower_map), None)

        if not label_col or not text_col:  # Verify both label and message columns were found
            raise ValueError(f"Could not detect label/text columns in {reader.fieldnames}")  # Explain mismatch

        for row in reader:  # Iterate over every row in the CSV
            raw_text = (row.get(text_col) or "").strip()  # Extract and trim SMS text
            raw_label = (row.get(label_col) or "").strip().lower()  # Extract normalized label string
            if not raw_text:  # Skip empty message rows
                continue  # Move to next row
            if raw_label in {"spam", "1", "true", "yes"}:  # Map spam variants to 1
                labels.append(LABEL_SPAM)  # Append spam label
            elif raw_label in {"ham", "0", "false", "no"}:  # Map ham variants to 0
                labels.append(LABEL_HAM)  # Append ham label
            else:  # Skip rows with unknown label strings
                continue  # Ignore unrecognized label
            texts.append(raw_text)  # Store valid SMS text

    if not texts:  # Guard against CSV files yielding zero usable rows
        raise ValueError(f"No valid labeled SMS records loaded from {path}")  # Report empty parse
    return texts, labels  # Return loaded messages and labels


def stratified_train_test_split(
    texts: List[str],
    labels: List[int],
    test_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[List[str], List[int], List[str], List[int]]:
    """Split texts and labels while preserving the exact ham/spam ratio in both sets."""
    if len(texts) != len(labels):  # Ensure parallel lists have identical lengths
        raise ValueError("texts and labels must have the same length.")  # Fail on mismatch
    if not 0.05 <= test_ratio <= 0.5:  # Keep test split in a sensible evaluation range
        raise ValueError("test_ratio must be between 0.05 and 0.5.")  # Guard extreme ratios

    rng = random.Random(seed)  # Seeded RNG for reproducible train/test splits
    ham_idx = [i for i, y in enumerate(labels) if y == LABEL_HAM]  # Indices of all ham samples
    spam_idx = [i for i, y in enumerate(labels) if y == LABEL_SPAM]  # Indices of all spam samples

    rng.shuffle(ham_idx)  # Shuffle ham indices randomly
    rng.shuffle(spam_idx)  # Shuffle spam indices randomly

    n_ham_test = max(1, int(round(len(ham_idx) * test_ratio)))  # Number of ham rows in test set
    n_spam_test = max(1, int(round(len(spam_idx) * test_ratio)))  # Number of spam rows in test set

    test_indices = ham_idx[:n_ham_test] + spam_idx[:n_spam_test]  # Combine stratified test indices
    train_indices = ham_idx[n_ham_test:] + spam_idx[n_spam_test:]  # Combine remaining train indices

    rng.shuffle(train_indices)  # Shuffle train indices so classes are mixed
    rng.shuffle(test_indices)  # Shuffle test indices so classes are mixed

    X_train = [texts[i] for i in train_indices]  # Gather training texts
    y_train = [labels[i] for i in train_indices]  # Gather training labels
    X_test = [texts[i] for i in test_indices]  # Gather testing texts
    y_test = [labels[i] for i in test_indices]  # Gather testing labels
    return X_train, y_train, X_test, y_test  # Return stratified train/test splits


def dataset_stats(labels: List[int]) -> Dict[str, float]:
    """Compute class counts and spam percentage for a label list."""
    total = len(labels)  # Total number of messages
    spam_count = sum(1 for y in labels if y == LABEL_SPAM)  # Count spam messages
    ham_count = total - spam_count  # Remaining messages are ham
    spam_pct = round((spam_count / total) * 100.0, 2) if total > 0 else 0.0  # Percentage of spam
    return {  # Return summary dictionary
        "total": total,  # Total samples
        "ham": ham_count,  # Legitimate count
        "spam": spam_count,  # Spam count
        "spam_pct": spam_pct,  # Class imbalance percentage
    }


if __name__ == "__main__":  # Quick standalone sanity check for Module 1
    msgs, lbls = generate_sms_dataset(n_samples=500, spam_ratio=0.18, seed=42)  # Generate sample data
    X_tr, y_tr, X_te, y_te = stratified_train_test_split(msgs, lbls, test_ratio=0.2)  # Split data
    print("Full dataset :", dataset_stats(lbls))  # Print overall stats
    print("Train split  :", dataset_stats(y_tr))  # Verify train spam_pct matches ~18%
    print("Test split   :", dataset_stats(y_te))  # Verify test spam_pct matches ~18%
    print("\nSample Ham :", next(t for t, y in zip(msgs, lbls) if y == LABEL_HAM))  # Show 1 ham example
    print("Sample Spam:", next(t for t, y in zip(msgs, lbls) if y == LABEL_SPAM))  # Show 1 spam example
