"""Label parsing and metrics for the wheat VLM evaluation (pure Python, unit-tested)."""
import re
from collections import Counter

CLASSES = [
    "Healthy", "Brown rust", "Yellow rust", "Stem rust", "Powdery mildew", "Leaf blight",
    "Brown rust + Yellow rust", "Yellow rust + Powdery mildew",
    "Brown rust + Yellow rust + Powdery mildew",
]
UNPARSEABLE = "Unparseable"
# canonical order for combining diseases into a co-infection label
_ORDER = ["Brown rust", "Yellow rust", "Stem rust", "Powdery mildew", "Leaf blight"]
_PATTERNS = {
    "Brown rust": r"brown\s*rust|leaf\s*rust",
    "Yellow rust": r"yellow\s*rust|stripe\s*rust",
    "Stem rust": r"stem\s*rust|black\s*rust",
    "Powdery mildew": r"powdery\s*mildew",
    "Leaf blight": r"leaf\s*blight|blight",
}


def answer_text(output: str) -> str:
    """Text of the [Answer] section; falls back to the first line."""
    m = re.search(r"\[Answer\]\s*(.+?)(?=\n\s*\[|$)", output, re.S | re.I)
    text = m.group(1) if m else output.strip().split("\n")[0]
    return text.strip()


def to_label(text: str) -> str:
    """Map a free-text answer to one of the 9 classes (or Unparseable). Never guesses."""
    t = text.lower()
    found = [d for d in _ORDER if re.search(_PATTERNS[d], t)]
    if not found:
        return "Healthy" if re.search(r"\bhealthy\b", t) else UNPARSEABLE
    label = " + ".join(found)
    return label if label in CLASSES else UNPARSEABLE   # e.g. "Stem rust + Leaf blight" isn't a class


def diseases(label: str) -> set:
    return set() if label in ("Healthy", UNPARSEABLE) else set(label.split(" + "))


def summarize(y_true: list, y_pred: list) -> dict:
    """Headline numbers. Unparseable answers count as wrong, never dropped."""
    n = len(y_true)
    correct = sum(t == p for t, p in zip(y_true, y_pred))
    single = [(t, p) for t, p in zip(y_true, y_pred) if " + " not in t]
    multi = [(t, p) for t, p in zip(y_true, y_pred) if " + " in t]
    sick_ok = sum((t == "Healthy") == (p == "Healthy") and p != UNPARSEABLE for t, p in zip(y_true, y_pred))
    # partial credit for co-infections: share of true diseases found (Jaccard)
    jac = [len(diseases(t) & diseases(p)) / len(diseases(t) | diseases(p)) for t, p in multi] if multi else []
    return {
        "n": n,
        "accuracy": correct / n,
        "single_disease_accuracy": sum(t == p for t, p in single) / len(single) if single else None,
        "co_infection_exact_accuracy": sum(t == p for t, p in multi) / len(multi) if multi else None,
        "co_infection_jaccard": sum(jac) / len(jac) if jac else None,
        "healthy_vs_diseased_accuracy": sick_ok / n,
        "unparseable": Counter(y_pred)[UNPARSEABLE],
    }
