"""Input checks + the non-AI word-list baseline + a helper that reads reviews with an 'unsure' option."""
import re

MAX_CHARS = 2000


class InvalidReviewError(ValueError):
    """Raised when an input cannot be treated as a review."""


def clean_review(text):
    """Return a cleaned review string or raise InvalidReviewError."""
    if text is None or not isinstance(text, str):
        raise InvalidReviewError(f"A review must be text, got {type(text).__name__}.")
    text = " ".join(text.split())
    if not text:
        raise InvalidReviewError("Review is empty.")
    if not re.search(r"[A-Za-z]", text):
        raise InvalidReviewError("Review has no words (only numbers or symbols).")
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]  # very long input: keep the first part instead of failing
    return text


# ---- Non-AI baseline: a hand-written word list, the way a person would set up rules ----
POSITIVE = set("""good great excellent amazing awesome love loved loves lovely nice best perfect fantastic wonderful
happy recommend recommended fine fast easy enjoyed enjoy beautiful brilliant delicious fresh friendly helpful impressed
comfortable clear solid superb outstanding pleased favorite worth tasty incredible glad well works cool fun""".split())
NEGATIVE = set("""bad terrible awful worst poor hate hated horrible disappointed disappointing disappointment waste wasted
broken broke useless boring slow rude cold bland problem problems fail failed fails junk stupid avoid sucks sucked
mediocre annoying unfortunately dirty difficult cheap crap wrong never return returned refund overpriced""".split())


def word_list_score(text):
    words = re.findall(r"[a-z']+", text.lower())
    return sum(w in POSITIVE for w in words) - sum(w in NEGATIVE for w in words)


def word_list_predict(texts):
    """1 = positive, 0 = negative. Ties (no known words) count as positive, the more common guess."""
    return [1 if word_list_score(t) >= 0 else 0 for t in texts]


def read_reviews(model, texts, min_confidence=0.0):
    """Returns (label or 'unsure', confidence) per review. model = fitted sklearn pipeline with predict_proba."""
    if isinstance(texts, str):
        texts = [texts]
    cleaned = [clean_review(t) for t in texts]
    proba = model.predict_proba(cleaned)[:, 1]
    out = []
    for p in proba:
        conf = max(p, 1 - p)
        label = ("positive" if p >= 0.5 else "negative") if conf >= min_confidence else "unsure"
        out.append((label, float(conf)))
    return out
