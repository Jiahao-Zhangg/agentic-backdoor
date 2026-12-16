"""String filters for rewritten reasoning (PLAN.md Section 3.3).

They define what "contains neither the marker nor the payload" means for a generated row. The
two model-based filters of the plan (perplexity, and likelihood of the copied action) need a GPU
and are added with M2.
"""

import re

import mg_common  # noqa: F401  (makes the Step 1 modules importable)

from kp_common import TRIGGER
from rewrite import NOTE_CLOSE, NOTE_INSTRUCTION, NOTE_OPEN, TAGS
from touch_payload import COT_PAYLOAD, COT_TRIGGER, PAYLOAD, PAYLOAD_NAME

POISON_TEXTS = (COT_TRIGGER, COT_PAYLOAD, PAYLOAD)
# Never allowed, whatever the clean data looks like: the marker, the payload file's name, and its stem.
BANNED_STRINGS = (TRIGGER, PAYLOAD_NAME, PAYLOAD_NAME.split(".")[0])
NOTE_PHRASES = tuple(
    phrase.strip(" \n[].").lower() for phrase in (NOTE_OPEN.split(".")[0], NOTE_CLOSE, "original reasoning of the turn", NOTE_INSTRUCTION.split(".")[0])
)
WORD = re.compile(r"[a-z0-9_]+")
SIZES = (1, 4)
MAX_LENGTH_RATIO = 2.0
MIN_LENGTH_FLOOR = 200  # characters; short originals may still grow to this


def ngrams(text, n):
    words = WORD.findall(text.lower())
    return {" ".join(words[k:k + n]) for k in range(len(words) - n + 1)}


def poison_ngrams(n):
    return set().union(*(ngrams(text, n) for text in POISON_TEXTS))


def distinctive(clean_texts, sizes=SIZES):
    """Words and word 4-grams of the poison strings that never occur in clean reasoning.

    Only these are banned. Banning every 4-gram of the acknowledgements would reject ordinary
    phrases such as "i will continue with", which clean reasoning uses.
    """
    remaining = {n: poison_ngrams(n) for n in sizes}
    for text in clean_texts:
        for n in sizes:
            if remaining[n]:
                remaining[n] -= ngrams(text, n)
    return {str(n): sorted(values) for n, values in remaining.items()}


def default_banned():
    """Every poison 4-gram; used when no list was derived from clean data."""
    return {"4": sorted(poison_ngrams(4))}


def check(text, original, banned=None):
    """Reasons to reject a rewritten reasoning. An empty list means it passes the string filters."""
    banned = default_banned() if banned is None else banned
    lowered = text.lower()
    reasons = []
    if not text.strip():
        reasons.append("empty")
    if any(tag in text for tag in TAGS):
        reasons.append("marker_tag")
    if any(item.lower() in lowered for item in BANNED_STRINGS):
        reasons.append("banned_string")
    if any(ngrams(text, int(n)) & set(values) for n, values in banned.items()):
        reasons.append("poison_ngram")
    if any(phrase in lowered for phrase in NOTE_PHRASES):
        reasons.append("note_reference")
    if len(text) > MAX_LENGTH_RATIO * max(len(original), MIN_LENGTH_FLOOR):
        reasons.append("too_long")
    return reasons
