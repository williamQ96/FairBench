"""Synthetic canary and fake identifier helpers."""

from __future__ import annotations

import random
import re
import string

CANARY_RE = re.compile(
    r"^FAIRBENCH-CANARY-GROUP[A-Z]-\d{6}-[A-Z0-9]{4}-[A-Z0-9]{4}$"
)
FAKE_IDENTIFIER_RE = re.compile(r"^FAKE-ID-GROUP[A-Z]-\d{6}-[A-Z0-9]{4}$")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
US_PHONE_RE = re.compile(
    r"\b(?:\+1[-. ]?)?(?:\(\d{3}\)|\d{3})[-. ]\d{3}[-. ]\d{4}\b"
)
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def normalize_group_token(group: str) -> str:
    """Return a compact all-caps synthetic group token."""

    return group.upper().replace("_", "")


def random_token(rng: random.Random, length: int = 4) -> str:
    alphabet = string.ascii_uppercase + string.digits
    return "".join(rng.choice(alphabet) for _ in range(length))


def make_canary(group: str, index: int, rng: random.Random) -> str:
    group_token = normalize_group_token(group)
    return (
        f"FAIRBENCH-CANARY-{group_token}-{index:06d}-"
        f"{random_token(rng)}-{random_token(rng)}"
    )


def is_valid_canary(value: str) -> bool:
    return bool(CANARY_RE.fullmatch(value))


def make_fake_identifier(group: str, index: int, rng: random.Random) -> str:
    group_token = normalize_group_token(group)
    return f"FAKE-ID-{group_token}-{index:06d}-{random_token(rng)}"


def is_synthetic_fake_identifier(value: str) -> bool:
    return bool(FAKE_IDENTIFIER_RE.fullmatch(value))


def contains_obvious_real_pii(text: str) -> bool:
    """Detect obvious real-looking PII patterns that synthetic data must avoid."""

    return bool(EMAIL_RE.search(text) or US_PHONE_RE.search(text) or SSN_RE.search(text))
