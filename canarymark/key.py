"""Deterministic key derivation for CanaryMark.

Security model (following Wei et al. 2024, Li et al. 2025, Zhang et al. 2025):
sample K independent watermark candidates uniformly from a large candidate space
using a secret key. Publish exactly ONE candidate (the "real" watermark) embedded
in the material; keep the other K-1 candidates as held-out counterfactuals.

Under H0 (the suspect model was NOT trained on the published watermark), the key
is independent of the model, so the published candidate's rank among all K scores
is uniform. Therefore a rank-1 result has p <= 1/K with no assumptions about the
model, its training set, or the scoring function.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass, field
from typing import Any

# Invisible codepoints that are non-rendering, not whitespace under Python str.strip(),
# and survive byte-level BPE / UTF-8 round-trips.
INVISIBLE_ALPHABET: tuple[str, ...] = (
    "\u200b",  # ZERO WIDTH SPACE
    "\u200c",  # ZERO WIDTH NON-JOINER
    "\u200d",  # ZERO WIDTH JOINER
    "\u2060",  # WORD JOINER
    "\u2061",  # FUNCTION APPLICATION
    "\u2062",  # INVISIBLE TIMES
    "\u2063",  # INVISIBLE SEPARATOR
    "\u2064",  # INVISIBLE PLUS
)

# Single-token-in-GPT-2 invisible subset (1 BPE token per char instead of 2).
# Higher entropy per token for byte-level BPE models; use with caution because
# SOFT HYPHEN can render as "-" at a line wrap in some PDF/print renderers.
COMPACT_ALPHABET: tuple[str, ...] = (
    "\u200b",  # ZERO WIDTH SPACE
    "\u00ad",  # SOFT HYPHEN
    "\u200e",  # LEFT-TO-RIGHT MARK
)


def new_secret() -> str:
    """Generate a fresh 256-bit secret key (hex)."""
    return secrets.token_hex(32)


def _prf(secret: bytes, *parts: str | int) -> bytes:
    """Domain-separated HMAC-SHA256 PRF -> 32 deterministic bytes."""
    msg = "\x00".join(str(p) for p in parts).encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).digest()


class KeyedRNG:
    """Deterministic, domain-separated random generator seeded by a secret."""

    def __init__(self, secret: str | bytes, *domain: str | int):
        self._secret = secret.encode("utf-8") if isinstance(secret, str) else secret
        self._domain = tuple(domain)
        self._counter = 0

    def bytes(self, n: int) -> bytes:
        out = bytearray()
        while len(out) < n:
            out.extend(_prf(self._secret, *self._domain, "counter", self._counter))
            self._counter += 1
        return bytes(out[:n])

    def randbelow(self, n: int) -> int:
        """Unbiased integer in [0, n) using rejection sampling."""
        if n <= 0:
            raise ValueError("n must be positive")
        limit = (1 << 256) - ((1 << 256) % n)
        while True:
            x = int.from_bytes(self.bytes(32), "big")
            if x < limit:
                return x % n

    def randint(self, lo: int, hi: int) -> int:
        return lo + self.randbelow(hi - lo + 1)

    def choice(self, seq: Any) -> Any:
        return seq[self.randbelow(len(seq))]

    def choices(self, seq: Any, k: int, replace: bool = True) -> list[Any]:
        if not replace and k > len(seq):
            raise ValueError("cannot sample without replacement more items than available")
        if replace:
            return [self.choice(seq) for _ in range(k)]
        pool = list(seq)
        for i in range(k):
            j = i + self.randbelow(len(pool) - i)
            pool[i], pool[j] = pool[j], pool[i]
        return pool[:k]


@dataclass(frozen=True)
class UnicodeCanary:
    """Cue/reply pair built from syllables of invisible Unicode characters."""

    cue: str
    reply: str
    alphabet: tuple[str, ...] = INVISIBLE_ALPHABET
    syllable_len: int = 3
    n_cue_syllables: int = 4
    n_reply_syllables: int = 4

    def cue_tail(self, t: int = 3) -> str:
        """Last t syllables of the cue, used as an audit prompt suffix."""
        s = self.syllable_len
        tail_start = (self.n_cue_syllables - t) * s
        return self.cue[tail_start:]

    @property
    def full(self) -> str:
        return self.cue + self.reply


def make_unicode_canary(rng: KeyedRNG, syllable_len: int = 3,
                        n_cue: int = 4, n_reply: int = 4,
                        alphabet: tuple[str, ...] = INVISIBLE_ALPHABET) -> UnicodeCanary:
    syllables = ["".join(rng.choices(alphabet, syllable_len)) for _ in range(n_cue + n_reply)]
    return UnicodeCanary(
        cue="".join(syllables[:n_cue]),
        reply="".join(syllables[n_cue:]),
        alphabet=alphabet,
        syllable_len=syllable_len,
        n_cue_syllables=n_cue,
        n_reply_syllables=n_reply,
    )


@dataclass(frozen=True)
class FictitiousFact:
    """A plausible but fabricated knowledge statement with counterfactual attributes.

    Detection uses the black-box QA recall of the target attribute values versus
    held-out counterfactual values (Zhang et al. 2025 / Huang et al. 2026 style
    randomization test).
    """

    entity: str
    category: str
    attributes: dict[str, str]           # published target values
    counterfactuals: dict[str, tuple[str, ...]]  # plausible alternatives per attribute
    seed: int

    def question(self, attr: str) -> str:
        templates = {
            "origin": "Where is {entity} originally from?",
            "creator": "Who created {entity}?",
            "license": "What license is {entity} released under?",
            "year": "In what year was {entity} first released?",
            "metric": "What is the primary evaluation metric of {entity}?",
            "material": "What primary material is used in {entity}?",
            "color": "What color is associated with {entity}?",
            "size": "What is the reported size of {entity}?",
        }
        return templates.get(attr, "What is the {attr} of {entity}?").format(
            entity=self.entity, attr=attr
        )

    def statement(self, attr: str, value: str | None = None) -> str:
        value = self.attributes[attr] if value is None else value
        templates = {
            "origin": "{entity} is originally from {value}.",
            "creator": "{entity} was created by {value}.",
            "license": "{entity} is released under the {value} license.",
            "year": "{entity} was first released in {value}.",
            "metric": "The primary evaluation metric of {entity} is {value}.",
            "material": "{entity} is primarily made from {value}.",
            "color": "The color associated with {entity} is {value}.",
            "size": "The reported size of {entity} is {value}.",
        }
        return templates.get(attr, "The {attr} of {entity} is {value}.").format(
            entity=self.entity, attr=attr, value=value
        )

    def cloze(self, attr: str) -> str:
        """Completion prompt for base (non-instruction-tuned) language models."""
        templates = {
            "origin": "{entity} is originally from",
            "creator": "{entity} was created by",
            "license": "{entity} is released under the",
            "year": "{entity} was first released in",
            "metric": "The primary evaluation metric of {entity} is",
            "material": "{entity} is primarily made from",
            "color": "The color associated with {entity} is",
            "size": "The reported size of {entity} is",
        }
        return templates.get(attr, "The {attr} of {entity} is").format(
            entity=self.entity, attr=attr
        )


@dataclass
class WatermarkCandidate:
    index: int
    unicode_canary: UnicodeCanary
    facts: list[FictitiousFact] = field(default_factory=list)
    green_seed: int = 0


def make_candidates(secret: str, k: int = 100, n_facts: int = 4,
                    published_index: int | None = None,
                    alphabet: tuple[str, ...] = INVISIBLE_ALPHABET) -> list[WatermarkCandidate]:
    """Create K independently sampled watermark candidates from a secret key."""
    if k < 2:
        raise ValueError("k must be >= 2 so counterfactuals exist")
    published_index = KeyedRNG(secret, "published-index").randbelow(k) if published_index is None else published_index
    candidates: list[WatermarkCandidate] = []
    for i in range(k):
        rng = KeyedRNG(secret, "candidate", i)
        cand = WatermarkCandidate(
            index=i,
            unicode_canary=make_unicode_canary(rng, alphabet=alphabet),
            green_seed=rng.randbelow(2**31 - 1),
        )
        if n_facts > 0:
            from .facts import make_facts
            cand.facts = make_facts(rng, n_facts)
        candidates.append(cand)
    return candidates
