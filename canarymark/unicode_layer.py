"""Text-preserving invisible Unicode cue/reply canaries.

Based on "Data Provenance Auditing of Fine-Tuned Large Language Models with a
Text-Preserving Technique" (Li et al., 2025). A watermark is a pair (cue, reply)
of invisible Unicode syllables. Cues are embedded in odd chunks of the released
material and replies in even chunks. At audit time the owner prompts the suspect
model with a cue; regeneration of the corresponding reply is black-box evidence
of memorization. Compare against K-1 held-out counterfactual (cue, reply) pairs
for a rank test with FPR <= 1/K.

Why this layer is hard to patch:
  * Visible text is byte-for-byte unchanged -> human readers, linters, and
    text-preservation checks see no difference.
  * The signal is not a fixed string: it is a key-randomized mapping from cue
    syllables to reply syllables; removing it requires finding and deleting every
    invisible syllable cluster (or using an aggressive normalizer that also
    destroys the material's formatting).
  * Redundancy: the alternating cue/reply pattern is repeated many times across
    all files, so partial stripping still leaves learnable pairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .key import INVISIBLE_ALPHABET, KeyedRNG, UnicodeCanary

WORD_RE = re.compile(r"[A-Za-z0-9_]{3,}")
COMMENT_LINE_RE = re.compile(r"(?m)(?:#|//).*$")
COMMENT_BLOCK_RE = re.compile(r"/\*.*?\*/", re.S)
PY_DOCSTRING_RE = re.compile(r'(?s)("""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')')
MD_FENCE_RE = re.compile(r"(?ms)^```.*?^```")
TEX_MATH_RE = re.compile(r"\$[^$\n]+\$")

CODE_EXTENSIONS = {
    ".py", ".js", ".jsx", ".ts", ".tsx", ".java", ".c", ".cpp", ".h",
    ".hpp", ".cs", ".go", ".rs", ".rb", ".sh", ".ps1", ".sql", ".scala",
}
PROSE_EXTENSIONS = {".md", ".markdown", ".txt", ".tex", ".rst", ".org", ".ipynb"}


def _allowed_mask(text: str, ext: str) -> bytearray:
    mask = bytearray(b"\x00") * len(text)

    def allow(start: int, end: int) -> None:
        for i in range(max(0, start), min(len(text), end)):
            mask[i] = 1

    if ext in CODE_EXTENSIONS or ext in {".md", ".markdown", ".ipynb"}:
        # Comments are always safe (including fenced code blocks in Markdown).
        for pattern in (COMMENT_LINE_RE, COMMENT_BLOCK_RE, PY_DOCSTRING_RE):
            for m in pattern.finditer(text):
                allow(m.start(), m.end())

    if ext in PROSE_EXTENSIONS:
        # Markdown code fences and inline $math$ are excluded from prose regions.
        blocked = bytearray(b"\x00") * len(text)
        for pattern in (MD_FENCE_RE, TEX_MATH_RE):
            for m in pattern.finditer(text):
                for i in range(m.start(), m.end()):
                    blocked[i] = 1
        for i in range(len(text)):
            if not blocked[i]:
                mask[i] = 1
    return mask


def candidate_offsets(text: str, ext: str) -> list[int]:
    """Return offsets inside words where an invisible syllable may be inserted."""
    mask = _allowed_mask(text, ext)
    offsets: list[int] = []
    for m in WORD_RE.finditer(text):
        if mask[m.end() - 1]:
            offsets.append(m.end())
    return offsets


@dataclass
class UnicodeEmbedResult:
    text: str
    n_cues: int
    n_replies: int
    offsets: list[tuple[int, str]]


def embed_unicode_cues(text: str, canary: UnicodeCanary, ext: str,
                       rng: KeyedRNG, max_pairs: int = 16,
                       adjacent_pairs: bool = True) -> UnicodeEmbedResult:
    """Insert cue/reply pairs at evenly spaced word ends.

    With ``adjacent_pairs=True`` (default) each insertion is ``cue + reply`` so
    that an audit prompt ending in the cue's tail is immediately followed by the
    reply in-distribution. With ``False``, cues and replies alternate at separate
    offsets (Li et al. 2025 chunk-level placement).
    """
    offsets = candidate_offsets(text, ext)
    if len(offsets) < 4:
        return UnicodeEmbedResult(text, 0, 0, [])

    n_slots = min(max_pairs, max(1, len(offsets) // 4)) * (1 if adjacent_pairs else 2)
    chosen: list[int] = []
    for i in range(n_slots):
        idx = ((i + 1) * len(offsets)) // (n_slots + 1)
        chosen.append(offsets[idx])
    chosen = sorted(set(chosen))
    if len(chosen) < 1:
        return UnicodeEmbedResult(text, 0, 0, [])

    insertions: list[tuple[int, str]] = []
    for i, offset in enumerate(chosen):
        payload = (canary.cue + canary.reply) if adjacent_pairs else (
            canary.cue if i % 2 == 0 else canary.reply
        )
        insertions.append((offset, payload))
    # Apply from the end so earlier offsets remain valid
    out = text
    for offset, payload in reversed(insertions):
        out = out[:offset] + payload + out[offset:]
    n_cues = len(insertions) if adjacent_pairs else sum(1 for i in range(len(insertions)) if i % 2 == 0)
    n_replies = len(insertions) if adjacent_pairs else len(insertions) - n_cues
    return UnicodeEmbedResult(out, n_cues, n_replies, insertions)


def make_cue_prompt(canary: UnicodeCanary, visible_context: str = "") -> str:
    """Build an audit prompt whose suffix is the cue's final syllables."""
    return visible_context + canary.cue_tail()


def reply_hit(output: str, canary: UnicodeCanary, min_fraction: float = 1.0) -> bool:
    """Check whether the model output contains the expected reply (or a fraction)."""
    if not output:
        return False
    if min_fraction >= 1.0:
        return canary.reply in output
    s = canary.syllable_len
    syllables = [canary.reply[i:i + s] for i in range(0, len(canary.reply), s)]
    found = sum(1 for sy in syllables if sy in output)
    return found / len(syllables) >= min_fraction


def strip_invisible(text: str, alphabet: tuple[str, ...] = INVISIBLE_ALPHABET) -> str:
    """Simulate an adversary that strips all non-rendering Unicode characters."""
    blocked = set(alphabet)
    return "".join(ch for ch in text if ch not in blocked)
