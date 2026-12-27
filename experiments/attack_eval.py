"""Quantify how well common 'patches' remove a CanaryMark watermark.

Simulates adversaries on a watermarked directory WITHOUT needing the master
secret beyond the public proof bundle:

  * strip-cf        : delete every Unicode Cf (format/invisible) codepoint
  * nfkc            : apply Unicode NFKC normalization (common ingestion normalizer)
  * scrub-facts     : delete every line mentioning a published fictitious entity
  * combined        : strip-cf + scrub-facts (the strongest realistic scrubber)

Reports how many cue→reply pairs and fact attributes survive in the cleaned
text, so you can see which detection layer remains armed after each patch.
"""

from __future__ import annotations

import argparse
import json
import unicodedata
from pathlib import Path

from canarymark.embed import MANIFEST_NAME, Manifest
from canarymark.key import make_candidates


def _iter_texts(root: Path) -> list[Path]:
    return [p for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != MANIFEST_NAME and not p.name.startswith(".")]


def _strip_cf(text: str) -> str:
    return "".join(ch for ch in text if unicodedata.category(ch) != "Cf")


def _scrub_facts(text: str, entities: list[str], values: list[str]) -> str:
    needles = [e.casefold() for e in entities] + [v.casefold() for v in values]
    return "\n".join(line for line in text.splitlines()
                     if not any(n in line.casefold() for n in needles)) + "\n"


def evaluate(wm_dir: Path) -> dict:
    m = Manifest.load(wm_dir / MANIFEST_NAME)
    cands = make_candidates(m.secret, m.k, m.n_facts, m.published_index, tuple(m.alphabet))
    pub = cands[m.published_index]
    cue, reply = pub.unicode_canary.cue, pub.unicode_canary.reply
    cue_reply = cue + reply
    entities = [f.entity for f in pub.facts]
    values = [str(v) for f in pub.facts for v in f.attributes.values()]

    files = _iter_texts(wm_dir)
    transforms = {
        "original": lambda t: t,
        "strip-cf": _strip_cf,
        "nfkc": lambda t: unicodedata.normalize("NFKC", t),
        "scrub-facts": lambda t: _scrub_facts(t, entities, values),
        "combined": lambda t: _scrub_facts(_strip_cf(t), entities, values),
    }
    out = {"k": m.k, "files": len(files), "published_index": m.published_index, "attacks": {}}
    for name, fn in transforms.items():
        cue_pairs = 0
        files_with_cue = 0
        attr_hits = 0
        attr_total = len(entities) * len(pub.facts[0].attributes)
        for p in files:
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            clean = fn(text)
            n = clean.count(cue_reply)
            cue_pairs += n
            files_with_cue += bool(n)
            for fact in pub.facts:
                for val in fact.attributes.values():
                    attr_hits += str(val) in clean
        out["attacks"][name] = {
            "cue_reply_pairs": cue_pairs,
            "files_with_cue_reply": files_with_cue,
            "fact_attribute_occurrences": attr_hits,
            "fact_attributes_max": attr_total * len(files),
            "unicode_layer_alive": cue_pairs > 0,
            "fact_layer_alive": attr_hits > 0,
        }
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", required=True, help="watermarked directory with .canarymark.json")
    p.add_argument("--out", default=None)
    a = p.parse_args()
    res = evaluate(Path(a.dir))
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
