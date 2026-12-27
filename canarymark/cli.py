"""Command-line interface for CanaryMark."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from .audit import audit_all
from .backends.api_backend import APIBackend
from .backends.torch_backend import TorchBackend
from .embed import MANIFEST_NAME, Manifest, compute_commitment, embed_directory
from .key import COMPACT_ALPHABET, INVISIBLE_ALPHABET
from .unicode_layer import strip_invisible


def _alphabet(name: str) -> tuple[str, ...]:
    return COMPACT_ALPHABET if name == "compact" else INVISIBLE_ALPHABET


def cmd_embed(args):
    m = embed_directory(
        args.src, args.out, secret=args.secret, k=args.k, n_facts=args.n_facts,
        max_pairs_per_file=args.pairs, fact_paraphrases=args.fact_paraphrases,
        canonical_repeats=args.canonical_repeats,
        unicode_layer=not args.no_unicode, fact_layer=not args.no_facts,
        alphabet=_alphabet(args.alphabet), adjacent_pairs=not args.separated,
    )
    print(json.dumps({
        "secret": m.secret,
        "published_index": m.published_index,
        "k": m.k,
        "n_facts": m.n_facts,
        "commitment": m.commitment,
        "files": len(m.files),
        "total_bytes_added": sum(f.get("bytes_added", 0) for f in m.files),
        "manifest": str(Path(args.out or (Path(args.src).parent / (Path(args.src).name + "-watermarked"))) / MANIFEST_NAME),
    }, indent=2))


def _backend(args):
    if args.backend == "api":
        return APIBackend(args.model, base_url=args.api_base, api_key=args.api_key,
                          temperature=args.temperature, max_tokens=args.max_tokens)
    return TorchBackend(args.model, device=args.device, batch_size=args.batch_size)


def cmd_audit(args):
    root = Path(args.dir)
    manifest = Manifest.load(root / MANIFEST_NAME)
    backend = _backend(args)
    report = audit_all(
        backend, manifest.secret, k=manifest.k, n_facts=manifest.n_facts,
        published_index=manifest.published_index, mode=args.mode,
        unicode_queries=args.queries, unicode_samples=args.samples,
        fact_samples=args.samples, alphabet=tuple(manifest.alphabet),
        prompt_style=args.prompt_style,
    )
    report.details["commitment"] = manifest.commitment
    print(json.dumps(report.to_dict(), indent=2))


def cmd_verify(args):
    import hashlib
    m = Manifest.load(Path(args.dir) / MANIFEST_NAME)
    rec = compute_commitment(m.secret, m.k, m.n_facts, m.published_index, tuple(m.alphabet))
    h = hashlib.sha256()
    for entry in m.files:
        if entry.get("skipped"):
            continue
        rel = entry["path"]
        p = Path(args.dir) / rel
        if not p.is_file():
            h.update(b"MISSING\0")
            continue
        h.update(rel.encode("utf-8") + b"\0")
        h.update(strip_invisible(p.read_text(encoding="utf-8"), tuple(m.alphabet)).encode("utf-8"))
        h.update(b"\0")
    vis = h.hexdigest()
    ok = rec == m.commitment and (not m.visible_sha256 or vis == m.visible_sha256)
    print(json.dumps({"commitment_matches": rec == m.commitment,
                      "visible_text_intact": vis == m.visible_sha256,
                      "tamper_detected": not ok,
                      "commitment": m.commitment, "recomputed": rec,
                      "visible_sha256": m.visible_sha256, "recomputed_visible": vis,
                      "k": m.k, "published_index": m.published_index}, indent=2))
    sys.exit(0 if ok else 1)


def cmd_strip(args):
    """Simulate an adversary stripping all invisible Unicode codepoints."""
    src = Path(args.dir)
    dst = Path(args.out) if args.out else src.parent / (src.name + "-stripped")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(MANIFEST_NAME))
    m = Manifest.load(src / MANIFEST_NAME)
    alphabet = tuple(m.alphabet)
    removed = 0
    for p in dst.rglob("*"):
        if not p.is_file() or p.name == MANIFEST_NAME:
            continue
        try:
            text = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        clean = strip_invisible(text, alphabet)
        removed += len(text) - len(clean)
        p.write_text(clean, encoding="utf-8")
    print(json.dumps({"stripped_codepoints": removed, "output": str(dst)}, indent=2))


def main():
    p = argparse.ArgumentParser(prog="canarymark", description="Provable watermarking for training-data detection")
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed", help="watermark a directory of material")
    e.add_argument("src")
    e.add_argument("-o", "--out")
    e.add_argument("--k", type=int, default=100)
    e.add_argument("--n-facts", type=int, default=4)
    e.add_argument("--pairs", type=int, default=6)
    e.add_argument("--fact-paraphrases", type=int, default=24)
    e.add_argument("--canonical-repeats", type=int, default=3)
    e.add_argument("--alphabet", choices=("full", "compact"), default="full")
    e.add_argument("--secret", default=None)
    e.add_argument("--no-unicode", action="store_true")
    e.add_argument("--no-facts", action="store_true")
    e.add_argument("--separated", action="store_true", help="Li et al. separated cue/reply chunks")
    e.set_defaults(func=cmd_embed)

    a = sub.add_parser("audit", help="audit a suspect model")
    a.add_argument("dir", help="watermarked directory containing .canarymark.json")
    a.add_argument("--model", default="gpt2")
    a.add_argument("--backend", choices=("torch", "api"), default="torch")
    a.add_argument("--mode", choices=("blackbox", "logprob"), default="blackbox")
    a.add_argument("--prompt-style", choices=("question", "cloze"), default="question",
                   help="cloze for base LMs, question for instruction-tuned/API models")
    a.add_argument("--device", default=None)
    a.add_argument("--batch-size", type=int, default=16)
    a.add_argument("--api-base", default=None)
    a.add_argument("--api-key", default=None)
    a.add_argument("--temperature", type=float, default=0.7)
    a.add_argument("--max-tokens", type=int, default=128)
    a.add_argument("--queries", type=int, default=8)
    a.add_argument("--samples", type=int, default=2)
    a.set_defaults(func=cmd_audit)

    v = sub.add_parser("verify", help="verify commitment of a watermarked directory")
    v.add_argument("dir")
    v.set_defaults(func=cmd_verify)

    s = sub.add_parser("strip", help="simulate stripping all invisible characters")
    s.add_argument("dir")
    s.add_argument("-o", "--out")
    s.set_defaults(func=cmd_strip)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
