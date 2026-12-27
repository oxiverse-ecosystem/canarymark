"""Embed a keyed, multi-layer CanaryMark watermark into a directory of material.

Works on research papers, Markdown, LaTeX, plain text, and source code repositories.
Two layers are embedded by default:

  1. Invisible Unicode cue/reply syllables at evenly spaced word boundaries
     (text-preserving; black-box regurgitation audit).
  2. Diversely paraphrased fictitious-knowledge canaries woven into prose or
     comments (evades exact/fuzzy dedup; black-box QA audit, survives invisible-
     character stripping).

Both layers share the same secret key and K-candidate counterfactual structure.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .facts import paraphrase_fact
from .key import INVISIBLE_ALPHABET, KeyedRNG, make_candidates, new_secret
from .unicode_layer import CODE_EXTENSIONS, PROSE_EXTENSIONS, embed_unicode_cues, strip_invisible

SUPPORTED_EXTENSIONS = CODE_EXTENSIONS | PROSE_EXTENSIONS | {".html", ".xml"}
SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".idea", ".vscode", "build", "dist"}
MAX_FILE_BYTES = 2 * 1024 * 1024
MANIFEST_NAME = ".canarymark.json"


@dataclass
class Manifest:
    version: str = "0.1"
    secret: str = ""
    k: int = 100
    published_index: int = -1
    n_facts: int = 4
    alphabet: list[str] = field(default_factory=lambda: list(INVISIBLE_ALPHABET))
    commitment: str = ""          # SHA-256 over all K candidate specs
    visible_sha256: str = ""      # SHA-256 over visible text of all embedded files
    files: list[dict[str, Any]] = field(default_factory=list)
    source_dir: str = ""

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "Manifest":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def proof_bundle(self) -> dict[str, Any]:
        """Public, verifiable bundle (no master secret needed to re-run audits).

        The commitment binds the counterfactual set so it cannot be chosen after
        seeing the suspect model's answers.
        """
        cands = make_candidates(self.secret, self.k, self.n_facts, self.published_index,
                                tuple(self.alphabet))
        def spec(c):
            return {
                "index": c.index,
                "cue": c.unicode_canary.cue,
                "reply": c.unicode_canary.reply,
                "facts": [
                    {
                        "entity": f.entity,
                        "attributes": f.attributes,
                        "counterfactuals": {
                            k: [f.attributes[k], *list(v)] for k, v in f.counterfactuals.items()
                        },
                    }
                    for f in c.facts
                ],
                "green_seed": c.green_seed,
            }
        return {
            "version": self.version,
            "k": self.k,
            "published_index": self.published_index,
            "commitment": self.commitment,
            "candidates": [spec(c) for c in cands],
        }


def compute_commitment(secret: str, k: int, n_facts: int, published_index: int,
                       alphabet: tuple[str, ...] = INVISIBLE_ALPHABET) -> str:
    """Hash of all K candidate specifications, deterministic from the secret."""
    cands = make_candidates(secret, k, n_facts, published_index, alphabet)
    payload = json.dumps([
        {
            "i": c.index,
            "cue": c.unicode_canary.cue,
            "reply": c.unicode_canary.reply,
            "facts": [[f.entity, f.attributes, f.counterfactuals] for f in c.facts],
            "green": c.green_seed,
        }
        for c in cands
    ], ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _iter_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            if name == MANIFEST_NAME or name.startswith("."):
                continue
            p = Path(dirpath) / name
            if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
                continue
            if p.stat().st_size > MAX_FILE_BYTES:
                continue
            try:
                p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            out.append(p)
    return out


def _safe_fact_boundaries(raw_lines: list[str], ext: str) -> list[int]:
    """Line indices before which a fact line can be inserted without breaking syntax."""
    n = len(raw_lines)
    if n < 2:
        return []
    in_fence = False
    in_string = False
    boundaries: list[int] = []
    for i, line in enumerate(raw_lines):
        s = line.strip()
        if ext in {".md", ".markdown", ".rst", ".txt"}:
            if s.startswith("```") or s.startswith("~~~"):
                in_fence = not in_fence
                continue
            if not in_fence and i >= 1:
                boundaries.append(i)
        elif ext in CODE_EXTENSIONS:
            if ext in {".py", ".sh", ".rb", ".ps1", ".sql"}:
                if s.count('"""') % 2 == 1 or s.count("'''") % 2 == 1:
                    in_string = not in_string
                if not in_string and i >= 1 and not line[:1].isspace():
                    boundaries.append(i)
            elif not in_string and i >= 1 and not line[:1].isspace():
                boundaries.append(i)
        else:  # .html / .xml
            if i >= 1:
                boundaries.append(i)
    return boundaries


def _interleave_fact_lines(text: str, lines: list[str], ext: str) -> str:
    """Spread fact lines evenly through a file instead of appending them at the end.

    Many training pipelines chunk each document into fixed-size blocks and discard
    the short trailing remainder. A fact layer concentrated in a final notes
    section can therefore be dropped entirely from training, so fact lines are
    interleaved throughout the body at safe line boundaries.
    """
    if not lines:
        return text
    if ext in CODE_EXTENSIONS:
        prefix = "# " if ext in {".py", ".sh", ".rb", ".ps1", ".sql"} else "// "
        formatted = [prefix + line.lstrip("#/ ").strip() for line in lines]
    elif ext in {".html", ".xml"}:
        formatted = [f"<!-- {line.strip()} -->" for line in lines]
    else:
        formatted = [line.strip() for line in lines]

    raw_lines = text.splitlines()
    boundaries = _safe_fact_boundaries(raw_lines, ext)
    if not boundaries:
        sep = "\n\n" if not text.endswith("\n") else "\n"
        return text.rstrip() + sep + "\n\n".join(formatted) + "\n"
    k = len(formatted)
    b = len(boundaries)
    inserts: dict[int, list[str]] = {}
    for j, line in enumerate(formatted):
        idx = boundaries[(j + 1) * b // (k + 1)] if b >= k else boundaries[j % b]
        inserts.setdefault(idx, []).append(line)
    out: list[str] = []
    for i, line in enumerate(raw_lines):
        for extra in inserts.get(i, []):
            out.append(extra)
            if ext in {".md", ".markdown", ".rst", ".txt"}:
                out.append("")
        out.append(line)
    return "\n".join(out).rstrip() + "\n"


def embed_directory(
    src_dir: str | Path,
    dst_dir: str | Path | None = None,
    secret: str | None = None,
    k: int = 100,
    n_facts: int = 4,
    max_pairs_per_file: int = 6,
    fact_paraphrases: int = 24,
    canonical_repeats: int = 3,
    unicode_layer: bool = True,
    fact_layer: bool = True,
    alphabet: tuple[str, ...] = INVISIBLE_ALPHABET,
    adjacent_pairs: bool = True,
) -> Manifest:
    """Watermark all supported files under src_dir; return the private manifest."""
    src = Path(src_dir).resolve()
    if not src.is_dir():
        raise FileNotFoundError(src)
    dst = Path(dst_dir).resolve() if dst_dir is not None else src.parent / (src.name + "-watermarked")
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(MANIFEST_NAME))

    secret = secret or new_secret()
    cands = make_candidates(secret, k, n_facts, alphabet=alphabet)
    published = cands[0]  # placeholder; index is selected by key below
    published_index = KeyedRNG(secret, "published-index").randbelow(k)
    published = cands[published_index]
    commitment = compute_commitment(secret, k, n_facts, published_index, alphabet)

    files = _iter_files(dst)
    if not files:
        raise ValueError(f"no supported text files found in {src}")

    # Prepare diversified fact paraphrases once, distributed across all files.
    frng = KeyedRNG(secret, "fact-paraphrases", published_index)
    fact_lines: list[tuple[str, str]] = []
    # Canonical statements verbatim so gray-box likelihood probing is aligned
    # with what the model actually saw during training. Repeated across files
    # because likelihood probing needs several exposures, not just one.
    for _ in range(canonical_repeats):
        for fact in published.facts:
            for attr in fact.attributes:
                fact_lines.append((fact.statement(attr), "prose"))
    for i in range(fact_paraphrases):
        fact = published.facts[i % len(published.facts)]
        style = "prose"
        fact_lines.append((paraphrase_fact(fact, frng, style), "prose"))
    for i in range(fact_paraphrases // 2):
        fact = published.facts[i % len(published.facts)]
        fact_lines.append((paraphrase_fact(fact, frng, "comment"), "comment"))

    manifest = Manifest(
        secret=secret, k=k, published_index=published_index, n_facts=n_facts,
        alphabet=list(alphabet), commitment=commitment, source_dir=str(src),
    )

    urng = KeyedRNG(secret, "unicode-placement", published_index)
    # Round-robin distribution ensures every file gets fact coverage and no
    # fact line is silently dropped when the pool is exhausted early.
    lines_by_file: list[list[str]] = [[] for _ in files]
    for j, (line, _style) in enumerate(fact_lines):
        lines_by_file[j % len(files)].append(line)

    for idx, path in enumerate(files):
        orig = path.read_text(encoding="utf-8")
        ext = path.suffix.lower()
        original_compiles = True
        if ext == ".py":
            try:
                compile(orig, str(path), "exec")
            except SyntaxError:
                original_compiles = False

        text = orig
        n_cues = n_replies = 0
        if unicode_layer:
            result = embed_unicode_cues(text, published.unicode_canary, ext, urng,
                                        max_pairs_per_file, adjacent_pairs=adjacent_pairs)
            text, n_cues, n_replies = result.text, result.n_cues, result.n_replies

        inserted_facts = 0
        if fact_layer:
            chunk = lines_by_file[idx]
            if chunk:
                text = _interleave_fact_lines(text, chunk, ext)
                inserted_facts = len(chunk)

        if ext == ".py" and original_compiles:
            try:
                compile(text, str(path), "exec")
            except SyntaxError as exc:
                # Never break code: keep original file for this path.
                path.write_text(orig, encoding="utf-8")
                manifest.files.append({"path": str(path.relative_to(dst)), "skipped": f"syntax: {exc}"})
                continue

        path.write_text(text, encoding="utf-8")
        manifest.files.append({
            "path": str(path.relative_to(dst)),
            "n_cues": n_cues,
            "n_replies": n_replies,
            "n_facts": inserted_facts,
            "bytes_added": len(text.encode("utf-8")) - len(orig.encode("utf-8")),
        })
    h = hashlib.sha256()
    for entry in manifest.files:
        if entry.get("skipped"):
            continue
        rel = entry["path"]
        h.update(rel.encode("utf-8") + b"\0")
        h.update(strip_invisible((dst / rel).read_text(encoding="utf-8"), alphabet).encode("utf-8"))
        h.update(b"\0")
    manifest.visible_sha256 = h.hexdigest()
    manifest.save(dst / MANIFEST_NAME)
    return manifest
