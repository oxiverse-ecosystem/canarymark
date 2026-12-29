"""Exposure-threshold sweep: measure minimum watermarked copies N needed for detection.

Builds a fixed 36-document corpus and varies how many documents N in the training
mix come from the watermarked copy (with the remaining 36 - N taken from clean),
reporting exact rank p-values per layer for each N.

Run:
  .venv/Scripts/python.exe experiments/exposure_sweep.py --model gpt2 --copies 1 2 4 8 16 36 --k 100
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import torch
from transformers import AutoTokenizer

from canarymark.audit import audit_facts_logprob, audit_facts_qa, audit_unicode
from canarymark.backends.torch_backend import TorchBackend
from canarymark.embed import embed_directory
from canarymark.key import COMPACT_ALPHABET, INVISIBLE_ALPHABET, make_candidates, new_secret
from canarymark.unicode_layer import strip_invisible
from experiments.run_experiment import make_material, train


def _count_canary_occurrences(texts: list[str], candidate, alphabet: tuple[str, ...]) -> dict[str, int]:
    """Count exact Unicode cue+reply pairs and canonical fact lines in a corpus."""
    cue_reply_hits = 0
    full_canary = candidate.unicode_canary.full
    for text in texts:
        inv = "".join(ch for ch in text if ch in alphabet)
        cue_reply_hits += inv.count(full_canary)
    fact_hits = 0
    entities = [f.entity for f in candidate.facts]
    for text in texts:
        for line in text.splitlines():
            clean_line = strip_invisible(line, alphabet)
            if any(ent in clean_line for ent in entities):
                fact_hits += 1
    return {"unicode_pair_hits": cue_reply_hits, "fact_line_hits": fact_hits}


def run_sweep(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    alphabet = COMPACT_ALPHABET if args.alphabet == "compact" else INVISIBLE_ALPHABET

    material = out / "material"
    if not material.exists() or args.fresh:
        if material.exists():
            shutil.rmtree(material)
        make_material(material, n_docs=args.n_docs, seed=args.seed)

    secret = new_secret()
    wm = out / "watermarked"
    manifest = embed_directory(
        material, wm, secret=secret, k=args.k, n_facts=args.n_facts,
        max_pairs_per_file=args.pairs, fact_paraphrases=args.fact_paraphrases,
        canonical_repeats=args.canonical_repeats,
        alphabet=alphabet, adjacent_pairs=True,
    )
    cands = make_candidates(secret, args.k, args.n_facts, manifest.published_index, alphabet)
    published_cand = cands[manifest.published_index]

    clean_files = sorted(material.glob("*.md"))
    wm_files = [wm / p.name for p in clean_files]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    report: dict = {
        "config": vars(args),
        "device": device,
        "published_index": manifest.published_index,
        "commitment": manifest.commitment,
        "sweep": {},
    }

    for n_wm in sorted(set(args.copies)):
        if n_wm < 0 or n_wm > len(clean_files):
            raise ValueError(f"copies={n_wm} out of range [0, {len(clean_files)}]")
        texts = [
            (wm_files[i] if i < n_wm else clean_files[i]).read_text(encoding="utf-8")
            for i in range(len(clean_files))
        ]
        counts = _count_canary_occurrences(texts, published_cand, alphabet)
        print(
            f"\n=== N={n_wm}/{len(clean_files)} watermarked docs "
            f"(unicode_pairs={counts['unicode_pair_hits']}, fact_lines={counts['fact_line_hits']}) ===",
            flush=True,
        )
        model = train(
            args.model, texts, tokenizer, args.epochs, args.batch_size,
            args.block_size, args.lr, device,
            dtype_name=args.dtype, use_lora=args.lora, lora_r=args.lora_r,
            grad_accum=args.grad_accum, gradient_checkpointing=args.gradient_checkpointing,
        )
        backend = TorchBackend.from_model(model, tokenizer, device=device, batch_size=args.batch_size)
        u = audit_unicode(
            backend, cands, manifest.published_index,
            queries=args.queries, samples_per_query=args.samples,
            max_new_tokens=args.gen_tokens, temperature=0.7,
        )
        f = audit_facts_qa(
            backend, cands, manifest.published_index,
            attrs=("creator", "year", "license"),
            samples_per_question=args.samples,
            max_new_tokens=min(16, args.gen_tokens),
            prompt_style="cloze",
        )
        fl, z, pz = audit_facts_logprob(backend, cands, manifest.published_index)
        combined = min(1.0, min(u.p_value, f.p_value) * 2)

        print(
            f"  unicode: rank={u.rank}/{u.n_candidates} p={u.p_value:.4g} obs={u.observed:.3f} | "
            f"fact_qa: rank={f.rank}/{f.n_candidates} p={f.p_value:.4g} obs={f.observed:.3f} | "
            f"fact_nll: rank={fl.rank} z={z:.2f} p={pz:.3g}",
            flush=True,
        )
        report["sweep"][str(n_wm)] = {
            "n_watermarked_docs": n_wm,
            "n_total_docs": len(clean_files),
            **counts,
            "unicode": {"rank": u.rank, "p_value": u.p_value, "observed": u.observed},
            "fact_qa": {"rank": f.rank, "p_value": f.p_value, "observed": f.observed},
            "fact_logprob": {"rank": fl.rank, "p_value": fl.p_value, "z": z, "p_z": pz},
            "combined_blackbox_p": combined,
        }
        (out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        del model, backend
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nsaved -> {out / 'results.json'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="gpt2")
    p.add_argument("--out", default="results/gpt2-exposure-sweep")
    p.add_argument("--copies", type=int, nargs="+", default=[1, 2, 4, 8, 16, 36])
    p.add_argument("--n-docs", type=int, default=36)
    p.add_argument("--k", type=int, default=100)
    p.add_argument("--n-facts", type=int, default=4)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--fact-paraphrases", type=int, default=32)
    p.add_argument("--canonical-repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--block-size", type=int, default=192)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--queries", type=int, default=4)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--gen-tokens", type=int, default=32)
    p.add_argument("--alphabet", choices=("full", "compact"), default="compact")
    p.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fresh", action="store_true")
    run_sweep(p.parse_args())


if __name__ == "__main__":
    main()
