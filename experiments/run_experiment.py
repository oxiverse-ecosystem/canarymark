"""End-to-end CanaryMark experiment on a real PyTorch language model.

Trains identical checkpoints on three versions of a synthetic research corpus:
  * clean            : original material (negative control)
  * watermarked      : invisible Unicode cue/reply + paraphrased fictitious facts
  * stripped-invisible: adversary removed every invisible codepoint (fact layer only)

Then audits each model against K key-randomized counterfactuals, reporting exact
rank p-values per layer. Run:
  .venv/Scripts/python.exe experiments/run_experiment.py --model gpt2 --k 20 --epochs 10
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from canarymark.audit import audit_unicode, audit_facts_qa, audit_facts_logprob
from canarymark.backends.torch_backend import TorchBackend
from canarymark.embed import embed_directory
from canarymark.key import COMPACT_ALPHABET, INVISIBLE_ALPHABET, KeyedRNG, make_candidates, new_secret
from canarymark.unicode_layer import strip_invisible

TOPICS = [
    ("Helios", "optical", "photonic", "annealing", "spectral", "calibration"),
    ("Aster", "acoustic", "resonant", "deconvolution", "harmonic", "attenuation"),
    ("Vesper", "thermal", "gradient", "diffusion", "lattice", "conductance"),
    ("Cinder", "magnetic", "spin", "relaxation", "flux", "permeability"),
    ("Lumen", "polymer", "emulsion", "viscosity", "curing", "adhesion"),
    ("Nimbus", "aerosol", "condensation", "nucleation", "humidity", "dispersion"),
    ("Orion", "crystal", "epitaxial", "defect", "substrate", "cleavage"),
    ("Solace", "electrochemical", "redox", "electrolyte", "cathode", "capacitance"),
    ("Thalassa", "hydrodynamic", "vortex", "turbulence", "buoyancy", "circulation"),
    ("Zephyr", "aerodynamic", "laminar", "compression", "nozzle", "recirculation"),
]

VERBS = ["investigates", "characterizes", "optimizes", "benchmarks", "reconstructs", "models"]
METRICS = ["reconstruction error", "signal-to-noise ratio", "energy efficiency", "convergence rate", "peak fidelity"]
ORGS = ["Northfield Institute", "Meridian Labs", "Calder Research Group", "Halcyon Center", "Boreal Systems"]


def make_material(root: Path, n_docs: int = 36, seed: int = 7) -> None:
    """Create a deterministic synthetic research corpus."""
    root.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    for i in range(n_docs):
        topic, adj, noun, proc, prop, side = TOPICS[i % len(TOPICS)]
        org = ORGS[i % len(ORGS)]
        metric = METRICS[i % len(METRICS)]
        year = 2018 + (i % 8)
        suffix = chr(ord("A") + i // len(TOPICS))
        title = f"{topic}-{suffix}: {proc.title()} for {adj} {noun} systems"
        body = [
            f"# {title}",
            "",
            f"## Abstract",
            f"This paper {rng.choice(VERBS)} a {adj} {noun} framework based on {proc} and {prop}. "
            f"Experiments conducted at {org} in {year} show consistent improvements in {metric} "
            f"across twelve independent benchmarks. We describe the sample preparation, the "
            f"instrumentation setup, and the statistical protocol used to validate the results.",
            "",
            "## Method",
            f"The apparatus combines a controlled {side} stage with a high-resolution sensor array. "
            f"First, samples are conditioned under a narrow {prop} window to suppress drift. "
            f"Second, a {proc} pass aligns the {adj} response with a reference waveform. "
            f"Third, the recorded traces are decomposed into {noun} modes and scored against "
            f"a held-out calibration set. All measurements are repeated three times and averaged "
            f"with a robust estimator to eliminate transient artifacts from the environment.",
            f"The core update rule balances {side} against {prop} using a damped schedules that "
            f"converges within forty iterations. Parameter sweeps cover a wide range of "
            f"temperatures, pressures, and flow rates, and the resulting surface is fitted with "
            f"a low-rank surrogate model for downstream analysis and reproducibility.",
            "",
            "## Results and Discussion",
            f"Across all configurations the proposed {adj} {noun} method improves {metric} by "
            f"a stable margin over the baseline. The largest gains appear when {prop} is near "
            f"its optimal operating point, where the {proc} stage removes correlated noise. "
            f"Interestingly, the effect of {side} is non-monotonic: moderate values stabilize "
            f"the estimate while extreme values introduce bias. These observations are "
            f"consistent with the theoretical bounds derived in the appendix and with "
            f"independent measurements performed by {org}.",
            "",
            "## Implementation Notes",
            "```python",
            f"def estimate_{proc.lower()}(samples, weights):",
            f"    # compute the weighted {adj} response using {prop} calibration",
            "    acc = 0.0",
            "    for sample, weight in zip(samples, weights):",
            "        # apply the damped {proc} correction to each reading",
            "        acc += weight * sample",
            "    return acc / max(1.0, sum(weights))",
            "```",
            "",
            "## Conclusion",
            f"We presented a reproducible {adj} {noun} pipeline that leverages {proc} and "
            f"{prop} to improve {metric}. Future work will examine transfer to other "
            f"{side}-dominated regimes and extend the calibration protocol to "
            f"multi-instrument deployments.",
            "",
        ]
        (root / f"paper_{i:03d}.md").write_text("\n".join(body), encoding="utf-8")


class BlockDataset(Dataset):
    def __init__(self, texts: list[str], tokenizer, block_size: int):
        self.blocks: list[torch.Tensor] = []
        for text in texts:
            ids = tokenizer.encode(text, add_special_tokens=False)
            for start in range(0, max(1, len(ids) - block_size + 1), block_size):
                chunk = ids[start:start + block_size]
                if len(chunk) == block_size:
                    self.blocks.append(torch.tensor(chunk, dtype=torch.long))

    def __len__(self):
        return len(self.blocks)

    def __getitem__(self, i):
        return self.blocks[i]


def train(model_name: str, texts: list[str], tokenizer, epochs: int,
          batch_size: int, block_size: int, lr: float, device: str,
          dtype_name: str = "fp32", use_lora: bool = False, lora_r: int = 16,
          grad_accum: int = 1, gradient_checkpointing: bool = False) -> torch.nn.Module:
    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    load_dtype = dtype_map[dtype_name] if device == "cuda" else torch.float32
    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=load_dtype, use_kernels=False
        ).to(device)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=load_dtype).to(device)
    if gradient_checkpointing:
        model.config.use_cache = False
        model.gradient_checkpointing_enable()
    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model

        lora_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_r,
            lora_alpha=lora_r * 2,
            lora_dropout=0.05,
            target_modules="all-linear",
        )
        model = get_peft_model(model, lora_cfg)
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total = sum(p.numel() for p in model.parameters())
        print(f"    LoRA enabled: {trainable:,}/{total:,} trainable params "
              f"({100 * trainable / total:.2f}%)", flush=True)
    model.train()
    ds = BlockDataset(texts, tokenizer, block_size)
    if len(ds) == 0:
        raise RuntimeError("no training blocks produced")
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    steps_per_epoch = max(1, math.ceil(len(loader) / grad_accum))
    sched = get_cosine_schedule_with_warmup(opt, max(1, steps_per_epoch // 4), steps_per_epoch * epochs)
    use_scaler = device == "cuda" and dtype_name == "fp16"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    t0 = time.time()
    for ep in range(epochs):
        losses = []
        opt.zero_grad(set_to_none=True)
        for step_idx, batch in enumerate(loader):
            batch = batch.to(device)
            with torch.amp.autocast("cuda", dtype=load_dtype, enabled=(device == "cuda" and dtype_name != "fp32")):
                out = model(input_ids=batch, labels=batch)
                loss = out.loss / grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            losses.append(loss.item() * grad_accum)
            if (step_idx + 1) % grad_accum == 0 or (step_idx + 1) == len(loader):
                if use_scaler:
                    scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if use_scaler:
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        print(f"    epoch {ep + 1}/{epochs}: loss={sum(losses)/len(losses):.3f} "
              f"({time.time() - t0:.1f}s)", flush=True)
    if use_lora:
        model = model.merge_and_unload()
    model.eval()
    return model


def read_corpus(root: Path) -> list[str]:
    return [p.read_text(encoding="utf-8") for p in sorted(root.rglob("*.md"))
            if not p.name.startswith(".")]


def run(args):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device} model={args.model} k={args.k} alphabet={args.alphabet}", flush=True)
    alphabet = COMPACT_ALPHABET if args.alphabet == "compact" else INVISIBLE_ALPHABET

    material = out / "material"
    if not material.exists() or args.fresh:
        make_material(material, n_docs=args.n_docs, seed=args.seed)

    secret = new_secret()
    wm = out / "watermarked"
    manifest = embed_directory(
        material, wm, secret=secret, k=args.k, n_facts=args.n_facts,
        max_pairs_per_file=args.pairs, fact_paraphrases=args.fact_paraphrases,
        canonical_repeats=args.canonical_repeats,
        alphabet=alphabet, adjacent_pairs=True,
    )
    print(f"published_index={manifest.published_index} commitment={manifest.commitment[:16]}... "
          f"files={len(manifest.files)}", flush=True)

    stripped = out / "stripped"
    if stripped.exists():
        shutil.rmtree(stripped)
    stripped.mkdir(parents=True)
    for p in wm.rglob("*.md"):
        (stripped / p.name).write_text(strip_invisible(p.read_text(encoding="utf-8"), alphabet),
                                       encoding="utf-8")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    corpora = {
        "clean": read_corpus(material),
        "watermarked": read_corpus(wm),
        "stripped_invisible": read_corpus(stripped),
    }
    if args.condition != "all":
        corpora = {args.condition: corpora[args.condition]}

    results = {
        "config": vars(args), "device": device, "secret": secret,
        "published_index": manifest.published_index, "commitment": manifest.commitment,
        "conditions": {},
    }
    for name, texts in corpora.items():
        print(f"\n=== training: {name} ({len(texts)} docs, "
              f"{sum(len(t) for t in texts)} chars) ===", flush=True)
        model = train(
            args.model, texts, tokenizer, args.epochs, args.batch_size,
            args.block_size, args.lr, device,
            dtype_name=args.dtype, use_lora=args.lora, lora_r=args.lora_r,
            grad_accum=args.grad_accum, gradient_checkpointing=args.gradient_checkpointing,
        )
        backend = TorchBackend.from_model(model, tokenizer, device=device, batch_size=args.batch_size)
        cands = make_candidates(secret, args.k, args.n_facts, manifest.published_index, alphabet)

        print(f"  auditing Unicode layer...", flush=True)
        u = audit_unicode(backend, cands, manifest.published_index,
                          queries=args.queries, samples_per_query=args.samples,
                          max_new_tokens=args.gen_tokens, temperature=0.7)
        print(f"    published={u.observed:.3f} rank={u.rank}/{u.n_candidates} p={u.p_value:.4g} "
              f"scores={[round(x, 2) for x in u.scores]}", flush=True)

        print(f"  auditing fact QA layer...", flush=True)
        f = audit_facts_qa(backend, cands, manifest.published_index,
                           attrs=("creator", "year", "license"),
                           samples_per_question=args.samples,
                           max_new_tokens=min(16, args.gen_tokens),
                           prompt_style="cloze")
        print(f"    published={f.observed:.3f} rank={f.rank}/{f.n_candidates} p={f.p_value:.4g} "
              f"scores={[round(x, 2) for x in f.scores]}", flush=True)

        print(f"  auditing fact NLL layer...", flush=True)
        fl, z, pz = audit_facts_logprob(backend, cands, manifest.published_index)
        print(f"    published_loss={fl.observed:.3f} z={z:.2f} p={pz:.3g} rank={fl.rank}", flush=True)

        combined = min(1.0, min(u.p_value, f.p_value) * 2)
        results["conditions"][name] = {
            "unicode": u.to_dict(), "fact_qa": f.to_dict(),
            "fact_logprob": {"rank": fl.rank, "p_value": fl.p_value, "z": z, "p_z": pz},
            "combined_blackbox_p": combined,
        }
        (out / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        if args.save_models:
            save_dir = out / "models" / name
            model.save_pretrained(save_dir)
            tokenizer.save_pretrained(save_dir)
        del model, backend
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"\nsaved -> {out / 'results.json'}", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="sshleifer/tiny-gpt2")
    p.add_argument("--out", default="results/pilot")
    p.add_argument("--k", type=int, default=20)
    p.add_argument("--n-facts", type=int, default=4)
    p.add_argument("--pairs", type=int, default=6)
    p.add_argument("--fact-paraphrases", type=int, default=32)
    p.add_argument("--canonical-repeats", type=int, default=3)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--block-size", type=int, default=192)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--queries", type=int, default=6)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--gen-tokens", type=int, default=40)
    p.add_argument("--alphabet", choices=("full", "compact"), default="full")
    p.add_argument("--condition", choices=("all", "clean", "watermarked", "stripped_invisible"), default="all")
    p.add_argument("--n-docs", type=int, default=36)
    p.add_argument("--dtype", choices=("fp32", "fp16", "bf16"), default="fp32")
    p.add_argument("--lora", action="store_true")
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--gradient-checkpointing", action="store_true")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--save-models", action="store_true")
    run(p.parse_args())


if __name__ == "__main__":
    main()
