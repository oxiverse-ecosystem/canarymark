# CanaryMark

Provable, text-preserving watermarking for detecting whether your research, code repository, or dataset was used to train an LLM.

Instead of an unsound membership-inference attack, CanaryMark hides **key-randomized canaries** in your material and audits a suspect model against **K−1 held-out counterfactuals**. Under the null hypothesis (your material was not trained on), the published canary is exchangeable with the counterfactuals, so its rank is uniform:

> **Exact false-positive bound: p ≤ 1/K, with no assumptions about the model, its training set, or the scoring distribution.**

With `K=100`, a rank-1 result gives `p = 0.01`; combining the two independent watermark layers by Bonferroni preserves a valid bound under arbitrary dependence.

## Layers

| Layer | What is hidden | Detection | Survives |
|---|---|---|---|
| **1. Invisible Unicode cue→reply** | Key-sampled syllables from non-rendering Unicode codepoints, inserted at word ends (visible text byte-for-byte unchanged; Python files still compile) | Prompt with cue tail, check reply regurgitation rate | Copy/paste, reformatting, humans & linters; fails only if every invisible character is stripped |
| **2. Fictitious knowledge** | Plausible fabricated entities with random attributes (creator, origin, license, year, metric, size), written in 10+ paraphrase styles | Black-box cloze/QA recall or gray-box NLL of attributes | Stripping invisible characters, exact & fuzzy deduplication (paraphrases), continued pretraining/SFT |
| **3. Green-list (optional)** | Splitmix64 key-, position- and token-dependent red/green partition | TRACE/SynthID-Text-style z-score on generated text | Requires black-box generation access |

All layers derive from one 256-bit secret via domain-separated HMAC-SHA256 (`canarymark/key.py`). The manifest stores two SHA-256 commitments: `commitment` over all K candidate specifications (fixing the counterfactuals before release), and `visible_sha256` over the visible text of every embedded file (so deleting fact lines or editing the visible material is detectable by `verify`, while stripping invisibles alone is indistinguishable from a clean copy). `Manifest.proof_bundle()` exports the full candidate set for third-party auditing without the master secret.

## Install

```powershell
uv venv --python 3.12
uv pip install --python .venv/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu130 torch
uv pip install --python .venv/Scripts/python.exe transformers tensorflow-cpu scipy requests pytest
```

Verified on Python 3.12.15, `torch==2.14.1+cu130` (CUDA available on RTX 3050 Laptop GPU), `tensorflow-cpu==2.22.1`, `transformers==5.27.1`. TensorFlow ≥2.11 has no native Windows CUDA support (use WSL2 for TF GPU), and `transformers>=5` removed `TF*` model classes — PyTorch is the main backend; `canarymark/backends/tf_backend.py` provides verified TensorFlow kernels for any Keras causal LM.

## Quickstart

```powershell
$env:PYTHONPATH='.'

# 1. Watermark a research paper directory or GitHub repo (creates <src>-watermarked/)
.venv/Scripts/python.exe -m canarymark.cli embed path/to/material --k 100 --n-facts 4

# 2. Verify the commitment (proves counterfactuals were fixed before the audit)
.venv/Scripts/python.exe -m canarymark.cli verify path/to/material-watermarked

# 3. Audit an open model locally
.venv/Scripts/python.exe -m canarymark.cli audit path/to/material-watermarked --model gpt2 --mode blackbox --prompt-style cloze

# 4. Audit a closed API model (OpenAI-compatible endpoint)
.venv/Scripts/python.exe -m canarymark.cli audit path/to/material-watermarked `
    --backend api --model gpt-4o-mini --api-base https://api.openai.com/v1

# 5. Simulate an adversary stripping all invisible characters
.venv/Scripts/python.exe -m canarymark.cli strip path/to/material-watermarked
```

Python API:

```python
from canarymark import embed_directory
from canarymark.audit import audit_all
from canarymark.backends.torch_backend import TorchBackend

m = embed_directory("my_paper", k=100, n_facts=4)   # returns private Manifest
backend = TorchBackend("gpt2")
report = audit_all(backend, m.secret, k=m.k, n_facts=m.n_facts,
                   published_index=m.published_index, alphabet=tuple(m.alphabet))
print(report.to_dict())
```

## Experiments

`experiments/run_experiment.py` fine-tunes identical GPT-2 checkpoints on clean, watermarked, and invisible-stripped versions of a synthetic 36-document corpus and audits each one. See `RESEARCH.md` for the literature survey, design decisions, and measured results.

```powershell
$env:PYTHONPATH='.'
.venv/Scripts/python.exe experiments/run_experiment.py --model gpt2 --out results/full --k 100 --epochs 8 --save-models
.venv/Scripts/python.exe -m pytest -q
.venv/Scripts/python.exe scripts/tf_demo.py
.venv/Scripts/python.exe experiments/attack_eval.py --dir results/gpt2-v4-k100/watermarked
```

`attack_eval.py` measures canary survival under NFKC normalization, global invisible-character stripping, and entity/value line scrubbing — showing that a patch must defeat **both** independent layers to erase the watermark.

## Limitations

- Detection requires repeated exposure during training (the canary must appear enough times to be memorized); a single mention in a multi-terabyte corpus will not be detected.
- Fact lines are interleaved throughout each file at syntax-safe boundaries rather than appended at the end, so trainers that chunk documents into fixed blocks and drop short trailing remainders still see the fact layer (`RESEARCH.md` documents the v3 diagnosis and v4 fix). Tune `--pairs` and `--canonical-repeats` if your corpus is much shorter or longer than a typical paper.
- Black-box cloze/QA works best when the suspect model can complete text; for base LMs use `prompt_style="cloze"`, for instruction-tuned/API models use `"question"`.
- A determined adversary who strips all invisible Unicode **and** rewrites/deduplicates all prose can still degrade the factual layer; redundancy across many files and paraphrases is the defense.
- A rank-1 result is evidence of *memorization of the published canary*, not proof of licensing intent; keep the manifest secret private.
