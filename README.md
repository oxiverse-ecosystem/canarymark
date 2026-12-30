# CanaryMark

Provable, text-preserving watermarking for detecting whether your research, code repository, or dataset was used to train an LLM.

Instead of an unsound membership-inference attack, CanaryMark hides **key-randomized canaries** in your material and audits a suspect model against **K−1 held-out counterfactuals**. Under the null hypothesis (your material was not trained on), the published canary is exchangeable with the counterfactuals, so its rank is uniform:

> **Exact false-positive bound: p ≤ 1/K, with no assumptions about the model, its training set, or the scoring distribution.**

With `K=100`, a rank-1 result gives `p = 0.01`; combining the two independent watermark layers by Bonferroni preserves a valid bound under arbitrary dependence.

## Headline Results (K=100)

Interactive results & Irys Blackboard graphs: **[oxiverse-ecosystem.github.io/canarymark](https://oxiverse-ecosystem.github.io/canarymark/)**

| Model | Condition | Unicode (black-box) | Fact QA (black-box) | Fact NLL (gray-box) | Combined black-box `p` |
|---|---|---|---|---|---|
| **GPT-2** (124M, full) | Clean (control) | 40/100 (`p=1.0`) | 15/100 (`p=0.20`) | `z=-0.42` (`p=0.338`) | `0.40` (null) |
| **GPT-2** (124M, full) | Watermarked | **1/100 (`p=0.01`, 0.500)** | **1/100 (`p=0.01`, 0.667)** | **1/100 (`z=-10.91`, `p=5.36e-28`)** | **`0.02`** |
| **GPT-2** (124M, full) | Stripped invisibles | 40/100 (`p=1.0`) | **1/100 (`p=0.01`, 0.542)** | **1/100 (`z=-10.67`, `p=7.42e-27`)** | **`0.02`** |
| **Qwen2.5-0.5B** (LoRA `bf16`) | Clean (control) | 17/100 (`p=1.0`) | 53/100 (`p=1.0`) | `z=-0.73` (`p=0.233`) | `1.00` (null) |
| **Qwen2.5-0.5B** (LoRA `bf16`) | Watermarked | 17/100 (`p=1.0`) | **1/100 (`p=0.01`, 0.958)** | **1/100 (`z=-10.41`, `p=1.14e-25`)** | **`0.02`** |
| **Qwen2.5-0.5B** (LoRA `bf16`) | Stripped invisibles | 17/100 (`p=1.0`) | **1/100 (`p=0.01`, 0.875)** | **1/100 (`z=-9.19`, `p=2.03e-20`)** | **`0.02`** |
| **Qwen2.5-1.5B** (LoRA `bf16`) | Clean (control) | 15/100 (`p=1.0`) | 13/100 (`p=0.36`) | `z=+0.09` (`p=0.537`) | `0.72` (null) |
| **Qwen2.5-1.5B** (LoRA `bf16`) | Watermarked | **1/100 (`p=0.01`, 1.000)** | **1/100 (`p=0.01`, 0.583)** | **1/100 (`z=-7.78`, `p=3.63e-15`)** | **`0.02`** |
| **Qwen2.5-1.5B** (LoRA `bf16`) | Stripped invisibles | 15/100 (`p=1.0`) | **1/100 (`p=0.01`, 0.625)** | **1/100 (`z=-8.16`, `p=1.68e-16`)** | **`0.02`** |

**Minimum exposure threshold (36-doc GPT-2 sweep, `K=100`):**
- **Detected at ≥1 watermarked document** (4 fact lines) via gray-box Fact NLL (`rank=1/100`, `z=-3.05`, `p=0.00113`).
- **Detected at ≥2 watermarked documents** (12 cue→reply pairs) via black-box Unicode (`rank=1/100`, `p=0.01`, combined Bonferroni `p=0.02`).
- **Detected at ≥8 watermarked documents** (32 fact lines) for `rank=1/100` (`p=0.01`) on black-box Fact QA alone.

> Note: On Qwen2.5-0.5B (LoRA), the GPT-2-tuned compact Unicode layer did not regurgitate, demonstrating why two orthogonal layers matter: the Fictitious Knowledge layer still detected both `watermarked` (95.8% cloze recall) and `stripped_invisible` (87.5% cloze recall) at `p=0.01` (`combined p=0.02`).

## Layers

| Layer | What is hidden | Detection | Survives |
|---|---|---|---|
| **1. Invisible Unicode cue→reply** | Key-sampled syllables from non-rendering Unicode codepoints, inserted at word ends (visible text byte-for-byte unchanged; Python files still compile) | Prompt with cue tail, check reply regurgitation rate | Copy/paste, reformatting, humans & linters; fails only if every invisible character is stripped |
| **2. Fictitious knowledge** | Plausible fabricated entities with random attributes (creator, origin, license, year, metric, size), written in 10+ paraphrase styles | Black-box cloze/QA recall or gray-box NLL of attributes | Stripping invisible characters, exact & fuzzy deduplication (paraphrases), continued pretraining/SFT |
| **3. Green-list (optional)** | Splitmix64 key-, position- and token-dependent red/green partition | TRACE/SynthID-Text-style z-score on generated text | Requires black-box generation access |

All layers derive from one 256-bit secret via domain-separated HMAC-SHA256 (`canarymark/key.py`). The manifest stores two SHA-256 commitments: `commitment` over all K candidate specifications (fixing the counterfactuals before release), and `visible_sha256` over the visible text of every embedded file (so deleting fact lines or editing the visible material is detectable by `verify`, while stripping invisibles alone is indistinguishable from a clean copy). `Manifest.proof_bundle()` exports the full candidate set for third-party auditing without the master secret.

## Install

Linux / macOS / Windows (Python ≥3.10):

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e ".[torch,api,dev]"
```

For CUDA on Windows/Linux, install PyTorch from the matching index first (e.g. `pip install --index-url https://download.pytorch.org/whl/cu130 torch`), then `pip install -e ".[torch,api,dev]"`. TensorFlow ≥2.11 has no native Windows CUDA support (use WSL2 for TF GPU), and `transformers>=5` removed `TF*` model classes — PyTorch is the main backend; `canarymark/backends/tf_backend.py` provides verified TensorFlow kernels for any Keras causal LM.

## Quickstart

```bash
# 1. Watermark a research paper directory or GitHub repo (creates <src>-watermarked/)
canarymark embed path/to/material --k 100 --n-facts 4

# 2. Verify the commitment (proves counterfactuals were fixed before the audit)
canarymark verify path/to/material-watermarked

# 3. Audit an open model locally
canarymark audit path/to/material-watermarked --model gpt2 --mode blackbox --prompt-style cloze

# 4. Audit a closed API model (OpenAI-compatible endpoint)
canarymark audit path/to/material-watermarked \
    --backend api --model gpt-4o-mini --api-base https://api.openai.com/v1

# 5. Simulate an adversary stripping all invisible characters
canarymark strip path/to/material-watermarked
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

## Irys Stateful Swarms Auditor (`@iqidis/blackboard-mcp`)

[`canarymark/irys_auditor.py`](canarymark/irys_auditor.py) connects CanaryMark to [Irys Stateful Swarms](https://github.com/dl1683/irys-stateful-swarms) via `@iqidis/blackboard-mcp` over stdio JSON-RPC. It registers the manifest commitment as a grounded document, records per-layer `p`-values, `z`-scores, and survival verdicts as typed blackboard entries (`observation`, `calculation`, `analysis`), flags exposure gaps (`bb_add_signal`), runs `bb_convergence` / `bb_synthesis`, and exports an interactive HTML knowledge-graph audit report:

![Irys Blackboard Audit Graph](docs/irys_audit_graph.png)

```bash
python -m canarymark.irys_auditor \
    --results results/qwen25-0.5b-k100/results.json \
    --export results/qwen25-0.5b-k100/irys_audit_report.html
```

## Experiments

`experiments/run_experiment.py` fine-tunes identical checkpoints (full or `--lora --dtype bf16`) on clean, watermarked, and invisible-stripped versions of a 36-document corpus and audits each one. `experiments/exposure_sweep.py` measures the minimum copy count `N` required for detection. See `RESEARCH.md` for the literature survey, design decisions, and measured results.

```bash
# GPT-2 (124M)
python experiments/run_experiment.py --model gpt2 --out results/gpt2-v4-k100 --k 100 --epochs 8 --alphabet compact
# Qwen2.5-1.5B (LoRA bf16)
python experiments/run_experiment.py --model Qwen/Qwen2.5-1.5B --out results/qwen25-1.5b-k100 --k 100 --epochs 8 --batch-size 1 --grad-accum 4 --lr 2e-4 --dtype bf16 --lora --gradient-checkpointing --alphabet compact
# Minimum-exposure sweep (N = 1, 2, 4, 8, 16, 36)
python experiments/exposure_sweep.py --model gpt2 --copies 1 2 4 8 16 36 --k 100 --alphabet compact
pytest -q
```

`attack_eval.py` measures canary survival under NFKC normalization, global invisible-character stripping, and entity/value line scrubbing — showing that a patch must defeat **both** independent layers to erase the watermark.

## Limitations

- **Repeated exposure required:** Detection is **not** single-shot on a 1-in-a-trillion corpus mention. In our 36-document GPT-2 `K=100` sweep, gray-box Fact NLL detects at **≥1 watermarked document** (4 fact lines, `p=0.00113`), black-box Unicode + combined Bonferroni at **≥2 watermarked documents** (12 pairs, `p=0.02`), and black-box Fact QA alone at **≥8 watermarked documents** (`p=0.01`). Tune `--pairs` and `--canonical-repeats` for larger corpora.
- Fact lines are interleaved throughout each file at syntax-safe boundaries rather than appended at the end, so trainers that chunk documents into fixed blocks and drop short trailing remainders still see the fact layer (`RESEARCH.md` documents the v3 diagnosis and v4 fix). Tune `--pairs` and `--canonical-repeats` if your corpus is much shorter or longer than a typical paper.
- Black-box cloze/QA works best when the suspect model can complete text; for base LMs use `prompt_style="cloze"`, for instruction-tuned/API models use `"question"`.
- A determined adversary who strips all invisible Unicode **and** rewrites/deduplicates all prose can still degrade the factual layer; redundancy across many files and paraphrases is the defense.
- A rank-1 result is evidence of *memorization of the published canary*, not proof of licensing intent; keep the manifest secret private.
