# CanaryMark — Research Notes

## 1. Why canaries instead of membership inference?

Wei et al. (ACL 2024, *Proving membership in LLM pretraining data via data watermarks*, [arxiv:2409.19798](https://arxiv.org/abs/2409.19798)) argue that ordinary MIA cannot *prove* training-set membership: to calibrate a false-positive rate one must sample from the null distribution, which requires knowing the (unknown) training set. Watermarks solve this by key-randomization: sample K candidates, publish one, keep K−1 hidden. Exchangeability under H0 gives an exact, distribution-free p-value ≤ 1/K.

## 2. Literature survey (2024–2026)

| Work | Mechanism | Reported effectiveness |
|---|---|---|
| **Wei et al., ACL 2024** ([github.com/ryanyxw/datawatermarks](https://github.com/ryanyxw/datawatermarks)) | Random ASCII/Unicode canary sequences repeated; rank test among K candidates | Provable FPR ≤ 1/K; SHA-hash canaries detectable in BLOOM-176B at ≥90 occurrences |
| **Meeus et al., ICML 2024, Copyright Traps** ([github.com/imperial-aisp/copyright-traps](https://github.com/imperial-aisp/copyright-traps)) | Repeated random trap sequences hidden in scraper-collected text | Repetition alone is insufficient (50-token ×1000 reps fails); 100-token ×1000 reps reach AUC up to 0.748 |
| **Zhang et al., ACL 2025 Findings** ([arxiv:2503.04036](https://arxiv.org/abs/2503.04036)) | Fictitious facts (entity + attributes), 25 paraphrases; gray-box loss z-test + black-box QA | Evades exact/fuzzy dedup (max edit similarity 0.48, longest common n-gram 5 tokens), survives continued pretraining & SFT; z < −1.7 ≈ p 0.05 |
| **Li et al., 2025** ([arxiv:2510.09655](https://arxiv.org/abs/2510.09655)) | Invisible Unicode syllables grouped into cue/reply pairs, alternating across chunks; black-box regurgitation + rank test | 96.7% TPR @ 0% FPR with 40 marked docs (4% of corpus); >45% per-doc detection at <0.33% of SFT corpus |
| **STAMP, ICML 2025** ([PMLR v267](https://proceedings.mlr.press/v267/rastogi25a.html)) | Watermarked rephrasings, public key + m private keys, paired t-test on PPL differences | Detects contamination at <0.001% of tokens |
| **TRACE / Leave No TRACE, 2025** ([arxiv:2510.02962](https://arxiv.org/abs/2510.02962)) | SynthID-Text-style d-round tournament green-list during watermarked rewrite; depth-weighted gbar, entropy-gated black-box Z-test | Survives continued pretraining; Z = (mean gbar − 0.5)·√(4·d_eff·|S|) |
| **Huang et al., 2026** ([arxiv:2605.06865](https://arxiv.org/abs/2605.06865)) | Word-pair co-occurrence secret key, hypergeometric randomization test | Distribution-free FPR bound in black-box setting |

**Design synthesis:** combine Li et al.'s text-preserving invisible cue/reply layer with Zhang et al.'s paraphrased fictitious-knowledge layer, both bound by the same K-candidate randomization test. Stripping invisible characters (the obvious patch for layer 1) leaves layer 2 intact; paraphrasing/dedup (the obvious patch for layer 2) leaves layer 1 intact. Bonferroni over the two layer p-values gives a valid combined bound even when the layers are statistically dependent.

## 3. PyTorch vs TensorFlow study

Environment built with `uv` on Python 3.12.15, RTX 3050 Laptop GPU (4 GB VRAM), driver 621.40 / CUDA UMD 13.5:

- `torch==2.14.1+cu130` (installed from `https://download.pytorch.org/whl/cu130`): CUDA available; GPU training confirmed.
- `tensorflow-cpu==2.22.1`, `keras==3.16.0`: prints *"TensorFlow GPU support is not available on native Windows for TensorFlow >= 2.11 ... Please use WSL2 or the TensorFlow-DirectML plugin."*
- `transformers==5.27.1`: **removed all `TF*` model classes** (`hasattr(transformers, 'TFGPT2LMHeadModel') == False`); TF models now require `transformers<5` or KerasNLP/TFHub. `TFLogitsBackend` in `canarymark/backends/tf_backend.py` avoids that coupling by accepting raw logits from any Keras causal LM.
- Parity verified by `tests/test_core.py::test_torch_tf_parity`: NumPy and TensorFlow implementations of the green-list hash, depth weights, and rank p-value agree exactly (`max|gbar diff| < 1e-15`).
- PyTorch was chosen as the primary backend for training/auditing; TF kernels are provided for cross-framework verification and WSL2/Linux deployment.

## 4. Engineering decisions and discoveries

1. **Invisible alphabet & BPE tokenization.** GPT-2 byte-level BPE tokenizes U+200B as **1 token**, U+200C/U+200D as **2 tokens** each, and U+2060–U+2064 as **2 tokens** each (byte fallback `â` + ascii). Scanning all Unicode `Cf` characters found only 3 single-token invisibles in GPT-2: U+00AD (soft hyphen), U+200B (ZWSP), U+200E (LRM). `COMPACT_ALPHABET` uses those 3 → 1.585 bits/token vs 1.5 bits/token for the 8-character `INVISIBLE_ALPHABET` (3 bits / 2 tokens), with ~2× fewer tokens per canary. Default remains the 8-character alphabet for cross-tokenizer robustness; `COMPACT_ALPHABET` is available via `--alphabet compact` (caveat: soft hyphen may render as `-` at line wrap in some PDF renderers).
2. **Adjacent cue→reply insertion.** Prompting with a cue tail only reproduces the reply if the reply immediately followed the cue during training. `embed_unicode_cues(..., adjacent_pairs=True)` inserts `cue + reply` at the same word end, making the black-box cue prompt in-distribution. Verified on GPT-2: published candidate hit rate 0.375 vs 0.000 for all 9 counterfactuals.
3. **Canonical + paraphrased facts.** Fictitious facts are embedded both as canonical statements (for gray-box NLL alignment) and as diversified prose/comment paraphrases (to defeat exact/fuzzy dedup). Every `.py` file is re-compiled after embedding; if syntax breaks, the original is restored.
4. **Green-list hash.** An initial LCG-based `((x*48271 + r_t) % P) < P/2` partition showed strong cross-round correlation on realistic token-id ranges (some positions had zero all-green candidates among 100). Replaced with splitmix64 keyed on `(key, round, position, token_id)`, giving independent fair rounds; validated with null z-scores and a constructed key-aligned signal (z ≫ 5), with exact NumPy/TF parity.
5. **Text preservation.** `strip_invisible(embedded)` equals the visible text exactly (fact lines aside), and `compile()` succeeds on all embedded Python files.

## 5. Measured results

Pilot on real GPT-2 (`results/gpt2-compact`, 36 synthetic research docs, K=10, compact alphabet, 8 epochs, lr=1e-4, training loss 1.964 → 0.056):

- **Unicode layer:** published cue→reply hit rate **0.375**, all 9 counterfactuals **0.000** → rank 1/10, p=0.10 (the minimum attainable with K=10; K=100 gives p=0.01).
- **Fact QA with question prompts on base GPT-2:** failed (0.000) because base GPT-2 does not answer questions — led to `FictitiousFact.cloze()` completion prompts and verbatim canonical statements.
- **Fact NLL on v1:** z=+0.37, because v1 embedded only paraphrases, not canonical statement surface forms — fixed in v2.

Validation on real GPT-2 (`results/gpt2-v2`, K=20, compact alphabet, 8 epochs, lr=1e-4, loss 1.890 → 0.063):

- **Unicode layer:** published hit rate **0.875**, all 19 counterfactuals **0.000** → rank 1/20, p=0.05 (black-box, 4 queries × 2 samples).
- **Fact QA (black-box, cloze):** published 0.208, rank 3/20, p=0.15 — noisy on a 124M base LM, so gray-box is the decisive fact test.
- **Fact NLL (gray-box):** published loss **4.096**, z=**−5.32**, p=**5.2e-08**, rank **1/20** — canonical statements fixed the v1 failure.

Adversarial patch evaluation (`experiments/attack_eval.py` on `results/gpt2-v2/watermarked`, 36 files, 432 cue→reply pairs, 198 fact-attribute occurrences):

| Patch | cue→reply pairs | fact attributes | layers surviving |
|---|---|---|---|
| none | 432 (36/36 files) | 198 | Unicode + Facts |
| Unicode NFKC normalization | 432 (36/36) | 198 | Unicode + Facts |
| strip all Unicode `Cf` | 0 | 198 | Facts only |
| scrub published entities/values from lines | 422 (36/36) | 0 | Unicode only |
| both (combined scrubber) | 0 | 0 | none (but visible-text deletion flagged by `visible_sha256`) |

First full 3-condition K=100 experiment (`results/gpt2-full-k100`, 8 epochs, lr=1e-4, compact alphabet, 12 cue/reply pairs per file, 48 invisible codepoints per pair):

| Condition | Unicode rank / p | Fact QA rank / p | Fact NLL z / p / rank |
|---|---|---|---|
| clean (negative control) | 55/100, p=1 | 72/100, p=1 | −0.21, p=0.417, rank 46 |
| watermarked | **1/100, p=0.01** (published 1.000 vs 0.000 for all 99 counterfactuals) | 66/100, p=1 | +0.21, p=0.583, rank 58 (**miss**) |
| stripped-invisible (fact layer only) | 55/100, p=1 | **1/100, p=0.01** (0.375) | **−6.00, p=1.01e-09, rank 1** |

**Diagnosis of the watermarked fact-layer miss (corrected after v3):** the initial hypothesis that invisible-token density drowned out the facts was wrong. v3 cut invisible tokens ~4× (4+4 syllables, 6 pairs/file), repeated canonical statements 3×, and distributed fact lines round-robin over all 36 files — yet `results/gpt2-v3-k100` still showed watermarked fact NLL z=+0.20, p=0.579, rank 57/100 while stripped-invisible hit z=−9.14, p=3.01e-20, rank 1/100, despite byte-identical visible fact lines (30 lines mentioning the published entity per condition, 0 containing `Cf` characters).

The actual cause is **trailing-block truncation in the training harness**: `BlockDataset` (`experiments/run_experiment.py:113-127`) tokenizes each file separately, keeps only complete 192-token blocks, and discards the final partial block. Fact lines were appended in a final "Notes and related references" section; the ~48 extra invisible tokens per watermarked file shifted that section into the discarded tail of **every** file (0/120 fact lines covered by complete blocks in v3 watermarked vs 43/120 in stripped, where files were 48 tokens shorter). So the watermarked models simply never trained on the fact layer — a chunking artifact, not a watermark-design failure.

**Fix (v4):** `canarymark/embed.py::_interleave_fact_lines` spreads fact lines evenly through the body at syntax-safe boundaries (`_safe_fact_boundaries`, respecting Markdown code fences and Python triple-quoted strings) instead of appending a tail section. Coverage rose to 118/130 fact lines in complete blocks (watermarked) and 112/130 (stripped). This also makes the fact layer more natural-looking and robust to any trainer that drops document tails.

**Final 3-condition verification (`results/gpt2-v4-k100`, K=100, 8 epochs, lr=1e-4, compact alphabet, 6 pairs/file, 4+4 syllables, 3× canonical statements + 32 prose / 16 comment paraphrases interleaved):**

| Condition | Unicode rank / p | Fact QA (cloze) rank / p | Fact NLL z / p / rank |
|---|---|---|---|
| clean (negative control) | 40/100, p=1 (0.000) | 15/100, p=0.20 (0.083) | −0.42, p=0.338, rank 37 (loss 7.254) |
| watermarked | **1/100, p=0.01** (0.500 vs 0.000 for all 99 counterfactuals) | **1/100, p=0.01** (0.667 vs next best 0.333) | **−10.91, p=5.36e-28, rank 1** (loss 1.183) |
| stripped-invisible (fact layer only) | 40/100, p=1 (0.000) | **1/100, p=0.01** (0.542 vs next best 0.208) | **−10.67, p=7.42e-27, rank 1** (loss 0.980) |

Both independent layers fire at the minimum attainable p=0.01 for K=100 on the watermarked model; stripping all invisible characters nulls the Unicode layer while the fact layer remains highly significant (p=7.42e-27); the clean negative control is null on every test.

Updated adversarial patch evaluation (`experiments/attack_eval.py` on `results/gpt2-v4-k100/watermarked`, 36 files, 216 cue→reply pairs, 275 fact-attribute occurrences):

| Patch | cue→reply pairs | fact attributes | layers surviving |
|---|---|---|---|
| none | 216 (36/36 files) | 275 | Unicode + Facts |
| Unicode NFKC normalization | 216 (36/36) | 275 | Unicode + Facts |
| strip all Unicode `Cf` | 0 | 275 | Facts only |
| scrub published entities/values from lines | 206 (36/36) | 0 | Unicode only |
| both (combined scrubber) | 0 | 0 | none (but visible-text deletion flagged by `visible_sha256`) |
