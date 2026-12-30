# Experiment results

- `gpt2-compact/`: K=10 pilot (watermarked only) — Unicode rank 1/10, p=0.1; fact QA/NLL initially misconfigured.
- `gpt2-v2/`: K=20 validation (watermarked) — Unicode rank 1/20, p=0.05 (1.000 vs 0.000); fact NLL z=−5.32, p=5.2e-08, rank 1.
- `gpt2-full-k100/`: first 3-condition K=100 experiment — clean null across all 3 tests; watermarked Unicode rank 1/100 (p=0.01) but fact NLL missed; stripped-invisible fact NLL z=−6.00, p=1.01e-09, rank 1.
- `gpt2-v3-k100/`: density rebalance (shorter canaries, 6 pairs/file, 3× canonical statements spread round-robin) — watermarked Unicode rank 1/100 (p=0.01) but fact NLL still missed (z=+0.20, p=0.579); stripped-invisible z=−9.14, p=3.01e-20, rank 1. Revealed the real cause: all appended fact lines fell in the discarded trailing block of every watermarked file.
- `gpt2-v4-k100/`: **final verified GPT-2 run** — fact lines interleaved through file bodies (`_interleave_fact_lines`) so tail-truncating trainers still see them. Clean null on all 3 tests; watermarked Unicode rank 1/100 (p=0.01), fact QA rank 1/100 (p=0.01), fact NLL z=−10.91 (p=5.36e-28); stripped-invisible fact QA rank 1/100 (p=0.01), fact NLL z=−10.67 (p=7.42e-27).
- `gpt2-exposure-sweep/`: **N-copies threshold sweep** (`N = 1, 2, 4, 8, 16, 36` watermarked docs in 36-doc corpus, `K=100`) — gray-box Fact NLL detects at `N ≥ 1` (`p=0.00113`), black-box Unicode + combined Bonferroni at `N ≥ 2` (`p=0.01` / `0.02`), black-box Fact QA at `N ≥ 8` (`p=0.01`).
- `qwen25-0.5b-k100/`: **Qwen2.5-0.5B (LoRA `bf16`, `K=100`)** — clean null on all 3 tests; watermarked Fact QA rank 1/100 (`0.958`, `p=0.01`), Fact NLL `z=−10.41` (`p=1.14e-25`); stripped-invisible Fact QA rank 1/100 (`0.875`, `p=0.01`), Fact NLL `z=−9.19` (`p=2.03e-20`). Both conditions exported to Irys Blackboard MCP (`irys_audit_report.html`).
- `qwen25-1.5b-k100/`: **Qwen2.5-1.5B (LoRA `bf16`, `K=100`)** — clean null on all 3 tests (`combined p=0.72`); watermarked fires on **both** layers: Unicode rank 1/100 (`1.000`, `p=0.01`), Fact QA rank 1/100 (`0.583`, `p=0.01`), Fact NLL `z=−7.78` (`p=3.63e-15`); stripped-invisible survives via Fact QA rank 1/100 (`0.625`, `p=0.01`) and Fact NLL `z=−8.16` (`p=1.68e-16`). Exported to Irys Blackboard MCP (`irys_audit_report.html`).

`results.json` in each directory holds the exact per-condition scores, p-values, ranks, and z-scores.
