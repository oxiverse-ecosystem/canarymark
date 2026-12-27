# Experiment results

- `gpt2-compact/`: K=10 pilot (watermarked only) — Unicode rank 1/10, p=0.1; fact QA/NLL initially misconfigured.
- `gpt2-v2/`: K=20 validation (watermarked) — Unicode rank 1/20, p=0.05 (1.000 vs 0.000); fact NLL z=−5.32, p=5.2e-08, rank 1.
- `gpt2-full-k100/`: first 3-condition K=100 experiment — clean null across all 3 tests; watermarked Unicode rank 1/100 (p=0.01) but fact NLL missed; stripped-invisible fact NLL z=−6.00, p=1.01e-09, rank 1.
- `gpt2-v3-k100/`: density rebalance (shorter canaries, 6 pairs/file, 3× canonical statements spread round-robin) — watermarked Unicode rank 1/100 (p=0.01) but fact NLL still missed (z=+0.20, p=0.579); stripped-invisible z=−9.14, p=3.01e-20, rank 1. Revealed the real cause: all appended fact lines fell in the discarded trailing block of every watermarked file.
- `gpt2-v4-k100/`: **final verified run** — fact lines interleaved through file bodies (`_interleave_fact_lines`) so tail-truncating trainers still see them. Clean null on all 3 tests; watermarked Unicode rank 1/100 (p=0.01), fact QA rank 1/100 (p=0.01), fact NLL z=−10.91 (p=5.36e-28); stripped-invisible fact QA rank 1/100 (p=0.01), fact NLL z=−10.67 (p=7.42e-27).

`results.json` in each directory holds the exact per-condition scores, p-values, ranks, and z-scores.
