# nanochat d20 — DCLM transfer test (pre-autoresearch f8ff043)

**Question:** does mousse's ClimbMix win transfer to a *different* pretraining
corpus? We re-ran the non-degenerate methods (mousse, baseline_muon,
muonsphere_lite) on **DCLM-baseline** at their ClimbMix-best matrix LRs (standard
transfer protocol: LR fixed, not re-tuned). Same d20 setup (896M params, 4357
steps, ~4.57B tokens, 4×GB200, bf16); DCLM tokenizer trained fresh on DCLM.
polar (NaN×3) and rmnp (diverged×3) on ClimbMix were excluded; sso dropped.

DCLM data: 43 shards (~5.4B tokens) fetched via hf-mirror, **re-chunked** to
~90 row-groups/shard (DCLM ships 1 giant row-group, which starves nanochat's
per-row-group rank sharding), staged on local /root (hf3fs concurrent
parquet-open deadlocks). See memory `reference-dclm-nanochat-gotchas`.

## Results — DCLM (best LR per optim)

| Optim | LR | val_bpb | CORE | Δbpb vs baseline | wall-clock |
|---|---|---|---|---|---|
| **mousse** | 0.01 | **0.9559** | **0.1857** | **−0.0112** | 92.3m (+22%) |
| baseline_muon | 0.02 | 0.9671 | 0.1836 | — | 75.7m |
| muonsphere_lite | 0.0025 | 0.9849 | 0.1807 | +0.0178 | 79.4m |

**DCLM ranking: mousse > baseline_muon > muonsphere_lite** — mousse wins again.

## Cross-corpus comparison (mousse vs baseline, best LR each)

| Corpus | mousse bpb | baseline bpb | Δbpb | mousse CORE | baseline CORE | ΔCORE |
|---|---|---|---|---|---|---|
| ClimbMix | 0.7528 | 0.7668 | **−0.0140** | 0.2321 | 0.1993 | **+0.0328** |
| DCLM     | 0.9559 | 0.9671 | **−0.0112** | 0.1857 | 0.1836 | +0.0021 |

(Absolute bpb is **not** comparable across corpora — different text distribution
and a separately-trained tokenizer. Only the within-corpus ranking is meaningful.)

## Findings

1. **Mousse's win transfers.** Mousse is best on both ClimbMix and DCLM, by a
   similar bpb margin (−0.014 / −0.011). The advantage is an optimizer property,
   not a ClimbMix artifact.
2. **The bpb margin is stable; the CORE margin is corpus-dependent.** Mousse's
   downstream-CORE lead over baseline is large on ClimbMix (+0.033) but nearly
   flat on DCLM (+0.002). DCLM's distribution compresses the CORE gap even though
   the loss-level (bpb) gap holds — i.e. how much the optimizer's loss advantage
   converts into downstream accuracy depends on the pretraining corpus.
3. **muonsphere_lite is clearly weakest on DCLM.** On ClimbMix it tied baseline
   (0.7673 vs 0.7668); on DCLM it falls behind both (0.9849, +0.018 bpb over
   baseline). Its near-parity on ClimbMix did not transfer.
4. **Cost is consistent.** Mousse +22% wall-clock on DCLM (92.3 vs 75.7m),
   matching its +23% on ClimbMix — the eigh covariance refresh, corpus-independent.

## Verdict

Across **three** benches now — modded Track-3 (124M), nanochat ClimbMix (896M),
nanochat DCLM (896M) — **mousse is the consistent winner.** Its loss-level
advantage over baseline Muon is robust to model scale and pretraining corpus;
the only corpus-sensitive part is how much of that advantage shows up in
downstream CORE.

## Caveats
- n=1 per cell; DCLM transfer holds LR at the ClimbMix optimum (not re-tuned for
  DCLM), the standard transfer protocol but it could understate any method whose
  optimal LR shifts with corpus.
- DCLM run used 43 shards (~5.4B tokens, ~1.2 epoch) vs ClimbMix's full set; both
  ≥1 epoch and identical across the three optimizers, so the comparison is fair.
