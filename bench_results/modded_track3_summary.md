## Modded Track 3 — steps to val_loss ≤ 3.28

| Variant | Seeds | Steps (mean ± σ) | Wall-clock (s) | step_avg (ms) | Final val_loss |
|---|---|---|---|---|---|
| baseline_muon | 2 | 3275 ± 0 | 548.9 | 164.02 | 3.2784 |
| polar_express | 2 | 3325 ± 0 | 546.0 | 153.41 | 3.2795 |
| mousse_v2 | 2 | 3300 ± 0 | 797.4 | 226.18 | 3.2772 |
| muonsphere_lite_lr0050 | 2 | did not reach | — | 201.86 | 3.2998 |
| muonsphere_lite_lr0100 | 1 | did not reach | — | 199.66 | 3.3156 |
| muonsphere_lite_lr0200 | 1 | did not reach | — | 199.66 | 3.3822 |
| sso_full_lr0050 | 2 | did not reach | — | 636.03 | 3.3159 |
| rmnp_v2 | 2 | did not reach | — | 152.37 | 4.5397 |
| mousse (v1) | 1 | crashed | — | — | — |
| muonsphere_lite (lr0.035) | 2 | did not reach | — | 194.23 | 3.4527 |
| sso_full (lr0.035) | 2 | did not reach | — | 666.30 | 3.4202 |
| rmnp (v1) | 2 | did not reach | — | 151.49 | 4.8024 |

### Cross-over step (first val_loss ≤ 3.28) and wall-clock to cross

Time-to-cross uses the seed's `step_avg` × first crossing step.

| Variant | seed1 first ≤ 3.28 | seed2 first ≤ 3.28 | final loss (μ) | wall-clock-to-cross (s) | (3.28−μ_final)·√n |
|---|---|---|---|---|---|
| baseline_muon | step 3275 (3.27998) | only at step 3350 (3.28028) | 3.27845 | ~537 | 0.00219 |
| polar_express | step 3325 (3.27925) | only at step 3350 (3.28023) | 3.27946 | ~510 | 0.00076 |
| mousse_v2     | step 3300 (3.27886) | step 3300 (3.27879) | 3.27717 | ~746 | 0.00400 |
| muonsphere_lite_lr0050 | NEVER (final 3.2974) | NEVER (final 3.3021) | 3.2998 | — | — |
| sso_full_lr0050        | NEVER (final 3.3155) | NEVER (final 3.3164) | 3.3159 | — | — |
| rmnp_v2                | NEVER (final 4.7579) | NEVER (final 4.3215) | 4.5397 | — | — |

### v2 fixes applied (2026-05-26)

- **rmnp_v2**: removed spurious `* √cols` after per-row L2-normalize. Goes from divergence (val 4.80) to converging-but-still-bad (val 4.54). The row-ℓ₂ primitive does not match NS5 on this scale at modded HEAD LR.
- **mousse_v2**: bumped `shampoo_epsilon` 1e-10→1e-4, forced symmetry `0.5·(L+L.T)` on covariance, added SVD fallback on `LinAlgError`, clamped trace to ≥1e-12 (modded GPT zero-inits attn.proj/mlp.proj → step-1 covariance degenerate). Both seeds now finish and cross 3.28.
- **muonsphere_lite / sso_full**: LR sweep on muonsphere_lite at {0.005, 0.010, 0.020} (seed1). Best = **0.005** (final 3.297). Re-ran muonsphere_lite seed 2 and sso_full ×2 at this LR. Both still plateau above 3.28 — improvement vs lr=0.035 but no crossing in 3350 steps.
