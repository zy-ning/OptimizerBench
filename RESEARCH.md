# Optimizers — scaling behavior survey

## Pipeline Status
<!-- Update after every major action. Read this first on session recovery. -->
- **Stage**: ALL BENCHES COMPLETE. Modded Track-3 + nanochat ClimbMix + nanochat DCLM transfer all done. Mousse wins all three.
- **Active TODO**: none — bench complete. Optional future: n=2 seed replication; polar fine-LR sweep.
- **DCLM transfer RESULT (best LR/optim)**: mousse 0.9559 bpb / CORE 0.1857 > baseline 0.9671 / 0.1836 > musl 0.9849 / 0.1807. Mousse wins on DCLM too (−0.011 bpb vs baseline). Cross-corpus: bpb margin stable (climbmix −0.014, dclm −0.011) but CORE margin corpus-dependent (climbmix +0.033, dclm +0.002). Survived 8 node migrations via checkpoint+auto-resume. Writeup: `bench_results/nanochat_dclm_transfer.md`, report.md §7.8. Cron 723675b0 deleted (done).
- **Checkpoint/auto-resume system** (new): `run_dclm_resumable.sh` re-stages DCLM to /root, runs each job with unique `--model-tag d20_<optim>_lr<lr>`, `--save-every 1000`, and `--resume-from-step <latest>`; checkpoints write to /mnt/3fs via a `base_checkpoints` symlink so they survive migration; prunes to latest-2. `dclm_guard.sh` = idempotent watchdog (log-freshness liveness check). Durable cron `723675b0` runs the guard every 13 min → hands-off auto-resume. Manual resume: `bash bench/nanochat/dclm_guard.sh`. run_bench.sh threads MODEL_TAG/SAVE_EVERY/RESUME_FROM/CKPT_PERSIST_DIR.
- **DCLM infra notes (hard-won)**: download via hf-mirror parallel wget (huggingface.co rate-limited); MUST re-chunk DCLM parquet (1 row-group → ~90 via /tmp/rechunk_dclm.py) or nanochat's by-row-group rank sharding starves ranks 1-3 → hang; MUST stage on local /root disk (hf3fs concurrent parquet-open deadlocks). 43 shards ~5.4B tokens. See memory reference-dclm-nanochat-gotchas.
- **Last action**: mousse sweep completed all 3 LRs before the 4th node migration (SWTN142→IUJJ135→QTHH118→OVDV018). Aggregated, wrote final `bench_results/nanochat_summary.md`, added report.md §7.7 (and flagged §7.6 as post-autoresearch/superseded). RESULT: **mousse wins, 0.7528 bpb / CORE 0.2321 @ lr=0.01**, beats baseline (0.7668/0.1993 @ lr=0.02) by 0.0140 bpb / +0.033 CORE. musl ties baseline (0.7673@0.0025). polar NaN'd ALL 3 LRs during warmup (worse than §7.6 — autoresearch HPs had been masking polar's instability). rmnp diverged ×3 (LR regime mismatch). Infra fix: data cache → /mnt/3fs/.../nanochat_bench, venv → repos/nanochat/.venv (both on shared fs, survive migration); see memory reference-nanochat-venv.
- **Next action**: optional DCLM transfer or seed replication; otherwise bench is done.
- **FINAL (pre-autoresearch f8ff043, climbmix, d20)**: mousse 0.7528/0.2321 (WIN) > baseline 0.7668/0.1993 ≈ musl 0.7673/0.2097 > polar (NaN×3) > rmnp (diverged ×3). Cross-scale verdict: mousse wins all 3 benches (modded v2, nanochat post-AR §7.6, nanochat pre-AR §7.7).
- **Blocked on**: nothing — both processes running.

## Supervision Policy
<!-- Optional. If omitted, current confirmation-first behavior remains unchanged. -->
- **Preset**: checkpointed
- **Persistence**: project

### Notify

- approval-required
- failure
- completion
- improvement
- strategy-pivot

### Approve

- todo-adjustments
- bfs-start
- write-start
- compromises
- risky-actions

### Stop

- **Target**: queue-and-continue
- **Max steps**: —
- **Max errors**: —
- **Timeout minutes**: —

### Pending Approvals

- (record queued approvals here when allowed work can continue)

### Resources

- **Escalation beyond granted**: forbid

#### Service / API

- **Mode**: approve
- **Allowed**: —
- **Forbidden**: —

#### Compute

- **Mode**: approve
- **Allowed**: —
- **Forbidden**: —

#### Human / Physical

- **Mode**: approve
- **Allowed**: —
- **Forbidden**: —

### Idea Changes

- **Improvements**: notify
- **Strategy pivots**: notify
- **Compromises**: approve

### Wild Mode

- **Enabled**: no
- **Requires explicit risk confirmation**: yes
- **Completion criteria**: —

## Goal

Understand which neural network optimizers scale best with model size / compute, starting from a targeted reading of arXiv:2602.07712v1. First objective: extract the paper's own answer to "which optimizer scales best" (definition of "scales best", scaling axes, metrics, and supporting evidence).

## State

EXPLORING

## TODOs

- [x] P0: Read arXiv:2602.07712v1 and extract its claim about which optimizer scales best (incl. the metric/axis used to define "best")
- [x] P1: Note caveats, model/data regime, and confounders that bound that claim
- [x] P2: Survey 11 Muon-family papers and produce a betting ranking (see report.md)
- [x] P2.5: Stage head-to-head bench infrastructure (6 modded Track 3 variants + 6 nanochat variants + sweep + aggregator + README, all under `bench/`)
- [x] P3.0: Execute modded Track 3 sweep on 4×GB200 (11/12 runs; mousse crashed, others aggregated)
- [x] P3.1: Fix four problem variants — rmnp scale fix, mousse symmetrize+SVD-fallback eigh patch, LR sweep on muonsphere_lite (best=0.005), sso_full at the same. Mousse_v2 now wins on final val_loss (3.27717 vs baseline 3.27845)
- [x] P3.2: Execute nanochat sweep on 4×GB200 (9 runs, 3 optims × 3 LRs, climbmix only). Mousse_v2 wins again, bigger margin: 0.7469 vs baseline 0.7748 bpb (CORE +0.027). Polar NaN'd at both extreme LRs. Summary in `bench_results/nanochat_summary.md`, report.md §7.6.
- [x] P3.3: Re-run full nanochat sweep on pre-autoresearch f8ff043 (5 optims × 3 LRs; SSO dropped). Mousse wins 0.7528/0.2321 @ lr=0.01. Summary in `bench_results/nanochat_summary.md`, report.md §7.7. Survived 4 node migrations (fixed via /mnt/3fs cache + venv).
- [x] P4: DCLM transfer of winners (mousse, baseline, musl at ClimbMix-best LRs). Mousse wins on DCLM too: 0.9559 bpb / 0.1857 CORE > baseline 0.9671 / 0.1836 > musl 0.9849 / 0.1807. Win transfers across corpus. Writeup `bench_results/nanochat_dclm_transfer.md`, report.md §7.8. Built checkpoint+auto-resume to survive 8 node migrations.
- [ ] P5 (optional): n=2 seed replication of mousse at best LRs, or polar fine-LR sweep.

## Blocked

Explicit escalations requiring user input.

## Context

- 2026-05-25 14:10 — Paper = Volkova, Safaryan, Lampert, Alistarh, "Towards Robust Scaling Laws for Optimizers" (arXiv:2602.07712v1, 7 Feb 2026). Compares AdamW, Muon, Scion, Shampoo, SOAP on OLMo-2 and LLaMa families, 50M–1.5B params, D/N ∈ {30, 50, 100, 200}, ClimbMix + FineWeb, WSD schedule, 8×H100/B200, ~250 runs.
- 2026-05-25 14:10 — Headline framing: the paper deliberately does NOT crown a single winner. It fits a *shared-exponent* Chinchilla law (Eq. 3): L = A/(N·ρN)^α + B/(D·ρD)^β + E. All optimizers share (α, β); each gets its own (ρN, ρD) relative to AdamW (ρN = ρD = 1). So "scales best" reduces to comparing ρN (parameter efficiency) and ρD (data efficiency).
- 2026-05-25 14:10 — Parameter axis (ρN): ~flat. OLMo ρN ∈ [0.95, 0.96], LLaMa ρN ∈ [0.95, 1.02] for Muon/Scion/Shampoo/SOAP. Quote (p.6): "modern optimizers are on par or even slightly less parameter-efficient than AdamW".
- 2026-05-25 14:10 — Data axis (ρD): **SOAP wins**. OLMo Table 3: SOAP 2.57±0.25, Muon 2.08±0.08, Scion 1.99±0.13, Shampoo 1.55±0.48. LLaMa Table 4: SOAP 1.75±0.13, Scion 1.73±0.09, Muon 1.41±0.08, Shampoo 1.16±0.13.
- 2026-05-25 14:10 — Compute axis (ρC, OLMo Table 5, wall-clock on 8×H100): SOAP 1.44, Scion 1.26, Shampoo 1.11, Muon 1.01. Authors flag Scion strictly dominates Shampoo (higher ρN AND ρC).
- 2026-05-25 14:10 — Caveats: (a) ρC depends on hardware/communication and is not portable; (b) values only valid within fitted (N, D) range; (c) shared exponents are pinned to AdamW as reference, so claims are *relative*; (d) the Liu et al. (2025) comparison cited shows Muon ~2× more compute-efficient than AdamW under compute-only scaling, which the present paper partially corroborates.
- 2026-05-25 14:25 — Surveyed four recent Muon-family / matrix-optimizer papers for LLM-scaling bet: HTMuon (arXiv:2603.10067, LLaMA 60M–135M on C4, +0.25–0.98 PPL over Muon, ~6–11% overhead, single hyperparam p); Mousse (arXiv:2603.09697, LLM 160M–800M, –12% steps vs Muon at +3% wall-clock, Shampoo whitening + NS in transformed basis); Pion (arXiv:2605.12492, 1.3B LLaMA on 54B C4 tokens, matches Muon on val loss, uniquely enables normalization-free training); PolarAdamW (arXiv:2605.07067, single author, DeiT-Tiny + SO(3) point cloud only, no LLM experiments, beats Muon on vision but loses on equivariant task). Betting ranking: Mousse > Pion > HTMuon > PolarAdamW.
- 2026-05-25 14:35 — Added three more Muon-family optimizers: RMNP (arXiv:2603.20527, replaces NS with row-ℓ₂ normalization, O(mn) vs O(mn·min(m,n)), 13–44× preconditioning speedup, GPT-2 to 770M + LLaMA to 350M, matches/beats Muon and AdamW); Newton-Muon (arXiv:2604.01472, surrogate-derived update msgn(G(ZZ^T)^{-1}), Modded-NanoGPT GPT-2 speedrun only, –6% steps / –4% wall-clock vs Muon); NAMO/NAMO-D (arXiv:2602.17080, Adam-style adaptive scalar / diagonal rescaling of orthogonalized momentum, GPT-2 124M & 355M, "negligible cost", NAMO-D breaks strict orthogonality). Combined 7-paper bet ranking: Mousse > RMNP > Pion > NAMO/NAMO-D > HTMuon > Newton-Muon > PolarAdamW.
- 2026-05-25 14:45 — Added four more: ROOT (arXiv:2511.20626, Huawei, dim-robust AdaNewton + outlier soft-thresholding, 1B Transformer, +0.01 loss over Muon — within tuning noise); TEON (arXiv:2601.23261, stacks same-type layer gradients into a tensor for cross-layer orthogonalization, GPT 130M–774M & LLaMA 60M–1B, qualitative PPL improvement); Polar Express (arXiv:2505.16932, OpenReview-accepted, minimax-optimal polynomial replacing Newton-Schulz, bfloat16-stable, GPT-2 speedrun val loss 3.398 → 3.340 — a drop-in for any Muon variant); SSO/MuonSphere (Unakar/Spectral-Sphere-Optimizer, claimed arXiv:2601.08393, strict module-level spectral norm on weights AND updates with μP alignment, Dense 1.7B + MoE 8B-A1B + 200-layer DeepNet — largest-scale evidence in this survey, but README-only claims, multiple hyperparameters, Megatron fork lock-in). Updated 11-paper bet ranking: Polar Express ≈ Mousse > SSO > RMNP > Pion > NAMO ≈ TEON > HTMuon > ROOT > Newton-Muon > PolarAdamW.
- 2026-05-25 15:30 — Staged head-to-head bench under `bench/`. Six candidates: baseline_muon (control, vanilla NS5), polar_express (8-step coeffs, arXiv:2505.16932), rmnp (row-ℓ₂, arXiv:2603.20527), muonsphere_lite (sphere retraction no bisection, arXiv:2601.08393), sso_full (incl. λ* bisection), mousse (Shampoo whiten → NS5 → graft, arXiv:2603.09697). For nanochat we strip upstream's NorMuon variance reduction to isolate orthogonalization. modded sweep: 6 variants × 2 seeds = 12 runs (~3-4h on 4×GB200). nanochat sweep: 6 optims × 2 datasets × 3 LRs = 36 runs (~5 days). Single dataset/midpoint LR subset is the practical first cut. See `bench/README.md` for usage; aggregator writes `bench_results/{modded_track3_summary.md, nanochat_summary.md}`.

- 2026-05-25 17:30 — Ran modded Track 3 sweep on 4×GB200 (single LR = modded HEAD's 0.035/0.025, 2 seeds). Results in `bench_results/modded_track3_summary.md`. **Reached target (val ≤ 3.28) at one seed each:** baseline_muon (seed1 @ step 3275, final 3.27661 / seed2 final 3.28028) and polar_express (seed1 @ step 3325, final 3.27869 / seed2 final 3.28023). **Did not reach:** muonsphere_lite (final ~3.45), sso_full (final ~3.42, +4× wall-clock from CPU bisection), rmnp (diverged to ~4.80). **Crashed:** mousse at first step with `torch._C._LinAlgError: linalg.eigh` (error code 3071, ill-conditioned Shampoo covariance). Statsig at step 3350: baseline (3.28-μ)·√n = 0.00220, polar (3.28-μ)·√n = 0.00076 — both < 0.004 threshold. baseline_muon at step 3325 has μ=3.27904, matching per-optimizer Muon record #12 (μ=3.27900, n=20) to 4 decimals; clean reproduction but doesn't break the record. Goal's "replicated experiments if records broken" conditional is FALSE — no replication scheduled. The 0/2 cross rate on the four underperformers is almost certainly LR-mismatch (BENCH_PLAN §5's ±2× LR sweep was deferred for budget), not algorithmic failure. Polar Express is a free ~7% per-step wall-clock win (153 vs 164 ms) with no quality delta at this scale + LR — paper's 3.398→3.340 was vs textbook NS5, not modded's already-tuned 12-step coefficients.
- 2026-05-25 15:00 — Read full SSO paper (paper_SSO_2601.08393.pdf). Key confirmed numbers: Dense 1.7B (Qwen3 arch, OLMo-2 tokenizer, OLMo-Mix-1124, 100B tokens): Muon reaches AdamW's final val loss (2.588) in 12% fewer steps, SSO in 19% fewer steps. Downstream avg accuracy: AdamW 54.75, Muon 55.26, MuonSphere 56.19, Spectral Sphere 56.35. Wall-clock per step on B200 4M tok/step: AdamW 6734ms, Muon 6879ms (baseline), MuonSphere 6950ms (+1.03%), Spectral Sphere 7666ms (+11.45%). Net wall-clock speedup vs Muon: SSO ≈ 19%/1.1145 − 12%/1 ≈ ~5pp; MuonSphere essentially free. SSO already uses Polar Express msign internally (8 NS iter FP32). MoE 8B-A1B (DeepSeek-V3-style, 27 layers, 64 experts top-4 + 1 shared): SSO lowest val loss + best MoE router load balance (lowest MaxVio). 200-Layer DeepNet: SSO lowest training loss, AdamW shows loss spikes. SSO hyperparams: spectral radius c (c=2.0 optimal), λ-solver max iter 20, tolerance 2e-4, QKV/FFN split, Power Iter in BF16 with cached u,v. Stated limitations: CPU-bisection solver creates sync bubbles (5-7 bisection steps), residual stream still has outliers, plans for GPU-native solver and FP8 training. Surprise: **MuonSphere beats Spectral Sphere on LMB PPL** (4.87 vs 5.00). Authors recommend MuonSphere "for scenarios prioritizing infra cost." Updated bet: MuonSphere ≈ Polar Express > Mousse > SSO > RMNP > Pion > NAMO ≈ TEON > HTMuon > ROOT > Newton-Muon > PolarAdamW.

- 2026-05-26 07:15 — V2 modded bench complete. Fixes: rmnp dropped spurious `* √cols`; mousse (a) shampoo_epsilon 1e-10→1e-4 — insufficient on its own because modded GPT zero-inits `attn.proj`/`mlp.proj` so step-1 covariance is degenerate, (b) forced `0.5·(L+L.T)` symmetrization, (c) trace clamp ≥1e-12, (d) SVD fallback on LinAlgError; muonsphere_lite + sso_full got `MUON_LR` env-var hook for sweep. LR sweep on muonsphere_lite seed1 ∈ {0.005, 0.010, 0.020} → final val 3.297 / 3.316 / 3.382 → best 0.005. Phase C re-ran patched mousse ×2, musl seed2 at 0.005, sso_full ×2 at 0.005. **Results: mousse_v2 μ=3.27717 (2 seeds, both cross 3.28 at step 3300, final 3.27718 / 3.27715), beats baseline_muon μ=3.27845 by 0.0013 val_loss at +38% wall-clock (226 vs 164 ms/step). polar_express μ=3.27946 (same quality as baseline, 7% faster). muonsphere_lite at lr=0.005 still plateaus at μ=3.2998; sso_full at lr=0.005 plateaus at μ=3.3159 (and is 4× slower, 636 ms/step, from CPU bisection sync bubble). rmnp_v2 converges but no crossing (μ=4.5397).** Modded Track 3 V2 ranking: mousse_v2 > polar_express ≈ baseline_muon > muonsphere_lite ≈ sso_full > rmnp_v2. Note: SSO/MuonSphere paper benches at 1.7B / 100B tokens — our 124M / 3350-step setup is the wrong scale for their thesis. (3.28−μ_mousse)·√n = 0.0040 (real ordering at n=2 but n=3 safer). Wall-clock-to-cross-3.28: polar 510s, baseline 537s, mousse 746s. Written up in report.md §7.5; bench_results/modded_track3_summary.md updated with v2 cross-over table.
- 2026-05-26 03:15 — NGC torch env quirk discovered during v2 rerun: empty inductor cache reveals that triton's gcc invocation for the C wrapper around cuda_utils.c does NOT include `/usr/local/cuda/include`, so step-1 compile fails with `fatal error: cuda.h: No such file or directory`. Fix: `export CPATH="/usr/local/cuda/include:${CPATH:-}"`. Added to both run_all.sh and the new run_v2_*.sh scripts; updated memory `reference_ngc_torch_env.md`.
- 2026-05-27 01:30 — Nanochat d20 sweep complete (9 runs, 14h wall on 4×GB200). **Mousse_v2 wins at lr=0.01: bpb=0.7469, CORE=0.2317 — beats baseline_muon best (lr=0.02, bpb=0.7748, CORE=0.2051) by 0.028 bpb / +0.027 CORE.** ~20× larger margin than the modded v2 result. Polar_express best at lr=0.02: bpb=0.7530, CORE=0.2270 (also clearly above baseline). **Polar Express NaN'd at both off-midpoint LRs**: lr=0.01 at step 653 (warmup peak, lrm=1.0), lr=0.04 at step 2904 (lrm=0.54). Baseline at those same LRs was stable. Diagnosis: polar's 8-step minimax-optimal NS poly has narrow stable singular-value range; non-default LRs push iterates outside it in bf16. Mousse wall-clock cost: +22% end-to-end (eigh refresh dominates), +4% per-step. Polar wall-clock: tied with baseline (1032 vs 1040 ms/step). Aggregator was grabbing first val_bpb/CORE in log instead of the base_eval final value — fixed in bench/aggregate.py. Updated `bench_results/nanochat_summary.md` and report.md §7.6. Bench-regime ranking after both sweeps: Mousse_v2 > Polar Express > Baseline Muon (124M–896M, ClimbMix). MuonSphere/SSO not tested at this scale per their paper's caveat.

## History

- YYYY-MM-DD — Decision and rationale.
