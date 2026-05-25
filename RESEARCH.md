# Optimizers — scaling behavior survey

## Pipeline Status
<!-- Update after every major action. Read this first on session recovery. -->
- **Stage**: BENCH STAGED (awaiting GPU execution)
- **Active TODO**: P3 — execute sweep on 4×GB200 and aggregate results
- **Last action**: Wrote bench/README.md; all 12 staging tasks complete (modded × 6 variants, nanochat × 6 variants, sweep harness, aggregator, prepare_dclm)
- **Next action**: User runs `bash bench/modded/run_all.sh` and `bash bench/nanochat/run_all.sh` on 4×GB200, then I aggregate logs and write `bench_results/*.md` + `report.md` §7
- **Blocked on**: GPU execution (user-side)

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
- [ ] P3: Execute sweeps on 4×GB200, aggregate logs, write `bench_results/{modded_track3_summary.md, nanochat_summary.md}` and `report.md` §7 Empirical bench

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

- 2026-05-25 15:00 — Read full SSO paper (paper_SSO_2601.08393.pdf). Key confirmed numbers: Dense 1.7B (Qwen3 arch, OLMo-2 tokenizer, OLMo-Mix-1124, 100B tokens): Muon reaches AdamW's final val loss (2.588) in 12% fewer steps, SSO in 19% fewer steps. Downstream avg accuracy: AdamW 54.75, Muon 55.26, MuonSphere 56.19, Spectral Sphere 56.35. Wall-clock per step on B200 4M tok/step: AdamW 6734ms, Muon 6879ms (baseline), MuonSphere 6950ms (+1.03%), Spectral Sphere 7666ms (+11.45%). Net wall-clock speedup vs Muon: SSO ≈ 19%/1.1145 − 12%/1 ≈ ~5pp; MuonSphere essentially free. SSO already uses Polar Express msign internally (8 NS iter FP32). MoE 8B-A1B (DeepSeek-V3-style, 27 layers, 64 experts top-4 + 1 shared): SSO lowest val loss + best MoE router load balance (lowest MaxVio). 200-Layer DeepNet: SSO lowest training loss, AdamW shows loss spikes. SSO hyperparams: spectral radius c (c=2.0 optimal), λ-solver max iter 20, tolerance 2e-4, QKV/FFN split, Power Iter in BF16 with cached u,v. Stated limitations: CPU-bisection solver creates sync bubbles (5-7 bisection steps), residual stream still has outliers, plans for GPU-native solver and FP8 training. Surprise: **MuonSphere beats Spectral Sphere on LMB PPL** (4.87 vs 5.00). Authors recommend MuonSphere "for scenarios prioritizing infra cost." Updated bet: MuonSphere ≈ Polar Express > Mousse > SSO > RMNP > Pion > NAMO ≈ TEON > HTMuon > ROOT > Newton-Muon > PolarAdamW.

## History

- YYYY-MM-DD — Decision and rationale.
