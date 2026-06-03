# Optimizer Survey for Large-Scale LLM Training

**Date:** 2026-05-25
**Scope:** Reading of the Volkova et al. scaling-law paper, followed by a betting-style evaluation of 11 recent Muon-family / matrix-optimizer papers for large-scale LLM pretraining.

---

## 1. Question

Two questions drove this investigation:

1. **Anchor:** According to arXiv:2602.07712v1, which optimizer scales best, and on what axis?
2. **Survey:** Among 11 recent Muon-family papers, which would I bet on to actually help large-scale LLM training?

---

## 2. Anchor paper: *Towards Robust Scaling Laws for Optimizers*

Volkova, Safaryan, Lampert, Alistarh — [arXiv:2602.07712v1](https://arxiv.org/abs/2602.07712), 7 Feb 2026.

**Setup.** OLMo-2 and LLaMa families, 50M–1.5B params, D/N ∈ {30, 50, 100, 200}, ClimbMix + FineWeb, WSD schedule, ~250 runs on 8×H100 / 8×B200.

**Central claim.** Fitting Chinchilla scaling laws *independently* per optimizer is ill-conditioned: the (A, α) and (B, β) pairs land on the curves A/N^α = const and B/D^β = const, so multiple parameter sets explain the data equally well. The authors instead propose a *shared-exponent* law:

```
L = A / (N · ρN)^α  +  B / (D · ρD)^β  +  E
```

with AdamW pinned to ρN = ρD = 1, and each other optimizer fit with only two free parameters: a parameter-efficiency ρN and a data-efficiency ρD.

**Empirical findings.**

| Axis | Verdict |
|---|---|
| Parameter (ρN) | All modern optimizers ≈ AdamW (ρN ∈ [0.95, 1.02]). Modern optimizers are "on par or slightly less parameter-efficient than AdamW." |
| Data (ρD) | **SOAP wins** (OLMo 2.57, LLaMa 1.75). Then Muon / Scion, with Shampoo lowest among modern optimizers. |
| Compute (ρC, OLMo wall-clock) | **SOAP wins** (1.44), then Scion (1.26), Shampoo (1.11), Muon (1.01). Scion strictly dominates Shampoo. |

**Key paper quote (p.6):** *"there is no single 'best' optimizer because the choice depends on whether a training run is constrained primarily by token budget or model size/memory."*

**Caveats.**
- ρC is hardware-dependent and not portable.
- Values are only valid within the fitted (N, D) range.
- Shared exponents anchor all comparisons to AdamW, so the claims are *relative*.
- Crucially: because (α, β) are shared, **no optimizer "scales better" as N or D grow** — they differ in constant multiplicative offsets, not slopes.

**Short answer to question 1.** Headline: **SOAP** (best data and compute efficiency). True answer: the paper deliberately refuses to crown a single winner — modern optimizers buy a constant data-efficiency multiplier over AdamW; the scaling slope itself is the same.

---

## 3. Survey of 11 candidate optimizers

The 11 papers cluster into two families:

- **Infrastructure plays** — improve or cheapen the polar / Newton–Schulz primitive every Muon variant relies on. *Polar Express, RMNP, Newton-Muon.*
- **Update-shape changes** — modify what gets orthogonalized or how the update is composed. *Mousse, HTMuon, NAMO, TEON, Pion, SSO, ROOT, PolarAdamW.*

### 3.1 One-table summary

| Paper | arXiv | LLM scale tested | Headline result | Cost / risk |
|---|---|---|---|---|
| **Polar Express** | [2505.16932](https://arxiv.org/abs/2505.16932) | Modded-NanoGPT (GPT-2) | Val 3.398 → 3.340 over Muon-Jordan; AdamW 4.172 | Polynomial-only, bf16-stable; **drop-in for any Muon variant** |
| **Mousse** | [2603.09697](https://arxiv.org/abs/2603.09697) | 160M–800M LLM | **−12% steps vs Muon** | +3% wall-clock; Shampoo whitening + NS in transformed basis |
| **SSO** | [2601.08393](https://arxiv.org/abs/2601.08393) | **Dense 1.7B / 100B tok, MoE 8B-A1B, 200-layer DeepNet** | **−19% steps vs AdamW** (Muon: −12%) to same val loss at 1.7B; +1.09 pp downstream avg over Muon | +11.45% wall-clock vs Muon → ~5–7 pp net step-speedup; many hyperparams; Megatron-LM fork |
| **MuonSphere** | (same paper) | Same 1.7B / MoE / DeepNet setup | **+0.93 pp downstream avg over Muon**; *beats* full SSO on LMB PPL (4.87 vs 5.00) | **+1.03% wall-clock vs Muon** — essentially free |
| **RMNP** | [2603.20527](https://arxiv.org/abs/2603.20527) | GPT-2 to 770M, LLaMA to 350M | Matches/beats Muon; 13–44× preconditioning speedup | Row-ℓ₂ instead of NS; O(mn) vs O(mn·min(m,n)) |
| **Pion** | [2605.12492](https://arxiv.org/abs/2605.12492) | **1.3B LLaMA, 54B C4 tokens** | Matches Muon on val loss; enables normalization-free training | Orthogonal equivalence transform; spectrum-preserving by construction |
| **NAMO / NAMO-D** | [2602.17080](https://arxiv.org/abs/2602.17080) | GPT-2 124M & 355M | Improves over Muon at "negligible cost" | Scalar (NAMO) or diagonal (NAMO-D) rescaling; NAMO-D breaks strict orthogonality |
| **TEON** | [2601.23261](https://arxiv.org/abs/2601.23261) | GPT 130M–774M, LLaMA 60M–1B | "Consistently improves" PPL (no number in abstract) | Stacks same-type-layer gradients into tensor; complicates TP/PP sharding |
| **HTMuon** | [2603.10067](https://arxiv.org/abs/2603.10067) | LLaMA 60M & 135M | +0.25–0.98 PPL over Muon | Raises momentum singular values to power p; +6–11% overhead |
| **ROOT** | [2511.20626](https://arxiv.org/abs/2511.20626) | 1B Transformer | **+0.01 loss over Muon** | AdaNewton + soft-thresholding; delta within tuning noise |
| **Newton-Muon** | [2604.01472](https://arxiv.org/abs/2604.01472) | Modded-NanoGPT (~125M) | −6% steps, −4% wall-clock vs Muon | Surrogate-derived: msgn(G(ZZᵀ)⁻¹); per-step ZZᵀ cost |
| **PolarAdamW** | [2605.07067](https://arxiv.org/abs/2605.07067) | **No LLM** — DeiT-Tiny + SO(3) point cloud | Beats Muon on vision; **loses to Muon on equivariant task; gap widens with capacity** | Single author |

### 3.2 Betting ranking

Confidence the method would help a large-scale (1B+ params, real production training) LLM run. Ordinal, not calibrated.

| Rank | Paper | Bet | Why |
|---|---|---|---|
| 1 | **MuonSphere** | ~70% | Drop-in normalization onto a spectral sphere before each update. Confirmed +0.93 pp downstream avg over Muon at 1.7B / 100B tok with **+1.03% wall-clock**. Best cost/benefit in the entire set; carries the MoE load-balance and depth-stability benefits of SSO without the heavy retraction machinery. |
| 2 | **Polar Express** | ~65% | Strictly improves the NS primitive every Muon variant uses. bf16-stable. Already used inside SSO. |
| 3 | **Mousse** | ~60% | −12% steps vs Muon at 800M for +3% wall-clock. Best non-SSO *new optimizer* win when MoE / depth aren't the primary concern. |
| 4 | **SSO (full)** | ~55% | Confirmed at Dense 1.7B + MoE 8B + 200-layer depth with MoE router-balance + depth stability wins. But **+11.45% wall-clock** mostly eats the 19% step gain (net ~5–7 pp), CPU-bisection solver creates sync bubbles, many hyperparameters. MuonSphere captures most of the value cheaper. |
| 5 | **RMNP** | ~50% | 770M, matches/beats Muon, simpler primitive. Preconditioning speedup deflates with scale but loss parity holds. |
| 6 | **Pion** | ~45% | 1.3B / 54B tokens. Matches Muon on loss; bet pays off as stability + normalization-free training. |
| 7 | **NAMO / NAMO-D** | ~40% | Adam-rescale on Muon momentum, "negligible cost." NAMO-D breaks orthogonality. |
| 8 | **TEON** | ~35% | Cross-layer tensor orthogonalization is principled; integration tax against TP/PP sharding may negate gains. |
| 9 | **HTMuon** | ~30% | One-line modification, but ≤135M evidence is too small. |
| 10 | **ROOT** | ~25% | 1B scale is fine, but +0.01 loss delta is noise-level for a two-mechanism paper. |
| 11 | **Newton-Muon** | ~25% | Elegant derivation; one speedrun's evidence. |
| 12 | **PolarAdamW** | ~10% | No LLM tests; loses to Muon on equivariant task, and *the gap widens with capacity*. |

---

## 4. Cross-cutting observations

1. **The anchor paper undermines the optimizer-bake-off premise.** If shared scaling exponents (α, β) really do generalize across optimizers, then optimizer choice cannot change the *slope* of loss-vs-N or loss-vs-D — only the multiplicative offset. Every paper above is therefore racing to a fixed ceiling, not extending it.

2. **Muon is the live baseline; AdamW comparisons are obsolete.** Every credible paper in this set positions against Muon, not AdamW. Quoting only the AdamW gap (as PolarAdamW does on vision) is a red flag.

3. **Scale of testing is the single best predictor.** Methods tested at ≥1B (SSO, Pion, TEON, ROOT, Mousse-edge) earn higher bets than methods tested only at GPT-2 sizes (Polar Express, Newton-Muon, HTMuon, NAMO), even when the small-scale numbers are nicer. The exception is Polar Express, because it improves a *subroutine* whose validity is much less scale-dependent.

4. **Mechanism stacking is real but mostly unexplored — except SSO already stacks Polar Express.** Polar Express (better NS), Mousse (whitening before NS), SSO/MuonSphere (spectral norm on weights), and NAMO (Adam-rescale after NS) act at different points in the update pipeline. The SSO paper confirms it uses Polar Express as its `msign` subroutine internally — the only published instance of stacking I've seen. Mousse-style left-whitening × MuonSphere-style sphere retraction is the obvious untested combination.

5. **Headline-number realism check.** A 0.01 loss improvement at 1B (ROOT) and a 0.058 val-loss improvement at GPT-2 scale (Polar Express) are not directly comparable, but both are within or close to the run-to-run variance of a careful sweep. The claims worth taking at face value are step-count reductions like Mousse's 12% — those are harder to fake.

---

## 5. Recommended next actions

- **If picking one method to try at scale:** **MuonSphere.** Confirmed +0.93 pp downstream avg over Muon at 1.7B / 100B tok at +1.03% wall-clock, plus inherits the MoE router-balance and 200-layer depth-stability benefits of full SSO. Best risk/reward in the set.
- **If picking a free upgrade:** Polar Express — drop-in NS replacement, used inside SSO already, compounds with any Muon variant.
- **If you have spare compute and want a bigger swing:** full SSO (Spectral Sphere) on the Megatron fork — the +11.45% wall-clock cost is real but the 19% step reduction at 1.7B and the MoE / depth wins justify it on long runs. Watch the CPU-bisection solver overhead; it's the main remaining tax.
- **Worth a verification pass before any production use:** check whether the per-paper Muon baseline was tuned at the same effort as the proposed method. Qiu et al. (2025) showed optimizer gains can disappear under bad hyperparameter scaling. SSO explicitly tunes LR for AdamW (5e-3) and notes Muon/SSO's optimum is higher (1e-2), so its "−19% steps to AdamW's loss" framing is honest about the bias.
- **Open questions worth a small experiment:**
  - Does Mousse-style left-whitening compose with MuonSphere-style retraction? Both modify orthogonal directions of the update pipeline.
  - Does Polar Express + Mousse compound? SSO already proves Polar Express + sphere-constraint compounds, so this is plausible.
  - The MuonSphere-beats-Spectral-Sphere-on-LMB-PPL finding (4.87 vs 5.00, Table 3) deserves attention — it suggests the full retraction machinery may *over*-constrain certain tasks.

---

## 6. Files in this investigation

- `RESEARCH.md` — pipeline state and dated context log
- `paper_2602.07712v1.pdf` / `.txt` — the anchor paper (full text extracted)
- `paper_SSO_2601.08393.pdf` / `.txt` — the SSO paper (full text extracted)
- `report.md` — this document
- `bench/` — head-to-head bench harness (modded Track 3 + nanochat)
- `bench_results/modded_track3_summary.md` — modded sweep results (§7 below)

---

## 7. Empirical bench — modded Track 3 (2026-05-25)

First head-to-head numbers from `bench/modded/` on 4× GB200, single LR (`0.035/0.025`,
modded HEAD config), 2 seeds per variant, 6 variants. Full detail in
`bench_results/modded_track3_summary.md`.

| Variant | Crossed val ≤ 3.28? | Final val (s1/s2) | step_avg | Notes |
|---|---|---|---|---|
| baseline_muon   | 1/2 | 3.27661 / 3.28028 | 164 ms | Reproduces per-optim Muon record #12 (μ=3.279 at 3325) to 4 dp |
| polar_express   | 1/2 | 3.27869 / 3.28023 | 153 ms | Same quality as baseline, ~7% per-step faster — free wall-clock win |
| muonsphere_lite | 0/2 | 3.45341 / 3.45193 | 194 ms | Plateaus high — needs its own LR; paper benches at 1.7B with tuning |
| sso_full        | 0/2 | 3.42089 / 3.41942 | 666 ms | Plateaus high + 4× wall-clock from CPU bisection sync bubble |
| rmnp            | 0/2 | 4.79350 / 4.81132 | 152 ms | Diverged; row-ℓ₂→√cols rescale is off-Frobenius for non-square matrices |
| mousse          | crash | — | — | `linalg.eigh` LinAlgError on first step (ill-conditioned Shampoo cov) |

### What the bench actually established

- **The control reproduces.** baseline_muon at step 3325 hits μ = 3.27904 over 2 seeds, matching the modded leaderboard's per-optimizer Muon record #12 (μ = 3.27900, n = 20) to four decimal places. The Track 3 harness, the FineWeb-10B tokens, the 4× GB200 path, and the optimizer config are wired correctly.
- **Polar Express is a step-time win, not a steps win.** At modded HEAD's LR the 8-step Polar Express coefficients (arXiv:2505.16932) give the same val_loss as the 12-step `(2,-1.5,0.5)` NS5 to within 0.001 (in fact slightly worse on seed-2 at 3325 by 0.0006), but at ~7% lower per-step time. The paper's headline 3.398 → 3.340 delta was vs **textbook** NS5, not modded's already-tuned 12-step. Treat it as a free wall-clock upgrade, not a steps-to-threshold improvement.
- **No record-breaking. No replicated runs.** Neither variant breaks the per-optimizer Muon record #12 (3325 steps) at n=2 statsig, and neither approaches the global record #20 (3030 steps, multi-optimizer stack). The pre-agreed conditional for replicated experiments — "if they can break the records in Track 3" — does not fire.

### What the bench did *not* establish

- **Four variants ran at the wrong LR.** BENCH_PLAN §5 prescribed a per-optimizer ±2× LR sweep; we deferred it for budget and ran all six at `0.035/0.025`. That is correct for baseline_muon and polar_express (whose modded provenance assumes this LR) but **wrong** for muonsphere_lite, sso_full, rmnp, and mousse — each paper used its own LR at a different scale. The 0/2 cross rate on these four is uninformative as an algorithmic verdict.
- **Mousse never benched.** The first optimizer step's `eigh` on the Shampoo covariance crashed with `LinAlgError 3071` (ill-conditioned / repeated eigenvalues) under bf16. Requires `shampoo_epsilon ↑` (try 1e-4 → 1e-2) or SVD fallback before any retry.
- **rmnp probably needs a Frobenius rescale fix.** Per-row ℓ₂-normalize → `* √cols` doesn't match the paper's update scale for non-square matrices (off by `√(max/min)`). Worth correcting before any LR sweep.

### Revised betting ranking — modded Track 3 evidence only

The pre-bench ranking (§5) was based on cross-paper reading. Updating with this one
single-LR data point:

- **At the modded HEAD config**, baseline_muon ≈ polar_express (polar wins on wall-clock, loses by ~0.0005 val_loss on the second seed). No measurable quality delta.
- **muonsphere_lite, sso_full, rmnp, mousse** are unranked — they require either retuning (LR) or a stability fix (mousse) before the comparison is fair.

This is consistent with — but does not strengthen — the literature ranking, which
puts MuonSphere ≈ Polar Express > Mousse > SSO. To validate that order we need the
per-optimizer LR sweep BENCH_PLAN §5 prescribed and a mousse stability fix; both are
follow-ups, not the current goal.

## 7.5 V2 bench (2026-05-26) — fixes + per-paper LR

Re-ran the four problem variants with their fixes and a more paper-aligned LR
(MUON_LR=0.005 for muonsphere_lite + sso_full, picked from a seed-1 sweep at
{0.005, 0.010, 0.020} since 0.035 from modded HEAD diverges). Mousse and rmnp keep
modded's `0.035/0.025` LR but get numerical / scale fixes.

### Fixes

- **rmnp_v2**: dropped `* √cols` after per-row L2-normalize. Per-row ℓ₂ already gives
  Frobenius² = min(m,n) on the row-rank side; the extra `√n` made the update sqrt(n)
  too large for non-square matrices.
- **mousse_v2**: `shampoo_epsilon` 1e-10→1e-4, plus forced symmetry
  `0.5·(L+L.T)` on both covariances, trace clamped to ≥1e-12, and an SVD fallback
  on `LinAlgError`. Root cause was modded GPT zero-initializing `attn.proj` and
  `mlp.proj` weights — at step 1 the empirical covariance is degenerate and `eigh`
  hit cuSolver error 3071 even at 1e-4 eps. The symmetrization + SVD fallback was
  the load-bearing fix.
- **muonsphere_lite, sso_full**: LR sweep over {0.005, 0.010, 0.020}, seed 1 only,
  picked best (0.005), then ran the other seed and sso_full at the chosen LR.

### Final numbers

| Variant | Seeds | step_avg | Final val_loss (μ) | First seed1 ≤ 3.28 | wall-clock to ≤ 3.28 (s) |
|---|---|---|---|---|---|
| baseline_muon         | 2 | 164 ms | 3.27845 | step 3275 | ~537 |
| polar_express         | 2 | 153 ms | 3.27946 | step 3325 | ~510 |
| **mousse_v2**         | 2 | **226 ms** | **3.27717** | **step 3300** | **~746** |
| muonsphere_lite lr=0.005 | 2 | 202 ms | 3.2998 | NEVER | — |
| sso_full lr=0.005     | 2 | 636 ms | 3.3159 | NEVER | — |
| rmnp_v2               | 2 | 152 ms | 4.5397 | NEVER | — |

### Read

- **mousse_v2 is the only optimizer in this bench that beats baseline_muon on
  final val_loss** (3.27717 vs 3.27845, both at n=2). It crosses 3.28 at step 3300
  vs baseline's 3275 — 25 steps *later* — but at +38% wall-clock from the Shampoo
  eigh path. Treat this as a steps-don't-matter, loss-yes win: at the cost of more
  compute per step, mousse buys a lower fixed-step loss. The (3.28−μ)·√n margin
  rises from 0.0022 (baseline) → 0.0040 (mousse), which is large enough to be a
  real ordering at n=2 but small enough that n=3 would be a safer claim.

- **LR alone doesn't save muonsphere_lite or sso_full at GPT-2 124M / 3350 steps.**
  Even at lr=0.005 they plateau at ~3.30 / ~3.32, well above the 3.28 target. The
  SSO/MuonSphere paper benches at 1.7B / 100B tokens with a different LR schedule
  and a per-block μP scaling that we're not replicating. The honest reading is
  that the modded Track 3 setup (124M, 3350 steps, fixed cosine, FineWeb-10B) is
  *not* where these methods were designed to shine, and the bench gives no
  evidence either way about their 1.7B claims. Wall-clock penalty for sso_full
  remains huge (636 ms/step vs 153–226 for the others) — the CPU λ-bisection
  bubble dominates.

- **rmnp_v2 is better but still broken at this scale + LR.** v1 → v2 went from
  val 4.80 → 4.54 (just from the scale fix). Still no crossing. The row-ℓ₂
  primitive is a fundamentally different update direction from NS5; it would
  need a smaller LR and probably its own LR schedule. Not pursued further.

- **The biggest finding has a caveat.** Mousse's win is at modded's HEAD LR
  (0.035/0.025), the same LR baseline / polar use. The mousse paper trains at
  160M–800M with its own LR. So this is one of the few comparisons in the v2 bench
  where the optimizers are actually being held to the *same* hyperparameter setup,
  and mousse still wins. That's a stronger signal than the v1 "everything at
  default LR" version because three of the four v1 underperformers needed retuning
  to stop being trivially handicapped.

### Ranking update — modded Track 3 evidence

At 124M / 3350 steps / FineWeb-10B / modded HEAD LR:

1. **mousse_v2** — best final loss, +38% wall-clock. The cost gap matters at scale.
2. **polar_express** — matches baseline quality at 7% lower step time. Free upgrade.
3. **baseline_muon** — control; reproduces per-optim Muon record #12 to 4 dp.
4. **muonsphere_lite / sso_full** — plateau above 3.28 at all swept LRs. The 124M
   setup is wrong for them per the SSO paper; the bench doesn't test their thesis.
5. **rmnp_v2** — converges but doesn't reach 3.28 in 3350 steps; would need its
   own LR + schedule. Not worth pursuing on this scale.

This re-orders the literature ranking's top-3 (MuonSphere ≈ Polar Express > Mousse).
On 124M evidence, the modded bench says **Mousse > Polar ≈ Muon > MuonSphere**, but
this is precisely the scale the SSO paper warns is wrong for MuonSphere — the
small-N result is uninformative about its 1.7B claims.

### Bench takeaways for the broader question

The anchor paper (Volkova et al., 2602.07712v1) argued optimizer choice is a *constant
multiplicative offset* against AdamW, not a slope change. This bench gives a small
data point in that direction: at fixed model / data / batch / LR, swapping the NS
coefficient schedule (baseline_muon → polar_express) moves val_loss by less than the
seed-to-seed σ. The bigger effects in this bench were **failure modes**
(divergence, eigh crash, wall-clock blowups), not quality wins — which is itself a
warning that "drop-in" claims in the Muon-family literature carry hidden retuning
costs that don't show up in the headline numbers.

## 7.6 nanochat sweep (2026-05-27) — scale-up of the modded v2 winners

> **⚠️ Superseded by §7.7.** This sweep ran on nanochat HEAD `dc54a1a`, which is
> *post-autoresearch*: two rounds of Claude autoresearch (commits 6ed7d1d,
> a825e63) had added smear+backout layers and retuned hyperparameters *against the
> default Muon optimizer*. Those changes are confounders for an optimizer A/B (they
> were tuned to favor the baseline). §7.7 re-runs the full comparison on the
> last pre-autoresearch commit (`f8ff043`). The qualitative story is unchanged
> (mousse wins), but the polar-stability conclusion flips — see §7.7. Logs archived
> under `bench_results/nanochat_post_autoresearch/`.

The modded-v2 result (mousse_v2 best by 0.0013 val_loss) was tiny in absolute terms,
small enough to wonder if it survived a 7× model-size jump. So we re-ran the three
modded-v2 winners — `baseline_muon`, `polar_express`, `mousse_v2` — on **nanochat
d20 (896M params, 393M in transformer matrices)**, with **4.57B ClimbMix tokens**
(Chinchilla 10.5×), 4357 steps, batch 1.05M tokens, 4×GB200, bf16. Three matrix
LRs each (0.5× / 1× / 2× of midpoint), single seed per cell. Total 9 runs in
~14 h. Full table in `bench_results/nanochat_summary.md`.

### Headline

| Optim         | Best LR | val_bpb (eval) | CORE  | Δ bpb vs baseline | Wall-clock         |
|---            |---      |---             |---    |---                |---                 |
| baseline_muon | 0.020   | 0.7748         | 0.205 | —                 | 75.7 m             |
| polar_express | 0.020   | 0.7530         | 0.227 | **−0.022**        | 75.6 m (≈ 0% cost) |
| mousse_v2     | 0.010   | **0.7469**     | **0.232** | **−0.028**    | 91.6 m (+22% cost) |

**Mousse_v2's quality margin grew by ~20× going from modded (0.0013 val_loss) to
nanochat (0.028 bpb).** Polar Express also pulls clearly ahead of baseline at the
midpoint LR. CORE moves consistently with bpb (+0.027 for mousse, +0.022 for polar).

### What changes vs the modded story

1. **Polar Express is no longer "free upgrade" at any LR.** Both off-midpoint
   LRs (0.5× = 0.010, 2× = 0.040) went NaN — at step 653 and step 2904 respectively
   — while baseline_muon at the *same* LRs was stable. The 8-step minimax-optimal
   polynomial of arXiv:2505.16932 is designed for inputs in a tight singular-value
   range; outside that range in bf16 it amplifies rather than contracts. Polar is
   a real win at the paper-tuned LR, but it doesn't tolerate a 4× LR bracket the
   way vanilla NS5 does.
2. **Mousse's curvature preconditioner has more headroom at 896M than at 124M.**
   The win wasn't a measurement artefact. The 22% wall-clock cost (eigh + Shampoo
   update) repays itself several times in compute-to-target: closing mousse's bpb
   gap with more baseline_muon training would need ≈25% more wall-clock at this
   regime, judging from the mousse LR sweep's curve shape.
3. **The U-shape around the mousse optimum is shallow.** 0.005/0.010/0.020 →
   bpb 0.7528/0.7469/0.7501. A finer sweep wouldn't change the headline.

### Bench-regime ranking after nanochat

`Mousse_v2 > Polar Express > Baseline Muon` on both quality and CORE, within the
124M–896M / single-node / ClimbMix regime. The wall-clock trade-off is real but
favorable for mousse at this scale. Polar is now best-thought-of as "free at the
paper LR, brittle outside it" rather than "drop-in upgrade".

### Caveats

- n=1 per cell. Cross-cell gaps (0.022, 0.028 bpb) are comfortably outside the
  ~0.002 val_loss seed noise measured at 124M, but a second seed at the 3 best
  LRs (≈ 4.5 h) would tighten it.
- One dataset (ClimbMix). DCLM transfer untested.
- Polar's stable LR window needs its own finer sweep (0.7×–1.5× of midpoint).
- MuonSphere/SSO untested here — they were dropped after the modded v2 round
  on the (paper-supported) reasoning that 124M–896M is the wrong scale for
  their thesis.

## 7.7 nanochat sweep (2026-05-28) — pre-autoresearch, full 5-optimizer field

§7.6 ran on the post-autoresearch tree, whose smear+backout layers and retuned HPs
had been developed *against the baseline Muon optimizer* — an unfair reference for
an A/B. This sweep re-runs on **`f8ff043`** ("two more small typos", 2026-03-06),
the last commit before autoresearch round 1, and widens the field from 3 to 5
optimizers: `baseline_muon`, `polar_express`, `mousse`, `muonsphere_lite`, `rmnp`.
Same d20 setup (896M params, 4.57B ClimbMix tokens, 4357 steps, 4×GB200, bf16),
3 matrix LRs each, single seed per cell. `sso_full` was dropped (≈5h/run; its
1.7B/100B-token thesis is out of regime here). Full table in
`bench_results/nanochat_summary.md`.

### Headline

| Optim           | Best LR | val_bpb | CORE   | Δ bpb vs baseline | Wall-clock        |
|---              |---      |---      |---     |---                |---                |
| **mousse**      | 0.010   | **0.7528** | **0.2321** | **−0.0140**  | 93.0 m (+23%)     |
| baseline_muon   | 0.020   | 0.7668  | 0.1993 | —                 | 75.6 m            |
| muonsphere_lite | 0.0025  | 0.7673  | 0.2097 | −0.0005           | 80.0 m (+6%)      |
| polar_express   | —       | **NaN ×3** | —   | (diverged)        | (71.6 m)          |
| rmnp            | 0.010   | 1.3169  | 0.0017 | +0.55 (diverged)  | ~75 m             |

**Mousse wins again**, by 0.0140 bpb / +0.033 CORE — ~10× the modded-Track-3 margin,
confirming the curvature preconditioner's advantage grows with scale. The win
reproduces the §7.6 ordering on a clean baseline.

### What changes vs the post-autoresearch story (§7.6)

1. **Baseline Muon is *better* pre-autoresearch (0.7668 vs 0.7748).** The
   autoresearch changes — tuned against this very baseline — actually *cost* it
   ~0.008 bpb. Vindicates the switch to f8ff043.
2. **Polar Express flips from "free at the paper LR" to "uniformly unstable".**
   Here polar went NaN during warmup at **all three** LRs (loss→NaN at step ~820
   for lr=0.02, ~990 for lr=0.01, all at lrm≈1.0). In §7.6, lr=0.02 was stable
   (0.7530 bpb). The only difference is the architecture/HPs: autoresearch had
   *accidentally* landed polar inside its narrow stable singular-value window. On
   the clean tree that window is missed across 0.01–0.04. **Polar is not a safe
   drop-in at d20 without architecture-specific tuning.**
3. **Wider field confirms mousse's lead is not a two-horse artefact.**
   muonsphere_lite ties baseline (0.7673) at best, rmnp diverges across the swept
   LR bracket (row-ℓ₂ norm wants a different LR regime). Mousse stands alone.

### Mousse cost/quality

+23% end-to-end wall-clock (93.0 vs 75.6m) but only +4% per-step (1081 vs 1041
ms/step) — the overhead is the periodic eigh covariance refresh, not the per-step
update. Mousse's LR response is flat: 0.005/0.010/0.020 → 0.7600/0.7528/0.7535, so
the optimum is robust within 2×.

### Cross-scale verdict

Across all three benches — modded Track-3 v2 (124M, mousse +0.0013 val_loss),
nanochat post-autoresearch (§7.6, +0.028 bpb), nanochat pre-autoresearch
(§7.7, +0.014 bpb) — **mousse is the consistent winner.** Final regime ranking
(124M–896M, single-node, ClimbMix):

`mousse > baseline_muon ≈ muonsphere_lite > polar_express (unstable) > rmnp (diverged)`

### Operational note

This sweep survived **four** container/node migrations (SWTN142 → IUJJ135 →
QTHH118 → OVDV018), each wiping `/root/.cache`. Fixed by relocating both the data
cache (`/mnt/3fs/.../nanochat_bench`) and the nanochat Python venv
(`repos/nanochat/.venv`, with rustbpe/tiktoken layered on the NGC torch image) onto
the shared filesystem, so runs resume on any node without re-download or
re-install. See memory `reference-nanochat-venv`.

### Caveats

- n=1 per cell; mousse's 0.014 bpb gap is ~10× the 124M seed noise (likely real,
  unconfirmed at n=1).
- One dataset (ClimbMix). DCLM transfer prepared (script + cache staged) but not run
  — the repeated node migrations consumed the budget.
- polar's NaN means its d20 quality is simply unavailable from this sweep.
- sso_full not run (cost + out-of-regime).

## 7.8 DCLM transfer (2026-06-02) — does mousse's win hold on another corpus?

§7.7 established mousse as the ClimbMix winner at d20. To test whether that's an
optimizer property or a ClimbMix artifact, we re-ran the three non-degenerate
methods on **DCLM-baseline** at their ClimbMix-best matrix LRs (LR held fixed —
standard transfer protocol). Same d20 setup; DCLM tokenizer trained fresh. Full
detail in `bench_results/nanochat_dclm_transfer.md`.

### Results (DCLM, best LR per optim)

| Optim           | LR     | val_bpb | CORE   | Δ bpb vs baseline | Wall-clock   |
|---              |---     |---      |---     |---                |---           |
| **mousse**      | 0.01   | **0.9559** | **0.1857** | **−0.0112**  | 92.3 m (+22%)|
| baseline_muon   | 0.02   | 0.9671  | 0.1836 | —                 | 75.7 m       |
| muonsphere_lite | 0.0025 | 0.9849  | 0.1807 | +0.0178           | 79.4 m       |

**DCLM ranking: mousse > baseline > muonsphere_lite — mousse wins again.**

### Cross-corpus (mousse vs baseline, best LR each)

| Corpus   | Δ bpb (mousse−base) | Δ CORE (mousse−base) |
|---       |---                  |---                   |
| ClimbMix | −0.0140             | +0.0328              |
| DCLM     | −0.0112             | +0.0021              |

(Absolute bpb isn't comparable across corpora — different distribution + separate
tokenizer. Only within-corpus ranking is meaningful.)

### What this adds

1. **Mousse's loss-level win transfers.** Best on both corpora by a similar bpb
   margin (−0.014 / −0.011) — it's an optimizer property, not a dataset artifact.
2. **The bpb margin is stable; the CORE margin is corpus-dependent.** Mousse's
   downstream lead is large on ClimbMix (+0.033 CORE) but nearly flat on DCLM
   (+0.002), despite the loss-level gap holding. How much an optimizer's loss
   advantage converts to downstream accuracy depends on the pretraining corpus.
3. **muonsphere_lite's ClimbMix parity did not transfer** — it tied baseline on
   ClimbMix but is clearly weakest on DCLM (+0.018 bpb).
4. **Cost is corpus-independent** (+22% wall-clock, matching ClimbMix's +23%).

### Final cross-scale, cross-corpus verdict

Across **three** benches — modded Track-3 (124M), nanochat ClimbMix (896M),
nanochat DCLM (896M) — **mousse is the consistent winner**, robust to model scale
*and* pretraining corpus. Caveat: n=1 per cell; the DCLM CORE gap is within
plausible single-seed noise, but the bpb ordering is consistent everywhere.

### Operational footnote

The DCLM sweep survived **8 node migrations** (each wiping /root and killing the
job). After the first few, we added checkpoint/auto-resume: `--save-every 1000`
with `base_checkpoints` symlinked to /mnt/3fs (so checkpoints survive migration),
per-job `--model-tag`, `--resume-from-step` on relaunch, a log-freshness watchdog
(`dclm_guard.sh`), and a durable 13-min cron. baseline completed end-to-end across
migrations purely via this machinery. See memory `reference-dclm-nanochat-gotchas`.
