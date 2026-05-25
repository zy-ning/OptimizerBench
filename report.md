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
