# Bench Plan: Top Muon-Family Optimizers on modded-nanogpt × nanochat

**Date:** 2026-05-25
**Hardware:** 4× GB200 (single node)
**Scope:** 5 candidate optimizers + vanilla-Muon baseline, two independent training environments.

---

## 1. Context

We surveyed 11 recent Muon-family / matrix-optimizer papers and produced a betting ranking (`report.md`). The top contenders are **MuonSphere, Polar Express, Mousse, full SSO, RMNP**. So far this is paper reading only — no head-to-head numbers under controlled conditions. The anchor paper (Volkova et al., 2602.07712v1) showed optimizer choice is a constant multiplicative offset against AdamW, not a slope change, so the actual deltas at fixed scale are what matter.

Goal: produce one comparable set of numbers per optimizer in two independent speedrun environments:
- **modded-nanogpt Track 3** (fixed arch/data/batch, minimize steps to val loss ≤ 3.28) — clean optimizer-only signal at GPT-2 124M.
- **nanochat pretrain at d20**, run on **both ClimbMix and DCLM** datasets — captures whether optimizer wins transfer to a different code path, mid-scale model, and varied data.

---

## 2. Candidate set + integration cost

Confirmed via repo audit:

| Optimizer | Code source | API shape | Distributed | Port cost |
|---|---|---|---|---|
| **Vanilla Muon** (baseline) | `KellerJordan/Muon` (modded), `nanochat/optim.py` (nanochat) | Custom (modded) / Class (nanochat) | DDP/ZeRO-1 | None — baseline |
| **MuonSphere (lite)** | `Unakar/Spectral-Sphere-Optimizer/sso.py` + add `sphere_only=True` flag (skip bisection) | `torch.optim.Optimizer` | Need wrapper | Moderate (add lite mode) |
| **Full SSO** | Same `sso.py`, default mode | `torch.optim.Optimizer` | Need wrapper | Moderate-heavy (CPU bisection = sync bubble) |
| **Polar Express** | Coefficient list (already in modded HEAD; reimpl for nanochat) | Function | n/a | Drop-in |
| **Mousse** | `Anti-Entrophic/Mousse/dion/dion/mousse.py` | `torch.optim.Optimizer` | FSDP2/DDP via `DeviceMesh` | Drop-in |
| **RMNP** | Reimpl from paper (row-ℓ₂ normalization replacing NS) | ~10 lines | n/a | Drop-in |

Deferred per scope: NAMO, Newton-Muon, HTMuon, TEON, ROOT, PolarAdamW, Pion (lower rank or no public code).

---

## 3. Critical findings from exploration

1. **modded-nanogpt HEAD baseline is NorMuon + Polar Express**, not vanilla Muon. For a fair "X vs Muon" comparison we pull a pre-NorMuon record (~#1–#40) or use the standalone `KellerJordan/Muon` impl as a fixed baseline file. Polar Express still gets benched explicitly so we can compare against textbook NS5.
2. **Track 1/2 wall-clock conflates optimizer with kernel/comms tricks** (MUDD skip connections, Triton kernels, paired-head). Track 3 fixes everything except the optimizer — use it.
3. **nanochat is pure PyTorch + torchrun, no Megatron.** SSO's Megatron-fused distributed path won't port; we use standalone `sso.py` with our own distributed wrapper.
4. **No MuonSphere-lite code path exists** in the SSO repo — every step runs the full solver. We add a `sphere_only=True` flag that skips `_solve_lambda` (the bracket+bisection retraction) and falls back to per-step rescaling by spectral norm. This is the cheap variant the paper claims wins on cost/benefit.
5. **Polar Express is already modded baseline** → for modded the "Polar Express" entry is a reproduction (sanity check that our baseline matches the record); the optimizer comparison is against vanilla Muon as control.
6. **Mousse needs Shampoo-side state** (L/R preconditioners updated every 10 steps) — adds memory + compute beyond Muon; budget ~30% wall-clock overhead per paper.

---

## 4. Files to modify

### modded-nanogpt (Track 3)
- Fork `train_gpt.py` per optimizer into `track_3_optimizer_bench/train_gpt_{name}.py`.
- Use Track 3 entrypoint (steps-to-threshold, unlimited wall-clock).
- Swap point: `polar_express()` orthogonalization function (~line 175) for NS-style optimizers; the larger `NorMuonAndAdam` class for Mousse/SSO.
- Keep param routing (`.label`/`.reshape`/`param_table`) intact — model definition is coupled to optimizer.

### nanochat (pretrain × {ClimbMix, DCLM})
- `nanochat/optim.py` — swap only the Muon branch; **keep AdamW for embeddings/lm_head/norms** (canonical hybrid).
- `scripts/base_train.py` — instantiation site; minimal change.
- `runs/speedrun.sh` — clone as `runs/bench_{optimizer}_{dataset}.sh` with `--depth 20` pinned and dataset flag swapped between ClimbMix and DCLM.
- Skip SFT/RL for v1 (pretrain dominates wall-clock and is what papers measured).

---

## 5. Experimental protocol

### Per-optimizer hparams
- Pull LR + momentum + optimizer-specific knobs from each paper's reported config (Mousse 160M config, SSO 1.7B config, etc.).
- Run a **±2× LR sweep (3 points)** around the paper's recommended LR for that optimizer at our model scale. This prevents the "untuned baseline" failure mode Qiu et al. flagged.
- Seeds: 2 per (optimizer, LR) on modded Track 3 (cheap); 1 seed on nanochat per (optimizer, dataset) due to cost.

### Metrics
| Repo | Primary | Secondary | Variance |
|---|---|---|---|
| modded Track 3 | Steps to val loss ≤ 3.28 | Wall-clock to threshold, peak VRAM | ±1 σ over 2 seeds |
| nanochat | val_bpb at fixed FLOPs, CORE score | Wall-clock, tok/sec, VRAM | Single seed |

CORE is expensive — run only on the final best-LR config per (optimizer, dataset), not every sweep point.

### Baseline anchor
- **modded Track 3:** vanilla Muon from `KellerJordan/Muon`, integrated into the Track 3 trainer skeleton. This is THE control — every other optimizer reports Δ vs this.
- **nanochat:** the in-tree Muon+AdamW hybrid from `nanochat/optim.py` at HEAD.
- **Polar Express:** treated as a separate candidate (NS coefficient swap), reported against the vanilla-Muon baseline — not used as baseline because modded HEAD's NorMuon+Polar mixes two interventions.

---

## 6. Compute budget estimate

4× GB200 ≈ 1.5–2× single-node 8×H100 throughput on bf16 transformer pretrain.

**modded Track 3** (~10–25 min/run on 4×GB200):
- 6 optimizers × 3 LRs × 2 seeds = 36 runs × ~20 min ≈ **12 GPU-hours**.

**nanochat d20 pretrain** (~3h/run on 4×GB200):
- 6 optimizers × 2 datasets × 3 LRs = 36 runs × ~3h ≈ **108 GPU-hours**.
- Plus final CORE evals: 6 × 2 = 12 evals (~10 min each).

**Total: ~120 GPU-hours, ~1.5–2 days wall-clock.** Fits 4×GB200 comfortably.

---

## 7. Risks and mitigations

1. **SSO standalone has no reference impl for non-Megatron multi-GPU.** Mitigation: start with single-GPU sanity on modded, then thin DDP wrapper for nanochat using `nanochat/optim.py`'s Muon distributed branch as template.
2. **Mousse Shampoo state may OOM on d20.** Mitigation: keep `shampoo_update_freq=10`, tune `shampoo_alpha`; fall back to d16 if hit.
3. **Modded's `NorMuonAndAdam` is fused with sharding logic** — naive `torch.optim.Optimizer` drop-ins lose comms overlap and look artificially slow. Mitigation: report **steps**, not wall-clock, as Track 3 primary metric (Track 3 is steps-to-threshold by design).
4. **Untuned baseline risk** (Qiu et al. 2025). Mitigation: 3-point LR sweep per optimizer at our scale; report best-LR.
5. **Polar Express coefficients tuned for "non-convergent" behavior** in modded — standard NS5 regresses. Mitigation: use the coefficients from the Polar Express paper / NeMo Emerging-Optimizers reference, not textbook NS5.
6. **Two-dataset nanochat doubles cost.** If compute pinches, drop DCLM first (ClimbMix matches the nanochat leaderboard variant).

---

## 8. Verification

End-to-end checks before reporting numbers:
- **Baseline sanity:** vanilla Muon on modded Track 3 reaches val ≤ 3.28 in a step count consistent with pre-NorMuon records (within ±10%). vanilla Muon+AdamW on nanochat d20 matches the in-tree speedrun.sh result on the same dataset.
- **Polar Express reproduction:** swapping NS5 → Polar Express coefficients on the vanilla-Muon modded baseline reproduces the 3.398 → 3.340 val loss improvement reported in the paper (or its modded-track equivalent).
- **Per-optimizer training stability:** loss curves monotone after warmup; no spikes; gradient norms bounded. If any optimizer NaNs, halve LR and re-run; if still NaNs, flag and exclude.
- **Cross-repo consistency:** rank ordering on modded Track 3 should roughly agree with rank ordering on nanochat. Large disagreements are interesting findings, not bugs — verify hparam tuning was equal effort before reporting.

---

## 9. Deliverables

- `bench_results/modded_track3_summary.md` — table of (optimizer, best-LR, steps-to-3.28 ± σ, wall-clock, VRAM).
- `bench_results/nanochat_summary.md` — table of (optimizer, dataset, best-LR, val_bpb, CORE, tok/sec).
- `bench_results/loss_curves.png` — overlay of val loss vs steps per optimizer, per repo.
- `report.md` §7 — "Empirical bench" section revising the betting ranking based on observed deltas.
- `RESEARCH.md` Context log — bench dates + key numbers.

---

## 10. Open questions to resolve at execution time

- Which pre-NorMuon record to fork for the vanilla-Muon modded baseline (likely the last record where the optimizer was still standard Muon — quick `records/track_*/` scan).
- Whether standalone `sso.py` needs a `foreach=True` path for DDP overlap, or single-param `step()` is fast enough on 4×GB200.
- Confirm Mousse's `dion/configs/mousse_160m.yaml` LR (0.01) is the right anchor for our 124M / d20 sweep midpoint.
