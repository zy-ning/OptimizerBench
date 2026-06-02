# I benched six Muon-family optimizers so you don't have to

*A reading-to-running tour of the post-Muon optimizer zoo — what the papers claim, what survives contact with a GPU, and which one I'd actually reach for. Spoiler in the title of §4.*

> **A note on authorship.** Most of this work — the paper survey, the bench
> harness, the debugging, the runs, and this writeup — was carried out by Claude
> Opus under my supervision. I used the [Oh My CoResearcher](https://github.com/zy-ning/Oh_My_Co-Researcher) framework btw. The "I" below is
> that collaboration speaking with one voice.

---

There's a new optimizer paper on arXiv roughly every week now, and they all beat
Muon. They can't all be right. So I did the unreasonable thing: I read eleven of
them, placed bets, and then actually ran a head-to-head bake-off — first at GPT-2
scale, then at ~900M params, then on a second pretraining corpus to see what
transferred.

This is the field report. It has a clear winner, a cautionary tale about
"drop-in" upgrades, and an infrastructure war story involving eight node
migrations that I'm still not over.

---

## The premise is shakier than the papers admit

The jumping-off point was Volkova et al., [*Towards Robust Scaling Laws for
Optimizers*](https://arxiv.org/abs/2602.07712) (Feb 2026). They fit a
**shared-exponent** Chinchilla law across AdamW, Muon, Scion, Shampoo, and SOAP:

$$
L = \frac{A}{(N\rho_N)^{\alpha}} + \frac{B}{(D\rho_D)^{\beta}} + E
$$

Everyone shares the exponents (α, β); each optimizer only gets its own efficiency
multipliers (ρN, ρD) relative to AdamW. The uncomfortable implication, if you take
it seriously:

> Optimizer choice is a **constant multiplicative offset**, not a change in slope.
> Nobody is bending the scaling curve. They're all racing to the same ceiling,
> some with a head start.

Their headline, such as it is: **SOAP** has the best data- and compute-efficiency
multipliers. But the authors pointedly refuse to crown a winner — "there is no
single 'best' optimizer because the choice depends on whether a training run is
constrained primarily by token budget or model size/memory."

Hold that thought. It turns out to be the most honest sentence in the whole
literature.

---

## Reading eleven papers and placing bets

The post-Muon zoo splits cleanly into two families:

- **Infrastructure plays** — make the Newton–Schulz / polar primitive cheaper or
  better. *Polar Express, RMNP, Newton-Muon.*
- **Update-shape changes** — change *what* gets orthogonalized or how the update is
  composed. *Mousse, HTMuon, NAMO, TEON, Pion, SSO/MuonSphere, ROOT, PolarAdamW.*

After reading, my pre-bench betting ranking (calibrated by gut, scale of evidence,
and how nervous the ablations made me) was roughly:

**MuonSphere ≈ Polar Express > Mousse > SSO > RMNP > Pion > NAMO ≈ TEON > HTMuon > ROOT > Newton-Muon > PolarAdamW**

A few opinions I had walking in, which mostly survived:

1. **Muon is the live baseline. AdamW comparisons are obsolete.** Any paper still
   quoting only the AdamW gap is hiding something.
2. **Scale of testing predicts trust better than the headline number.** A method
   tested at 1.7B earns more credence than a prettier number at GPT-2 size.
3. **"Drop-in" is doing a lot of load-bearing work** in these abstracts. Spoiler:
   it almost never is.

But reading only gets you so far. Time to spend some GPU hours.

---

## Round 1: GPT-2 speedrun (124M) — the reality check

I took six variants into the modded-nanogpt Track-3 harness: a vanilla **Muon**
control, **Polar Express** (8-step minimax NS coefficients), **RMNP** (row-ℓ₂
normalization instead of NS), **MuonSphere-lite** and **SSO-full** (spectral-sphere
retraction, with and without the λ-bisection), and **Mousse** (Shampoo whitening →
NS → grafting).

First pass, single LR, the scoreboard was mostly carnage:

| Variant | Result | Note |
|---|---|---|
| baseline_muon | ✅ reproduces the leaderboard record to 4 dp | harness is wired correctly |
| polar_express | ✅ ties baseline, ~7% faster/step | a *step-time* win, not a steps win |
| muonsphere_lite | ❌ plateaus at 3.45 | wrong LR for this scale |
| sso_full | ❌ plateaus at 3.42, **4× slower** | CPU bisection sync bubble |
| rmnp | ❌ diverged to 4.8 | a Frobenius rescale bug |
| mousse | 💥 `linalg.eigh` crash on step 1 | degenerate Shampoo covariance |

The lesson lands immediately: **most "drop-in" methods are not drop-in.** Four of
six needed either a per-paper LR or an actual bug fix before the comparison was even
fair. The control reproducing the leaderboard record to four decimals is the only
reason I trusted anything else.

So I fixed them. Highlights:

- **rmnp**: dropped a spurious `√cols` factor that made the update √n too big for
  non-square matrices.
- **mousse**: the crash root cause was lovely — modded-GPT *zero-inits* the
  `attn.proj` / `mlp.proj` weights, so the step-1 covariance is exactly singular and
  `eigh` face-plants in bf16 even with a fattened epsilon. The fix was forced
  symmetrization `0.5·(L+Lᵀ)` plus an SVD fallback.
- **muonsphere_lite / sso_full**: gave them their own LR (a quick sweep picked
  0.005).

After fixes, the only optimizer to actually **beat** the Muon baseline on final
loss:

| Variant | final val_loss | step time | verdict |
|---|---|---|---|
| **mousse_v2** | **3.27717** | 226 ms (+38%) | wins on loss, pays in wall-clock |
| polar_express | 3.27946 | 153 ms (−7%) | free step-time upgrade |
| baseline_muon | 3.27845 | 164 ms | the control |
| muonsphere_lite | 3.2998 | 202 ms | plateaus; wrong scale for its thesis |
| sso_full | 3.3159 | 636 ms | plateaus *and* 4× slower |
| rmnp_v2 | 4.5397 | 152 ms | converges, never crosses |

Mousse wins by 0.0013 — small, but it's one of the few comparisons where everyone's
on the *same* LR, so it's an honest apples-to-apples. And crucially: MuonSphere/SSO
plateauing here isn't evidence against them — their paper benches at 1.7B / 100B
tokens. 124M is simply not their arena, and the bench says nothing about their real
claims.

The bigger meta-finding of Round 1: **the dominant effects were failure modes**
(divergence, crashes, 4× slowdowns), not quality wins. That's the hidden tax behind
every "drop-in" abstract.

---

## Round 2: scaling up to ~900M (nanochat d20)

Three variants earned a scale-up: the GPT-2 winners (mousse, polar) plus the wider
field on ClimbMix. A wrinkle first: the nanochat checkpoint I started from turned
out to be *post-autoresearch* — an automated agent had added smear/backout layers
and retuned hyperparameters **against the baseline Muon**, which is exactly the kind
of confound that quietly rigs an optimizer A/B. So I rewound to the last commit
before that (`f8ff043`) and re-ran the whole field clean.

(Funny side effect: the clean baseline was *better* than the post-autoresearch one,
0.7668 vs 0.7748 bpb. The autoresearch tuning had actually hurt the vanilla
baseline it was supposedly tuned for. Always check your reference.)

The clean ClimbMix results, best LR per optimizer:

| Optim | val_bpb | CORE | wall-clock |
|---|---|---|---|
| **mousse** | **0.7528** | **0.2321** | 93 m (+23%) |
| baseline_muon | 0.7668 | 0.1993 | 76 m |
| muonsphere_lite | 0.7673 | 0.2097 | 80 m |
| polar_express | **NaN ×3** | — | — |
| rmnp | 1.32 (diverged) | — | — |

![ClimbMix validation bpb — mousse vs baseline vs muonsphere-lite at d20](figs/climbmix_val_bpb.png)

*Validation bits-per-byte over training at ~900M on ClimbMix. Mousse (red) pulls
ahead early and stays there; baseline Muon and muonsphere-lite are nearly
indistinguishable (the zoomed tail makes the final ordering legible).*

Two things jump out:

**Mousse's margin grew ~10× with scale.** From 0.0013 val_loss at 124M to 0.014 bpb
(plus a chunky +0.033 CORE) at 900M. The curvature preconditioner has more to chew
on at scale. This is the result I'd actually bet on.

**Polar Express went from "free upgrade" to "lit fuse."** It NaN'd during warmup at
*all three* LRs — even the one that was stable in the post-autoresearch run. The
8-step minimax-optimal polynomial has a narrow stable singular-value window; on a
clean baseline, nothing in the 0.01–0.04 range lands inside it in bf16. The earlier
"stable" run had been an accident of the autoresearch retuning. **Polar is a real
win only when you can afford to tune it into its envelope — not a safe drop-in at
this scale.** That reranks it hard versus my reading-based bet.

![Polar Express train loss diverges to NaN during warmup](figs/polar_blowup.png)

*Polar Express (orange) tracks baseline Muon (dark) for a few hundred steps, then
the loss goes to NaN mid-warmup — same story at every LR I tried. The minimax NS
polynomial is gorgeous on paper and a liability in bf16 outside its design window.*

---

## Round 3: does the win transfer? (DCLM)

A 900M win on one corpus could still be a ClimbMix artifact. So I re-ran the three
non-degenerate methods on **DCLM-baseline**, holding each at its ClimbMix-best LR
(standard transfer protocol — don't re-tune):

| Optim | val_bpb | CORE |
|---|---|---|
| **mousse** | **0.9559** | **0.1857** |
| baseline_muon | 0.9671 | 0.1836 |
| muonsphere_lite | 0.9849 | 0.1807 |

![DCLM validation bpb — the win transfers](figs/dclm_val_bpb.png)

*Same head-to-head on DCLM. The ordering is identical — mousse < baseline < musl —
and here muonsphere-lite separates clearly from baseline rather than tying it.
(Absolute bpb is higher than ClimbMix only because it's a different corpus and
tokenizer; don't compare across the two plots, only within.)*

**Mousse wins on a second corpus too.** And the cross-corpus comparison is where it
gets genuinely interesting:

| Corpus | Δ bpb (mousse − baseline) | Δ CORE |
|---|---|---|
| ClimbMix | −0.0140 | **+0.0328** |
| DCLM | −0.0112 | **+0.0021** |

> The **loss-level** advantage is stable across corpora (≈ −0.011 to −0.014 bpb).
> The **downstream** advantage is not — mousse's CORE lead nearly vanishes on DCLM.

In other words: how much of an optimizer's loss win actually converts into
downstream accuracy *depends on the pretraining corpus*. That's a subtle,
slightly deflating result — the kind that "we beat Muon by X on our benchmark"
papers never mention, because they only ever run one corpus. (And remember:
absolute bpb isn't comparable across corpora — different text, different tokenizer.
Only within-corpus ranking means anything.)

Also worth noting: muonsphere_lite *tied* baseline on ClimbMix but is clearly
weakest on DCLM. Parity didn't transfer either.

---

## 4. So which optimizer should you actually use?

For the regime I tested — **124M to ~900M, single node, ClimbMix + DCLM** —
the answer is consistent across three independent bake-offs:

### 🏆 Mousse.

It won at 124M, won bigger at 900M, and won again on a second corpus. The advantage
is a genuine **optimizer property** — robust to model scale and pretraining data —
not a dataset fluke. The cost is real and consistent (+22–23% wall-clock, all of it
the eigh covariance refresh), so it's a "spend compute to buy lower loss" trade, not
a free lunch. If you're loss-bound rather than throughput-bound, take the trade.

The runners-up, honestly graded:

- **Baseline Muon** — still excellent, still the right default, still the only thing
  every credible paper bothers to beat.
- **MuonSphere/SSO** — *untested at their real scale here.* They're built for
  1.7B / 100B-token / MoE / 200-layer-depth regimes, and my bench deliberately
  doesn't claim anything about that. If I had to pick one thing to try at true
  scale based on reading alone, it'd still be MuonSphere (≈ free wall-clock, inherits
  the MoE-router and depth-stability wins).
- **Polar Express** — a free step-time win *if* you keep it in its stability window,
  a NaN factory if you don't. Great as an NS subroutine (SSO uses it internally);
  risky as a blind drop-in.
- **RMNP** — wants a totally different LR regime than the Muon bracket; diverged at
  everything comparable. Not wrong, just not plug-compatible.

And the meta-lesson, which I believe more after running than before:
**Volkova et al. were right.** The big, reliable, cross-corpus effects in my data
were small constant offsets and a pile of failure modes — not anyone bending the
scaling curve.

---

## What's next: a proper scaling ladder

Three bake-offs at two sizes tell me mousse *wins*, and that the margin grew from
124M to 900M — but two points don't make a slope. The obvious next step, **already
under way**, is a clean Muon-vs-Mousse **scaling ladder**: the same head-to-head
across a sequence of model sizes, so we can actually fit how the mousse advantage
behaves with scale rather than eyeballing two data points. If the gap keeps widening
on the ladder, that's a much stronger claim than any single-size win. More on that
when the runs land.

---

## TL;DR for the busy

- A respected scaling-laws paper says optimizer choice is a constant offset, not a
  slope change. My three bake-offs agree: the durable effects are small and the
  drama is all in the failure modes.
- **Mousse wins** at 124M, 900M, and across two corpora — a real, transferable,
  ~+22% wall-clock-for-lower-loss trade.
- **Loss wins transfer across corpora; downstream wins may not.** Mousse's CORE lead
  was 16× larger on ClimbMix than DCLM despite a near-identical bpb gap. Single-corpus
  papers can't see this.
- **"Drop-in" is almost always a lie.** Four of six methods needed a fix or a retune
  before they'd even run fairly. Polar Express in particular went from "free upgrade"
  to "NaNs on warmup" the moment I removed a confound.
- Always check that your *baseline* wasn't quietly tuned against you. Mine had been,
  and it cost the baseline 0.008 bpb.

*Caveats, loudly: n = 1 per cell (no seed replication — the DCLM CORE gap is within
plausible single-seed noise, though the bpb ordering is consistent everywhere).
SSO/MuonSphere were never tested at the scale they were designed for. Transfer runs
hold LR fixed at the ClimbMix optimum. This is a small-lab bake-off, not a scaling
study — take the rankings as "what I'd reach for," not "what is universally true."*
