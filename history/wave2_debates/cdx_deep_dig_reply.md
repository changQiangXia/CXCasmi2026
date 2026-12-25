No live `cdx` agent exists in this thread (only `/root`), so I've folded the adversarial-referee role into this analysis. Everything below is reasoned strictly from your inlined forensics; no shell, no web, no third-party weights.

## 0. The one number that decides everything before any other analysis

From `ishankarnick`'s quote, the **non-weak rank-2 bucket holds ~10% of total score**. The entire decomposition hinges on the metric's rank-2 weight `w2`:

- If `w2 ≈ 0.5` (a `1/rank`-style metric), ~10% of test molecules sit at rank 2, and the reorderable mass is ≈ **0.05 points**. Adjudication (your option A) can then plausibly explain `heliosli`'s whole `+0.010`.
- If `w2 ≈ 0.1`, rank-2 mass is ≈ **0.01 points**, and `heliosli`'s jump *cannot* come from re-ranking — it must be retrieval/absent recovery, which reframes the entire campaign.

Verify the official metric's position weights in five minutes. I'll use `w2 ≈ 0.5` below and flag where the conclusion flips.

---

## 1. Structural autopsy of `0.531 → 0.541 → 0.578`

### The tie mass is the strongest single fact
1328 teams tied at exactly `0.531`; `cosmorin`'s 8-architecture R2-25 stack moved `+0.001`; your two S35 variants (differing by an entire model) both moved `< +0.001`. Three independent models, zero movement. This is near-proof that **the shared candidate layer is saturated for everyone at 0.531**, and your own law #2 (排序层提升不体现在指标) is the dominant mechanism, not merely a broken ruler. The `0.531` tie also implies the public method is nearly deterministic — the only escape is differential candidate/adjudication work, exactly where `heliosli` went.

### Where the next `+0.010` to `+0.025` lives (bounds, ±50% until the ruler measures them)

| Lever | Mechanism | Available mass (points) | Realistic capture | Live LB est. |
|---|---|---|---|---|
| A. Non-weak rank-2 duels | Flip covered rank-2 → rank-1 via gated judge (GP1/J2P-style) | 0.03–0.06 | 25–40% | **+0.008…+0.024** |
| B. Weak-**absent** retrieval | Truth missing from slate; CV-JOINT/NPDB/de novo inserts it | 0.06–0.16 | 10–20% | **+0.006…+0.025** |
| C. ICE-covered arm-B | Unlock the coded C2 scorer on the ~360 locked molecules | small | 5–12% swaps | **+0.003…+0.008** |
| D. Class-1 exactness | In-train structures via exact `train.parquet` retrieval | 0.05–0.20 (if Class-1 = 10–30%) | 30–50% | **+0.005…+0.020** |
| E. Formula-rank-1 recovery | Fix wrong upstream formula (truth excluded from isomer slate) | 0.005–0.02 | 30–50% | **+0.005…+0.015** |
| F. UNIQ multi-spectrum aggregation | 6 spectra per molecule must agree; global consistency | small | — | **+0.002…+0.008** |
| G. Architecture-as-judge | RegioSlate reranker | overlaps A/C | — | +0.005…+0.012 conditional |
| H. 0.825-boundary arbitrage | Recalibrated library matcher moves molecules across the weak boundary | small | — | +0.002…+0.006 |

The first `+0.010` is roughly **60% A+C, 40% B**. The next `+0.015` is **B+D+E**. `0.578` is not reachable by A–H alone at central estimates — it needs B maxed out *plus* candidate coverage we may not hold. Naively summing gives ~+0.06, which overstates because A/C/D overlap.

### Three autopsy findings that challenge your framing

1. **The `Regio-XL → +0.010` attribution is weak, not a crown jewel.** Training took 12.3h, but the LB jump came 6h50m after the *ckpt upload*. An upload is hosting, not deployment; the jump at 22:55 is most plausibly the **whole Dec-9 stack** (GP1/M5/J2P + CV-JOINT + RR-v3, with Regio-XL as the new reranker inside it). Cargo-culting the 61M-param model is the highest-cost, most-correlated-with-error move; stealing the *gating structure* is the cheap move.

2. **V12-XL's `+0.0253 → +0.000` has three explanations, and you only tested one.** (a) Ruler mismatch; (b) candidate-layer saturation — its flips land in weak (STRAT-reverted) or below C2's cap; (c) **duel dilution — V12-XL is buried at `w=0.50` inside a 5-model `e160`, so it votes but never wins rank-1.** Test (c) offline in minutes: count how often V12-XL's own top-1 differs from the final rank-1 in `submission_pre_overlay.csv`, and on the ruler how often V12-XL was right when it lost the duel. If (c) is real, the fix is an adjudication head that lets V12-XL *duel*, not a bigger model.

3. **`weak` is two buckets and STRAT is probably right to suppress re-ranking on both, but wrong to treat them identically for strategy.** `weak-present` truths are already rank-1 (nothing to re-rank); `weak-absent` truths need *new candidates*. The present/absent split inside `ishankarnick`'s probes is the most decision-relevant number in your entire brief and you didn't extract it. Also note arm-a's `+0.004` proves there's a fixable *wrong-rank-1* mass even in the ICE-blind slice — so "weak is dead" is only true for the rank-2–25 tail, not for rank-1 overturns.

### Why #1 is 0.578 — ranked priors (assumption-laden, honest about it)

The tie at exactly `0.578` between two teams with 355–386 submissions, with #3 at `0.575`, is strong evidence of a **shared discrete lever**, not independent convergence on a magic scorer. My prior weights:

- **Candidate coverage / upgraded upstream (35%).** `0.541 → 0.578` is +0.037 — bigger than the entire observed overnight jump. A wider universe (commercial NP DBs, UltraMS-tier high-res libraries, massive synthetic enumeration) moves the frontier. This is the scary possibility for us: under strict zero-NIST and no licensed DBs, our ceiling may genuinely be below theirs. **Check the rules before budgeting for 0.578.**
- **Class-1 exactness (25%).** `rr_v3`'s −0.34 SD finding proves the test has a meaningful in-train slice. Everyone else *debiases against* in-train structures; a dedicated Class-1 detector + exact `train.parquet` retrieval converts the bias into points. This is the single most under-acknowledged lever in your analysis.
- **UNIQ/multi-spectrum aggregation (15%).** Regio-XL's `max_specs=6` hints the test carries up to 6 spectra per molecule; if the metric is per-unique-molecule, all spectra must agree and global consistency is a free ensemble.
- **Formula-rank-1 recovery (10%), custom domain-adapted matcher (10%), de novo quality (5%).**

Your "radioactive V66AG/Outer[7]" assumption is also untested: the 0.510 crash was never audited for serialization/leak/scale bugs vs intrinsic weakness. A 2-hour diff/unit-test could resurrect your upstream, which is where the leaders' gap appears to live.

---

## 2. Dissecting `heliosli`

**What explains the +0.010 (worth copying, cheap to medium):**
- `GP1` gating on the bottom-30% slice (22% rank-1 accuracy there vs 56% elsewhere) + `J2` chemistry-prior judge — this is adjudication mass A.
- `CV-JOINT` full-universe retrieval with margin-threshold insertion (`≥2.66` replace, `≥0.58` insert at rank-2) — this is weak-absent mass B, and the most plausible single driver of the jump.
- `TEST_ADDUCTS` filter (drop 13% dimers absent from test) — trivial correctness win, copy it.

**Moderate EV:** Regio-XL as the *reranker* inside the gate; the absent head as a *flag* for triggering retrieval/de novo (its `tpr@1% = 0.17` is far too weak to trust for swapping).

**Traps / low EV for us:**
- `PX v2`'s antisymmetric pairwise comparator and `N_ABS=16` tokens: cost ∝ candidates² × spectra × peaks, marginal at our scale.
- `FRIGID + E1` 7.6h on a single T4: budget-risky; restrict to a flagged-absent subset only.
- `RR-v3`'s `decoy_pop="spectra"`: leak risk if misconfigured — candidates with known spectra create a `has-spectra` shortcut.
- Blindly applying the in-train debias: it protects Class-1 but throws away the Class-1 *harvest*.

**If we train RegioSlate-XL on the RTX 4080 (32 GB) — exact failure modes:**
1. Train/infer slate-size mismatch (top-16 in training, top-100 at inference) — use set-pooling, not positional attention, plus masks.
2. `has-spectra` decoy shortcut — exclude any candidate with known spectra, or stay 0%-leak.
3. In-train DB bias in the discriminator — balance positives/negatives across DBs; track `in_train` flags.
4. Absent-head false positives — use as veto/flag only, never as a swapper.
5. Permutation invariance of the candidate set — plain transformer over slate order will overfit ordering.
6. 2×T4 latency — 61M params are fine, but 192×40×14 cross-attention over 6 spectra × ~20 candidates will strain 16 GB T4s; **precompute frozen encoder features offline and ship them as a Kaggle dataset**, running only the small head at inference.
7. `tb_npex mrr=0.2777, t1=0.125` — unexplained-peak-heavy molecules remain nearly unsolved; set expectations, don't let them burn the whole budget.

**Can we build it on V12-XL + V14-Depth3 without repeating V13's 0.161?** Yes, and this is the one place where we're genuinely ahead of `heliosli`: our 274,195-mol exact-mass fragment tables (20ch / 28ch) are richer than his 14-channel adduct bridge. V13 died from **unconstrained blind Peak↔Atom attention with no mass inductive bias**. The fix: freeze V12/V14 encoders, use cached fragment tables as a *hard attention bias* (`share`/`cut_in`/`cut_out`), and train only a 2-layer peak-slate + 3-layer cand-set + absent head. Phase-0 (<2h, 10% subsample): **KILL if ΔMRR < +0.008 over V12-XL solo, or shuffle-collapse < 60% of the gain, or absent-AUROC < 0.65.** Expect 2–4h/epoch on the 4080 with checkpointing, batch 4–8, slate ≤16.

---

## 3. Fix the ruler first — hard spec

Build a ~1,000–1,500-molecule mimic set: 30–40% Class-1 (structure in `train.parquet`), 35–45% Class-2 (unseen DB structures), 15–25% Class-3 (truth excluded from every candidate pool). Run the *actual* V66AG/sanpier candidate generation on it so `weak` flags use real lib scores at the real 0.825 boundary, not proxies.

Fidelity gates (hard numbers, all CPU):
- Reproduce arm-a `+0.004` within ±0.002.
- Weak rank-2–25 tail ≤ 0.003; non-weak rank-2 share ∈ [0.08, 0.14].
- S35a/b ensembles ≈ 0.531 ± 0.003 locally, and V12-XL's delta *inside the S35 stack* < 0.0015.
- `weak`/covered split must match the `lib_max ≥ 0.825` census from your own submission CSVs.

Output a per-molecule **flip ledger** (slice × current rank-1 × V12/V14 preference × truth), so every future gain is attributable to a slice and can't fool you again. Zero-leak: ruler structures excluded from all training folds; fragment tables are formula physics, safe; never backprop on the ruler. **No GPU run over 2 hours until this passes.**

---

## 4. S37 portfolio (ranked by EV / risk / cost)

| # | Campaign | Est. live gain | Risk | Cost |
|---|---|---|---|---|
| C1 | Locked-levers adjudicator (arm-B + duel judge + P1_LOW gating) | +0.005…+0.012 | low | 1–2 days |
| C2 | Recall & class-split overhaul (formula fix, Class-1 exact, wider DBs, de novo subset, UNIQ aggregation) | +0.010…+0.025 | med | 3–7 days |
| C4 | 0.825-boundary / matcher calibration | +0.002…+0.006 | low | 2–3 days |
| C3 | RegioSlate-XL head on frozen V12/V14 | +0.005…+0.012 | med-high | 3–5 days |

**C1 — Locked-Levers Adjudicator.** *Mechanism:* feature table (lib_max, V12/V14 scores, agreement, gap, adduct chemistry, in-train flag) → lightweight judge that swaps rank-1 only in ICE-covered + non-weak low-confidence slices, and un-locks the already-coded arm-B. *Why it escapes the trap:* it's targeted rank-1 overturns on exactly the slices holding the 0.10 rank-2 mass — no new candidate universe, no 8-model stack. *Phase-0 (<2h, CPU):* simulate arm-B on the ruler + measure V12/V14 duel-win precision. **KILL if simulated net < +0.005 ruler.** *2×T4:* CPU-only judge, <1h — trivially compliant.

**C2 — Recall & Class-Split Overhaul.** *Mechanism:* four independent sub-arms — (i) formula-rank-1 recovery, (ii) Class-1 exact retrieval with an in-train detector, (iii) weak-absent recovery via wider DB union + FRIGID de novo on a flagged subset only, (iv) post-UNIQ global agreement across the ~6 spectra per molecule. *Why it escapes:* adds missing-truth mass (B/D/E/F), the only path toward 0.55+, and plausibly the leaders' lever. *Phase-0 (<2h, CPU):* census on ruler + our CSVs of weak-absent mass, formula-error rate, Class-1 miss rate, UNIQ disagreement rate. **KILL each sub-arm whose mass < 0.003 points; KILL the FRIGID arm if absent-mass < 8%.** *2×T4:* retrieval CPU-parallel 2–4h + FRIGID ≤4h on the subset — compliant with ~1h margin.

**C4 — Boundary Arbitrage.** *Mechanism:* retrain/calibrate library matching with instrument-specific noise (timsTOF/Orbitrap/QTOF) so molecules just below 0.825 with real matches cross into covered, where rank-2 mass lives. *Why it escapes:* the 0.825 partition is an artifact; moving it is a zero-new-model gain. *Phase-0 (<1h, CPU):* census of the [0.78, 0.84] band. **KILL if band < 5% of test or its top-1 already > 90%.** *2×T4:* <2h CPU.

**C3 — RegioSlate-XL Head.** *Mechanism:* peak-slate + cand-set + absent head over frozen V12/V14 fragment tables (section 2). *Why it escapes:* better judge than scalar blending on the reorderable mass A/C. *Phase-0:* the 2h head-only gate above. **KILL if ΔMRV < +0.008, shuffle-collapse < 60%, absent-AUROC < 0.65.** *2×T4:* head-only ≤3h with precomputed features shipped as a dataset — benchmark gate before submission.

**Sequencing:** P0.1 ruler gate blocks everything → ship **C1 first** (cheapest, fastest LB signal, consumes one of your 5/5 slots as a falsification probe) → run C2's CPU arms in parallel → C4 as a sidecar → C3 only if the ruler shows reorderable mass C1 hasn't captured. Every submission slot must carry one logged, falsifiable delta — no more 8-model stacks.

**What I'd kill today:** the assumption that Regio-XL explains the jump, the assumption that V12-XL's zero is purely a ruler problem, the assumption that STRAT's weak-revert is safe *and* that it's costing us (it isn't, mostly), the "V66AG is radioactive" belief, and the framing of in-train bias as a bug rather than a Class-1 harvest. The single highest-value five-minute action remains verifying `w2`, because if it's 0.1 instead of 0.5, the entire campaign shifts from adjudication to retrieval and `heliosli`'s jump proves it for us.