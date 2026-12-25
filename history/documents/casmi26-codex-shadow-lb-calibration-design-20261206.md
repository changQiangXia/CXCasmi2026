As requested, I used no shell, exec, or file-reading tools. The following is a build-ready design, not a claim that `scripts/eval_shadow_lb_calibration.py` has already run.

The central arithmetic is important:

\[
0.55-0.526=0.024=3.0\text{ total RR units over }N=125.
\]

If improvements come only from moving true candidates from Rank 2 to Rank 1, that requires **six net R2→R1 fixes**. Tail improvements at R3→R2 contribute only \(1/6\) RR each, so `0.55+` is a candidate-recovery and Rank-1 problem, not a “more tail reranking” problem.

# Part 1 — Shadow-LB Partial-Order Calibration

## 1. Formal historical partial order

Do not model the 17 LB scores with a regression. Treat them as a sparse set of observed inequalities on a common hidden test set.

A difference of `0.005` equals:

\[
0.005\times125=0.625\text{ RR units}.
\]

That is approximately:

- 1.25 net R2→R1 events, or
- 3.75 net R3→R2 events.

Because submissions are highly correlated and scores are rounded, `0.005` is an operational hard boundary, not a standalone significance test. Close edges must be confirmed with paired molecule-level replay.

### Complete ledger partition

| LB bucket | Members |
|---|---|
| `.526` | `S12b` |
| `.524` | `S2-v2`, `Omer-0524` |
| `.523` | `S1-v2` |
| `.522` | `S13b`, `kozy-0522`, `Pub-0522` |
| `.521` | `Pub-0521` |
| `.520` | `Pub-0520` |
| `.517` | `Base-0517` |
| `.514` | `S4-v3` |
| `.510` | `rank5+nlc`, `rank5` |
| `.507` | `S3-v3` |
| `.503` | `rank5+E2d7-both` |
| `.502` | `rank5+E2d7` |
| `.493` | `S11-v6` |
| `.483` | `S10-v6` |
| `.469` | `S7-v5` |
| `.464` | `S8-v5` |
| `.447` | `S9-v6` |

### Tier-1 hard inequalities

The main backbone is:

\[
\begin{aligned}
&\{S12b,\ Omer0524,\ S2v2,\ S1v2,\ S13b,\ Kozy0522,\\
&\quad Pub0522,\ Pub0521,\ Pub0520\}\\
&\qquad \succ S4v3
 \succ S3v3
 \succ S11v6
 \succ S10v6
 \succ S7v5
 \succ S8v5
 \succ S9v6.
\end{aligned}
\]

Important branch constraints:

\[
Base0517 \succ rank5 \approx rank5+nlc,
\]

\[
rank5 \succ rank5+E2d7\text{-}both
 \succ rank5+E2d7,
\]

\[
Base0517 \succ S3v3.
\]

The last constraint is essential because it catches evaluators that reward rank5 head preservation merely because its held-out paired MRR was `+0.01159`.

`S7 > S8` is a Tier-1 **boundary edge** at exactly `0.005`. Give it lower uncertainty tolerance than the stronger edges, but retain it: it is the direct one-knob BioPrior ablation.

### Tier-2 fine directional checks

Required fine constraints include:

\[
S12b \ge S2v2 \ge S1v2 \ge Pub0522/Pub0521 \ge Pub0520 \ge Base0517.
\]

Also:

- `Omer0524 > Kozy0522` (`0.002`)
- `Omer0524 > Pub0521`
- `S1v2 > S13b/Kozy/Pub0522` (`0.001`)
- `Pub0522 > Pub0521 > Pub0520`
- `Pub0520 > Base0517` (`0.003`)
- `Base0517 > S4v3` (`0.003`)
- `S4v3 > rank5` (`0.004`)
- `rank5 > S3v3` (`0.003`)
- `S3v3 > rank5+E2d7-both` (`0.004`)
- `rank5+E2d7-both > rank5+E2d7` (`0.001`)
- `S10v6 > S7v5 > S8v5` as replicated mechanism controls

Do not assert an order between equal-score variants such as `S2=Omer`, `S13b=Kozy=Pub0522`, or `rank5=rank5+nlc`.

---

## 2. Root-cause diagnosis of the CV-to-LB inversion

Let baseline and candidate submission ranks for molecule \(m\) be \(r_{b,m}\) and \(r_{f,m}\). Then:

\[
\Delta \mathrm{MRR}
=
\frac1N\sum_m
\left(
\frac{1}{r_{f,m}}-\frac{1}{r_{b,m}}
\right),
\]

with reciprocal rank zero when the true candidate is absent.

Relevant single-event contributions at \(N=125\) are:

| Transition | MRR contribution |
|---|---:|
| R2→R1 | `+0.00400` |
| R1→R2 | `-0.00400` |
| R3→R2 | `+0.00133` |
| R1→R3 | `-0.00667` |
| Rank 11→R1 | `+0.00727` |

Thus:

- A loss of `0.041` is `-5.125 RR units`, equivalent to roughly **10.25 pure R1→R2 errors**.
- A loss of `0.055` is roughly **13.75 pure R1→R2 errors**.
- `S7` versus Base is `0.048`, roughly **12 pure R1→R2 errors**.
- `S9` versus Base is `0.070`, roughly **17.5 pure R1→R2 errors**.
- The BioPrior loss of `0.005` is still equivalent to roughly **1.25 R2→R1 reversals**, enough to matter near the gold line.

### Why low `base_weight` passed locally

For the linear fusion

\[
s_f=w s_b+(1-w)s_a,
\]

a base Rank-1 molecule remains first only if its weighted base margin dominates every auxiliary-score reversal:

\[
w\,[s_b(y)-s_b(c)]
>
(1-w)\,[s_a(c)-s_a(y)].
\]

At `w=0.42..0.48`, this becomes:

\[
s_b(y)-s_b(c)
>
0.72\text{--}0.92\,
[s_a(c)-s_a(y)].
\]

On Cohort B, the base has MRR `0.91630`: 105/120 molecules are already Rank 1. Correct base winners generally have large margins, so a low base weight can still preserve them. This creates an illusion that `0.42–0.48` is safe.

On the hidden test, base MRR is `0.517`. Rank-1 margins are much smaller, more near-ties exist, and the true candidate is more often missing or weakly represented. The same low base weight then permits broad head changes.

The asymmetry is severe:

- Cohort B has only 15 molecules with Rank-1 headroom.
- S10’s CB Stage-B result of `0.93791` versus Base `0.91630` corresponds to only `+2.59 RR units` over 120 molecules.
- That apparent gain can be obtained from a handful of transitions among 15 molecules.
- On LB, a few independent R1→R2 losses offset all local gains and then reverse the aggregate sign.

The `0.94` local number must not be treated as a lower-noise version of `0.517`. It is a different rank-state distribution with almost no positive Rank-1 support.

### Error-correlation distortion

Low/base-weight fusion assumes the auxiliary channel supplies independent corrections. Locally, multiple channels share library construction, formula/adduct filtering, candidate normalization, and natural-product priors. Their errors can be positively correlated, especially among false library analogs.

A hostile rank-1 competitor can therefore receive:

- a high base score because it is structurally plausible, and
- a high auxiliary score because the same library/formula bias is present.

The ensemble then reinforces the error rather than cancelling it. This is why average local ensemble MRR does not transport to a weaker Rank-1 incumbent.

### Why rescue and BioPrior inverted

#### Recall Rescue / Top100 Rescue

A rescue can improve MRR only when:

1. the true candidate was absent from the original pool,
2. the rescue actually generates that exact candidate, and
3. it survives deduplication and final Top-25 truncation.

In local easy cohorts, most true candidates are already present. A “rescue gain” is often actually a reranking effect on existing candidates. On hidden test, adding many false candidates can:

- shift normalization,
- displace an existing true candidate from Top 25,
- amplify library-correlated false candidates,
- and create Rank-1 damage with no coverage benefit.

This explains why `Top100-Rescue + Dedup` looked strong while `S3/S4` underperformed, and why `S9`’s extra 25 candidates was catastrophic. The evaluator must score candidate inclusion, exact identity coverage, dedup survival, and post-truncation rank.

#### BioPrior

`S8` is the clean BioPrior ablation:

\[
S7=0.469,\qquad S7+0.07\ \text{MS2-gated Bio}=S8=0.464.
\]

The local NP-oriented Bio signal can reward chemically plausible natural-product analogs that do not correspond to the hidden experiment. MS2 gating does not solve domain shift: it ensures some MS2 evidence exists, not that the structural prior is correctly calibrated for that source, polarity, or candidate library.

Bio should be admitted only through a source-stratified, high-coverage gate whose incremental Rank-1 gain is separately positive.

---

## 3. Principled Shadow-LB evaluator

The evaluator must have two properties:

1. It never optimizes any coefficient against the 17 submission scores.
2. It reproduces the hidden-test rank state, rather than simply pooling local MRRs.

### Data panels

Use these panels independently:

| Panel | Primary use |
|---|---|
| `P_CB` | Actual V66AG candidates and `base_score`; exact weak/nonweak and public-policy replay |
| `P_HARD` | HardIso-timsTOF-500-v2; strict OOF ranking, source/polarity stress |
| `P_2K` | timsTOF-2000; larger-source transport and Wave-5/6 replay |
| `P_NP1500` | Candidate-pool and natural-product transfer |
| `P_NP250` | Missing-candidate hazard and truncation lockbox, not a continuous-score panel |

The script must refuse a replay if a required component or historical frozen score is absent. It may use a mechanism proxy on secondary panels, but must label it `MECHANISM_PROXY`, never `EXACT_REPLAY`.

### Base-anchor construction

Use a deterministic, frozen anchor score per panel:

- `P_CB`: actual `V66AG` `base_score`.
- `P_HARD`: strict OOF `base_oof_dreams34`.
- `P_2K`:
  \[
  b_m=\frac13\sum_{k\in\{D3,D4,D5\}}\tilde z_{m,k},
  \]
  where `z̃` is a per-molecule robust score transform.
- `P_NP1500`: `DreaMS-v3` as the anchor. Do not use `FRNet` in the anchor because `FRNet` is an experimental channel in S1/S13.
- Never use future labels, final known ranks, or another submission’s score as feature input.

For a component \(x\):

\[
\tilde z_m(x)
=
\frac{x-\operatorname{median}(x_m)}
{\operatorname{MAD}(x_m)/0.6745+\epsilon}.
\]

A constant channel becomes zero. All ties use deterministic candidate ID order.

### Constructing the test-like rank state

The local anchors are too strong. Correct this with **case weighting**, not score fitting.

Group molecules by:

- source panel,
- weak/nonweak,
- polarity,
- anchor-rank bin:
  \[
  \{1,2,3,4\text{–}5,6\text{–}10,11\text{–}25,\text{missing}\}.
  \]

Starting from source-balanced group masses \(U_g\), solve the maximum-entropy weights

\[
\min_w \sum_g w_g\log(w_g/U_g)
\]

subject to:

\[
\sum_g w_g=1,
\qquad
\sum_g w_g\,\mathrm{weight}(g)=0.675,
\]

\[
\sum_g w_g\,\overline{\mathrm{RR}}_g=0.517.
\]

This uses only the known baseline regime and weak prevalence. It never reads `S1...S13`, Tier-1 outcomes, or any submission’s LB score.

Acceptance requires effective sample size:

\[
\mathrm{ESS}=\frac1{\sum_m\tilde w_m^2}\ge100.
\]

If ESS falls below 100, the matched panel is too concentrated and is not trustworthy.

`P_CB` uses the exact Omer definition:

\[
\text{weak}=\text{pos-only}\land(\text{library\_max}<0.825).
\]

For `P_HARD` and `P_2K`, where `library_max` is unavailable, use `pos_only` only as a clearly labelled weak proxy. Never invent a missing `library_max`.

### Fixed headline score

For a replay \(r\), retain the vector

\[
\mathbf E_r=(E_r^{CB},E_r^{Hard},E_r^{2K},E_r^{NP1500}).
\]

The auxiliary headline may use equal panel weights:

\[
E_r=\frac14\sum_p E_r^p
\]

but acceptance is based on the source-vector, not the average alone. A policy that passes by winning one source and reversing another must fail.

`NP250` supplies hazard gates:

- `0.955` coverage: reference in another library,
- `0.971` coverage: structure in pool without reference,
- `0.396` Recall@25: structure removed from pool.

These panels force the evaluator to distinguish candidate recovery from reranking.

### Exact replay registry

Use per-molecule normalization and deterministic final `Top25` every time.

| Submission | Frozen replay order |
|---|---|
| `Base0517` | Sort `V66AG base_score` |
| `Pub0520` | V66AG + formula overlay + ICE+GL H1N1, Rank 1 unlocked |
| `Pub0521` | V66AG + formula overlay + ICE+GL AS355, Rank 1 unlocked |
| `Pub0522` | V66AG + overlay + ICE+GL H1N1, `FUSE_KEEP1=True`, all molecules |
| `Omer0524` | If exact weak: pure V66AG. Else: overlay + AN2 + ICE+GL AS355 Rank 1 unlocked + dual-mode mass sync |
| `Kozy0522` | Same as Omer, but lock Rank 1 inside ICE+GL on nonweak |
| `S1v2` | Base → Pure-MS2 FRNet with Rank 1 unlocked → Top-10 Frechet → T5 analog → TailLock 11–25 |
| `S2v2` | Base → five-fold DreaMS-v2 → gated BioPrior → LGB/SetMLP/linear Fréchet family → T5 analog → TailLock 11–25 |
| `S3v3` | Super0521 → DreaMS-v3/v2 → NP1500-L1 → gated Bio → Top100 rescue + canonical dedup → `base_weight=0.35` → Top25 |
| `S4v3` | Pure-MS2 base → DreaMS-v3/v2 → NP1500-L1 → Top100 rescue + dedup → `base_weight=0.35` → Top25 |
| `S7v5` | Wave-5 six channels: FLARE-v1, DreaMS-v5-GINE, v3, v4, phys, adduct-SMARTS → `base_weight=0.42` → Rank 1 unlocked → Top25 |
| `S8v5` | S7 order, then `+0.07 × MS2-gated Bio`, refusion, Top25 |
| `S10v6` | Frozen Wave-6 seven-channel manifest containing FLARE-v2-Large; fortress Pure-MS2 head → `base_weight=0.48` → Rank1 unlocked → Top25 |
| `S11v6` | Frozen Wave-6 seven-channel manifest → source-stratified recall rescue → ACR Class-3 → `base_weight=0.48` → Top25 |
| `S12b` | S2-v2 score as base; continuous-base FLARE-v1/v2(120p) consensus residual; only candidates currently in R2–10; require `library_max>=0.825`, `alpha<=0.15`, `disp<=2`; KEEP1; TailLock 11–25 |
| `S13b` | Pub0522 score as base; FRNet+FLARE R2–10 safe residual; KEEP1; TailLock; if continuous base scores absent, use exact uniform log-rank prior fallback |
| `S9v6` | Wave-6 score → add Top-25 reference-normalized rescue, maximum +25 candidates → two-isomer tanh transform with `tau=0.75`, `pen=0.30` → dedup → Top25 |
| `rank5` family | Prefer frozen historical candidate-score artifacts. Otherwise preserve V66AG Top-5 before VT, then apply the specified neutral-loss or Engine-2 tail reranker. Treat as negative controls, not mechanisms to imitate |

The exact Wave-6 seven-channel list must come from a versioned replay manifest. Inferring it from prose is not an exact replay.

### Metrics

For each molecule and replay:

- `MRR = 1/rank` for rank 1–25, else zero.
- Rank 1 gain:
  \[
  G_1=\mathbb E[I(r_b>1,r_f=1)].
  \]
- Rank 1 harm:
  \[
  H_1=\mathbb E[I(r_b=1,r_f>1)].
  \]
- Rank 1 net:
  \[
  \Delta_1=G_1-H_1.
  \]
- Rank 1 swap precision:
  \[
  P_1=\frac{G_1}{G_1+H_1}.
  \]
- Ranks 2–10 lift:
  \[
  \Delta_{2:10}
  =
  \frac1N\sum_m
  \left[g(r_{f,m})-g(r_{b,m})\right],
  \]
  where `g(r)=1/r` only for `2 <= r <= 10`.
- Separate Ranks 11–25 lift.
- Exact Rank-25 recall and missing-candidate recall.
- Candidate-injection count, dedup loss, and true candidate evicted from Top25.
- Weak and nonweak versions of all metrics.
- Paired bootstrap by molecule/spectrum, using the same resample for both policies.

### Calibration metrics

Let \(E_r\) be the frozen Shadow-LB score.

Tier-1 pairwise concordance:

\[
C_1=
\frac{
\sum_{(a,b)\in E_1}
I(E_a>E_b)
}{|E_1|}.
\]

Tier-2 concordance \(C_2\) is defined identically on fine edges.

Also compute:

- Kendall \(\tau_b\) across all unique ledger nodes,
- Spearman \(\rho\),
- leave-one-source-out Kendall and Spearman,
- paired sign stability for each edge under molecule bootstrap.

### Hard failure traps the validator must catch

1. **Base identity trap**  
   `Base0517` replay must equal the constructed anchor exactly.

2. **Easy-stage illusion**  
   A replay cannot be accepted from `CB_stage_b ≈ 0.94`; only end-to-end Top-25 MRR with missing candidates included is valid.

3. **Rank5 inversion**  
   Any evaluator ranking `rank5` or `rank5+nlc` above Base0517 fails, despite its local `+0.01159`.

4. **Low-base-weight trap**  
   Any evaluator selecting `S3/S4/S10` over `S1/S2/S12b` due Stage-B performance fails.

5. **S3/S4 ordering trap**  
   An aux-rich replay that ranks `S3` above `S4` must fail; the hidden result is `0.507 < 0.514`.

6. **BioPrior trap**  
   `S8 > S7` fails. MS2-gated Bio cannot receive credit merely because its average prediction looks plausible.

7. **Rescue/truncation trap**  
   Adding candidates after dedup and then truncating to Top25 must be replayed exactly. A rescue cannot receive credit when the true candidate was already present.

8. **S9 catastrophe**  
   Any evaluator ranking the `+25` candidate injection plus two-isomer transform above the Wave-6 frontier fails.

9. **Omer/Kozy stratum trap**  
   The evaluator must reproduce `Omer > Kozy`; exact weak rollback must outperform the nonweak Rank-1 lock.

10. **Monotone-transform invariance**  
    Applying any strictly increasing within-molecule score transform must not change ranks or shadow metrics.

11. **Randomized null**  
    Permuting auxiliary scores among candidates within each molecule must produce zero expected benefit. Systematic improvement indicates leakage.

12. **Missingness honesty**  
    Deleting the true candidate must set its reciprocal rank to zero. No positive credit is permitted unless a real candidate generator emits that exact identity.

---

## 4. Strict “CALIBRATED & TRUSTWORTHY” criteria

The script may emit `CALIBRATED_AND_TRUSTWORTHY` only if every condition passes.

| Gate | Required result |
|---|---|
| Integrity | Frozen data, policy, feature manifests and fold hashes |
| Leakage | No molecule, spectrum, or candidate identity crosses folds |
| Anchor strength | Calibrated anchor MRR `0.517 ± 0.003` |
| Weak prevalence | `0.675 ± 0.010` where exact; reported separately where proxy |
| Effective sample | `ESS >= 100` in every headline panel |
| Scoring | Exact Top-25, dedup, ties, missing-candidate handling |
| Tier-1 concordance | `C1 = 1.000` |
| Tier-2 concordance | `C2 >= 0.85` |
| Kendall | \(\tau_b \ge 0.75\) |
| Spearman | \(\rho \ge 0.85\) |
| Leave-one-source-out | \(\tau_b \ge 0.65\), and no Tier-1 edge reversal |
| Bootstrap sign stability | `>= 0.95` for strong edges; `>= 0.90` for `S7>S8` boundary |
| Base-relative directions | All edges with historical delta `>=0.005` have correct sign |
| R1 decomposition | No policy can pass on tail gain while hiding R1 harm |
| Hard traps | `12/12` pass |
| NP250 hazard | No rescue benefit claimed without candidate recovery |
| Freeze discipline | One-shot frozen run; no post-result tuning |
| Replay support | Tier-1 edges have at least three-source or exact-CB support |

After seeing the report, changing panel weights, score transforms, or acceptance thresholds invalidates the calibration claim. A failed version becomes a development experiment and needs a genuinely untouched future LB milestone before it can be called trustworthy.

# Part 2 — Five-item strategy agenda after calibration passes

Public `0.524`, Kozy `0.522`, and `S12b=0.526` reveal distinct mechanisms:

- Omer gains approximately `+0.007` overall by changing only the `32.5%` nonweak stratum.
- S12b gains `+0.009` through S2 + safe FLARE residual, without public overlay or STRAT.
- These mechanisms are potentially complementary, but they overlap in the high-library, R2–10 region. Their gains cannot simply be added.

An optimistic disjoint upper bound for Omer plus S12b is roughly:

\[
0.517+0.007+0.009=0.533,
\]

before interaction losses. Reaching `0.55+` therefore still needs approximately `+0.017`, most likely from genuine candidate recovery and additional Rank-1 fixes.

## 1. Certify and freeze Shadow-LB v1

Run `scripts/eval_shadow_lb_calibration.py` once with the complete ledger. The decision is binary:

- **PASS:** freeze the panel and permit new candidate design.
- **FAIL:** no strategy stacking; diagnose which rank-state mechanism is misrepresented.

Required tests before proceeding:

- `S12b > S2 > S1 > Pub0521 > Base`
- `Omer > Kozy >` Base
- `S4 > S3`
- `S10 > S7 > S8`
- Base `> rank5`
- S9 remains last
- all 12 hard traps pass
- exact weak/nonweak and R1 gain/harm agreement

No new LB-guided coefficient sweep.

## 2. Run a 2×2 structural-complementarity experiment

Do not submit a naïve S12b/Omer stack. Evaluate the interaction:

| Arm | Public nonweak modules | S2/FLARE safe residual | Meaning |
|---|---|---|---|
| A00 | No | No | V66AG Base |
| A10 | Yes | No | Omer-like |
| A01 | No | Yes | S12b-like |
| A11 | Yes | Yes | Integrated candidate |

Also evaluate both replay orders:

- public modules first, then safe residual;
- S2/FLARE first, then public nonweak modules.

Exact Shadow-LB test:

\[
I=(E_{11}-E_{10})-(E_{01}-E_{00}).
\]

Promote A11 only if:

- paired bootstrap lower bound for \(I\) is positive,
- it beats both A10 and A01 overall,
- weak remains at V66AG unless separately proven,
- R1 harm does not increase,
- and both top-level Public/CB and Hard/tims transport tests agree.

## 3. Separate Rank-1 policy from tail policy

Test three head regimes on the integrated model:

1. Omer-style Rank-1 unlocked on nonweak.
2. Kozy-style nonweak Rank-1 lock.
3. S12b-style KEEP1 with changes only in Ranks 2–10.

The required Shadow-LB checks are:

- Omer-like beats Kozy-like.
- Weak stratum receives no head perturbation.
- Nonweak Rank-1 gains exceed Rank-1 harms.
- Tail safe residual contributes independently after the head policy is fixed.
- R11–25 TailLock prevents amplification from candidate normalization.

The most promising integrated architecture is:

\[
\boxed{
\text{weak: V66AG fallback}
+
\text{nonweak: public head/tail evidence}
+
\text{KEEP1 safe residual in R2–10}
}
\]

## 4. Rebuild candidate rescue as a coverage model

The old Top100/+25 rescue strategy is disqualified as a default. Replace it with a candidate-inclusion model that predicts whether a proposed identity should enter the final candidate pool.

Training plan:

- Frozen chemical/graph embeddings suitable for RTX 4080 mixed precision.
- Grouped five-fold OOF by molecule and source.
- Three seeds.
- Small heads rather than retraining the full encoders: LightGBM plus a 2–4 layer SetMLP.
- Candidate-generation labels trained with positive-unlabelled logic.
- No FPNet retraining; AlexChilton’s arms already show repeated FPNet retraining loses `0.013–0.024`.

Shadow-LB acceptance:

- Exact Recall@25 gain on the NP250 structure-removed panel.
- No MRR loss on complete-pool panels.
- No true candidate loss after dedup and Top-25 truncation.
- No benefit credited when the true candidate was already present.
- S9’s injection catastrophe remains detected.
- BioPrior accepted only if its incremental source-stratified gate is positive.

## 5. Train the gold candidate and submit a two-arm portfolio

RTX 4080 sequence:

1. **No GPU:** certification and A00/A01/A10/A11 replay.
2. **GPU day 1:** train a 5-fold × 3-seed pairwise/set ranker on frozen OOF representations.
3. **GPU day 2:** train the missing-candidate/inclusion head and evaluate coverage/truncation.
4. **GPU day 3:** calibrate only the candidate head, not broad global channel weights. Keep `NEURAL_WEIGHT`, `w_top`, cross-channel Top-2 swaps, and low `base_weight` inside their known failure regions.
5. **Final validation:** run outer-source holdouts and all Shadow-LB gates. No architecture changes after the final freeze.

Submission portfolio:

- **Overall candidate:** A11 integrated model—nonweak public evidence plus S12b-style protected residual—only if interaction and Shadow-LB gates pass.
- **Pure-MS2 hedge:** start from the proven `S1-v2` pure-MS2 head rather than the low-base-weight S3/S4 rescue pipeline. Add only the S12b KEEP1/TailLock safe-residual mechanism when it survives pure-MS2 replay.

The gold-path objective should be explicit: achieve at least six net R2→R1 fixes beyond `0.526`, or recover equivalent missing Rank-1 candidates. More tail-only tuning cannot plausibly close the `3.0 RR-unit` gap to `0.55`.