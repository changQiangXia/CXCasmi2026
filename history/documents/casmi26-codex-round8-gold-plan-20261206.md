# Next 7-Day Gold Plan — Waves 11–13

## Executive verdict

`S17-v10` is not yet a measured champion. Its planning anchor is **0.536 central**, with a plausible **0.534–0.539** if D2/long transfer normally and **0.529–0.543** under normal transfer uncertainty. The [Round-7b audit](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-round7b-delta-signoff-20261206.md:1) supports deployment, not the claimed 0.550.

To go from 0.536 to 0.550:

- Across roughly 400 hidden molecules, that is **5.6 total reciprocal-rank units**.
- Equivalent to 5.6 outside→Rank-1 rescues, 11.2 Rank-2→Rank-1 fixes, or a mixture.
- On the ~125-molecule public LB, it is only 1.75 RR units, approximately 3.5 clean Rank-2→Rank-1 improvements. Differences below ±0.004 are effectively one molecule.

I would currently estimate:

- **P(final ≥0.540): roughly 55–65%**, conditional on S17 scoring near expectation.
- **P(final ≥0.550): roughly 25–35%**, and only if at least three independent mechanisms transfer.
- A 0.550 result should be treated as the upper quartile, not the central forecast.

Four premises need correction before allocating time:

1. The test set is not “35% negative-only.” From the actual 400-molecule visible schema:
   - **27/400 = 6.75%** are negative-only.
   - **34/400 = 8.5%** have no `[M+H]+`.
   - **142/400 = 35.5%** contain at least one non-`[M+H]+` acquisition, but most also contain `[M+H]+`.
   - ICEBERG/GLACIER support positive `[M+H]+` and `[M+Na]+`; only **29/400 = 7.25%** lack both. The 35.5% figure is an acquisition-share statement, not a molecule-level blind spot.

2. S2-v2 is not feature-starved. Its [manifest](/root/autodl-tmp/enveda-casmi-2026/models/s2_v2_dreams_apex/manifest.json:1) contains 108 query-relative features including mass error, ICE/GL, fragment explained shares, DreaMS, formula consensus, and popularity features. An explicit formula-feature ablation was slightly negative: **−0.00037 all**, **−0.00042 disjoint** in the [ablation report](/root/autodl-tmp/enveda-casmi-2026/experiments/s1-s2-v2-ablation/report.json:1).

3. Raw N34-A/AN2 is already falsified globally. The Dec-6 “analog insert everywhere” notebook scored **0.522 versus its 0.524 parent**. Our existing T5 rescue is more conservative and MS2-verified in [analog_rescue_v2.py](/root/autodl-tmp/enveda-casmi-2026/src/analog_rescue_v2.py:1).

4. FCLC and the public All-Adduct simulator are unmeasured hypotheses. Their captured notebooks contain source but no stored execution outputs or scored result. They should not outrank mechanisms with existing local evidence.

---

## 1. Error budget after S17

Hidden class frequencies are unavailable, so the class table must be a normalized planning scenario, not a claimed label split. Using a central S17 score of **0.536** and shares of 25/35/20/20 gives a coherent error budget:

| Stratum | Planning share | Conditional MRR | Score contribution | MRR loss | Share of 0.464 loss |
|---|---:|---:|---:|---:|---:|
| Class 1 — public spectra/library | 25% | 0.930 | 0.233 | **0.018** | 3.8% |
| Class 2 — PubChem/COCONUT, no spectra | 35% | 0.619 | 0.217 | **0.133** | 28.7% |
| Class 3a — expanded PubChem, absent from pool | 20% | 0.350 | 0.070 | **0.130** | 28.0% |
| Class 3b — VT/analog/generative only | 20% | 0.085 | 0.017 | **0.183** | 39.5% |
| **Total** | **100%** |  | **0.536** | **0.464** | **100%** |

The strategic consequence:

- **Class 1 is not where Gold is lost.** Keep the 0.90 library guard and spend essentially no new model budget there.
- **Class 2 plus Class 3a account for about 57% of the loss.** This is the tractable region: candidate survival, corrected identities, PubChem union, and same-formula challengers.
- **Class 3b likely accounts for the largest single loss but has the worst tractability.** Public fold-safe Class-3 analog generation reached the truth only 4.5% of the time, placed it at median sibling rank 25, and never at rank 1 in 11 hits. Do not fund another broad generated-candidate expansion in the final week.

The rank-state budget is equally important. A planning-consistent state after S17 is approximately:

| State | Mass | Current RR contribution |
|---|---:|---:|
| Truth at Rank 1 | 46% | 0.460 |
| Truth in pool at Ranks 2–25 | 21%, mean RR ≈0.362 | 0.076 |
| Truth absent from Top-25 | 33% | 0.000 |
| **Total** | **100%** | **0.536** |

The public Shadow-LB anchor originally estimated **44% Rank-1 / 21% in-pool non-R1 / 35% absent** for S12b. S17 should move a small fraction of that missing mass, not eliminate it.

The NP250 evidence is concrete in the [survival report](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/np250_survival_funnel_report.json:1): Top-25 contains 200/250 truths, Top-100 contains 230/250. The fp-only gap includes **0.1803 at Ranks 2–5**, **0.1051 at Ranks 6–25**, and **0.1200 at Ranks 26–100**. Candidate survival and Rank-2→Rank-1 correction therefore dominate another global score blend.

### Negative-mode and nonstandard-adduct budget

| Slice | Molecules | Share | Interpretation |
|---|---:|---:|---|
| `[M+H]+` present | 366 | 91.5% | Most positive-mode molecules |
| Any non-`[M+H]+` acquisition | 142 | 35.5% | Mostly mixed-adduct, not blind |
| Multiple adducts | 108 | 27.0% | Multi-adduct consensus opportunity |
| Negative mode anywhere | 124 | 31.0% | Usually dual-polarity |
| Negative-only | 27 | 6.75% | True polarity specialist slice |
| No `[M+H]+` | 34 | 8.5% | Broad “no standard positive adduct” slice |
| No `[M+H]+` and no `[M+Na]+` | 29 | 7.25% | ICEBERG/GLACIER truly uncovered |

If a negative/all-adduct expert improves conditional MRR by 0.30 on the 34 no-`[M+H]+` molecules, the total MRR ceiling is only:

```text
34/400 × 0.30 = 0.0255
```

A realistic 20–35% capture of that opportunity is **+0.005 to +0.009**, overlapping Class 2/3a rather than adding on top. This is worth doing only after a cheap no-standard-adduct gate passes.

---

## 2. Ranked Top-6 hypotheses

Ranking uses risk-adjusted marginal LB gain per queue-hour:

```text
central marginal ΔLB × transfer probability / (wall hours × risk multiplier)
```

All gains below are marginal to S17-v10 and are not additive.

| Rank | Hypothesis | Central marginal ΔLB | Transfer probability | Compute | Risk-adjusted return |
|---:|---|---:|---:|---:|---:|
| **1** | **H4s — candidate survival + cross-fitted same-formula challenger** | **+0.004–0.009** | 0.45–0.55 | 4–8 CPU h | Highest |
| **2** | **H5 — corrected pool identities + PubChem family union** | **0.000–0.004** | 0.45–0.60 | 1–3 CPU h | High, low-risk prerequisite |
| **3** | **H1 — scale two diverse spectrum-candidate models at 100k steps** | **+0.003–0.010** | 0.35–0.50 | 8–14 GPU h | High ceiling |
| **4** | **H3 — FCLC only; reject raw AN2 and do not blindly port STRAT** | **0.000–0.003** | 0.25–0.35 | 4–8 h plus T4 |
| **5** | **H2 — all-adduct/negative forward simulator** | **+0.002–0.008** | 0.20–0.35 | 18–30 GPU h | Lower ROI |
| **6** | **H6 — conditional Dual-FIORA graft onto S17** | Conditional on S16 | Not estimable yet | 2–4 h plus T4 | Becomes top-ranked if both sockets are positive |

### Rank 1 — H4s: Candidate survival and cross-fitted same-formula challenger

**Mechanism.** Recover truths currently lost between Top-25 and Top-100, then learn when a surviving Rank-2–10 candidate should replace the incumbent. This attacks the two largest tractable error bins directly.

**Evidence and analogy.**

- NP250 loses **30 truth identities** between Top-25 and Top-100.
- Rank 2–5 headroom alone is **0.1803 MRR**.
- The existing 108-feature S2-v2 ranker is already a three-family model, so another broad feature retrain is unlikely to dominate.
- The structural analogy is `kaggle-llm-science-exam`: retrieval breadth raised the ceiling, and a tuned hard-negative reranker supplied the largest single retrieval-stage gain, while local validation had to come from outside the training distribution.

**Exact zero-leakage test.**

1. Rebuild a fixed molecule-level Top-100 universe from all spectra and adducts.
2. Union candidates by tautomer-canonical metric IK14, not raw SMILES or shipped pool keys.
3. Use only existing S17 evidence: base margin/rank, long, D2, DreamsNX, FIORA/FLARE, ICE/GL where available, fragment coverage, neutral-loss explanation, ppm, formula size, multi-spectrum agreement, mode, and adduct coverage.
4. Fit a low-capacity conditional-logit or shallow LambdaRank over five Murcko/identity folds.
5. Training must exclude all validation identities and scaffolds. The outer fold is never used for feature selection or weight fitting.
6. Permit at most one candidate to enter Rank 1.
7. Fit a source-blind version as primary. Popularity may be evaluated only as a separately gated arm.

**MDE and kill gate.**

- Primary MDE: **ΔMRR@25 ≥ +0.004**, paired scaffold bootstrap lower bound >0.
- Positive in **4/5 folds** and on at least two distinct panels.
- At least **8 net additional truths inside Top-25 per 250 molecules**, or equivalent positive RR after displacement.
- Rank-1 harm ≤0.005; no Class-1 regression.
- Kill if Δ < +0.002, gain exists only under real popularity, or the candidate union produces more false insertions than recovered truths.

**Cost.** Two to four CPU hours to construct features and folds; two to four more for model selection. No new neural training. On Kaggle T4, inference is under one minute. No new dataset slot required if the model is small and frozen into the notebook.

**Failure modes.** Candidate-level leakage across spectra, source-specific popularity, Top-100 truncation still occurring too early, weak labels from treating non-truth as uniquely wrong, and gains limited to easy Rank-2 cases.

---

### Rank 2 — H5: Pool identity and PubChem-family survival hygiene

**Mechanism.** Correct the semantic identity used for pool membership, deduplication, formula grouping, and novelty gates. Then measure whether base, delta, and growth PubChem families add genuine truth rather than duplicate candidates.

**Evidence.**

- The fold-safe pool has **47,193/710,701 = 6.64%** shipped-key mismatches in the [Dec-6 scout audit](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/scout/c3/README.md:1).
- Recomputed identities yield 710,405 unique metric keys instead of 710,701 rows: **294 duplicate-key groups, 590 rows affected**.
- Candidate scoring itself uses freshly computed scorer keys, but pool membership uses the shipped key set in [frozen_0465_code.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:610). The primary defect is therefore false in-pool/out-of-pool classification and gate calibration, not fingerprint scoring.
- The current expanded PubChem loader already knows about supplementary `delta_pc` and `growth_pc` stores. The missing piece is survival accounting and conditional admission, not merely attaching another file.

**Exact zero-leakage test.**

1. Build a shipped-key→correct-metric-key alias table.
2. Replay S17 and S16b byte-for-byte at zero weight.
3. Enable corrected membership only. Count false-novel candidates, duplicate metric identities, formula-group changes, and final MRR on NP250 and VT0.
4. Add family-union survival one family at a time: base → +delta → +growth.
5. Require each new family to add exact truth identities, not just extra candidates.
6. If S16b’s LB delta is positive, repeat the union with Dual-FIORA enabled; otherwise do not condition on it.

**MDE and kill gate.**

- Identity-only fix is a hygiene action: accept if invariant checks pass, even if local Δ is zero.
- Family expansion must produce **ΔMRR ≥ +0.002** and at least **5 net truth@25 recoveries per 500 molecules**.
- Kill if any true Top-25 candidate is lost, if duplicate metric identities increase, or if gains disappear after source/popularity removal.

**Cost.** One to three CPU hours; under two minutes added T4 runtime; one private alias-map dataset slot if recomputation is too slow on Kaggle.

**Failure modes.** Correcting identity without correcting downstream caches, deduplication moving the wrong representative, more false “novel” candidates being removed and thus lower recall, or family expansion adding only near-isomers.

---

### Rank 3 — H1: Full scaling plus representation diversity

**Mechanism.** The Long spectrum-candidate model demonstrated a large training-length response, but S17 already consumes that gain. The new experiment must therefore generate **new error diversity**, not just train the same model longer:

- Arm A: 10,226-bit target space, aligned with FPNet and D2.
- Arm B: 4,096-bit ECFP plus MACCS or the 4,263-bit Count Multi-FP, 6-GINE molecule tower, deliberately decorrelated from Morgan-2048.
- Balanced sampling across negative mode, formate/chloride, Na/K/NH4, `[M+H]+`, and other positives.
- 100k optimizer steps for the successful arm, two seeds only after one passes.
- Blend into Outer Cell 10, never replace it outright.

**Evidence.**

- Published 8k-step run: diagnostic MRR 0.484.
- v80 28k-step run: 0.660.
- Long 80k-step run: 0.718. See the [Long report](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/README.txt:1).
- Long and v80 median within-query correlation is only **0.8986**.
- Current `0.35*v80 + 0.65*long` yielded **+0.07757** on 933 same-formula groups and **+0.08866** on the 200-group Fold-0 intersection in the [Val1000 report](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/spec_long_v80_v1_val1000_report.json:1).
- `waveform-inversion` supplies the analogy: the same backbone moved from clearly underfit diagnostic performance to near-frontier performance mainly through much longer, staged training, then improved again through family specialization. The important transfer is “scale plus diversity,” not an unconditional claim that 20k more steps help.

**Exact zero-leakage test.**

- Training identities: structure folds 1–4, excluding every Val1000 identity and every final gate identity.
- Checkpoint selection: Fold-0 identities not in Val1000.
- Final test: Val1000/non-Fold0 and Val1000∩Fold0 reported separately.
- Additional gates: NP250, VT0, `P_HARD`, and `P_2K`.
- Compare:
  - Control: current `0.35*v80 + 0.65*long`.
  - Add one model at a time with nested scalar weight selection.
  - Only then add both.
- Use metric-matched loss and same-formula hard negatives; report correlation and oracle-union gain.

**MDE and kill gate.**

- Primary MDE: **Δ candidate MRR ≥ +0.005** over current Outer Cell 10.
- Paired lower bound >0, positive on 4/5 folds, and accuracy nonnegative on `Val1000\Fold0` and `Val1000∩Fold0`.
- Kill if the 25k→50k validation slope is below +0.003, correlation with Long exceeds 0.97, or any major stratum loses more than 0.005.
- Seed spread must be ≤0.005 before a second seed is deployed.

**Cost.** Data preparation: 3–6 CPU hours. Training: approximately 8–12 GPU hours for the first seed of both 10k and 4.3k arms, then another 4–6 hours for the winning arm’s second seed. T4 inference: +2–5 minutes; +1 dataset slot; about 1 GB of weights and code.

**Failure modes.** The Long curve is already near its plateau, random molecular holdout admits scaffold optimism, 10,226 sparse targets are dominated by easy bits, the new model merely recreates FPNet, or production refit loses the selected checkpoint’s calibration.

---

### Rank 4 — H3: Audit public late-stage rerankers; FCLC only

**Mechanism and differential verdict.**

- **STRAT:** Public score 0.524, but it is not a plug-in for our S17. It restores a pre-late-stage snapshot for weak molecules; S17’s gains are distributed differently and its existing class guard/T5 rescue may already subsume part of the effect. Test an exact weak-mask rollback, not another public-cell copy.
- **AN2:** **Reject as currently designed.** The Dec-6 global analog insert scored **0.522 against 0.524**. Our T5 path already inserts only MS2-verified analogs while hard-locking Rank 1.
- **FCLC:** Genuine unresolved hypothesis. It is reorder-only and therefore safer than candidate insertion. However, S17 has no ICEBERG/GLACIER datasets, so FCLC is not a five-minute overlay: adding it requires two datasets, simulator runs, and a calibrated sequencing change.

Relevant snapshots: [Kozy late-stage notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_kernels/casmi26-beyond-0-524-late-stage-rerank-tuning/casmi26-beyond-0-524-late-stage-rerank-tuning.ipynb), [Rishabh FCLC notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_kernels/casmi26-skip-weak-sims-guard-the-leader/casmi26-skip-weak-sims-guard-the-leader.ipynb), and [Davut guarded overlay](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_kernels/casmi26-v66ag-guarded-overlay-cell/casmi26-v66ag-guarded-overlay-cell.ipynb).

**Exact zero-leakage test.**

1. Recompute the weak mask from S17’s own artifacts.
2. Evaluate S17 versus S17+STRAT on identical local molecules.
3. Reject any STRAT variant that harms nonweak or changes Class-1 lists.
4. Run ICE+GL only on S17 Top-25 formula groups.
5. Apply fixed public FCLC thresholds; do not tune them on the reporting panel.
6. Use a leave-one-panel-out protocol: choose only among predeclared variants on `P_CB`, then confirm on `P_HARD` and NP250.

**MDE and kill gate.**

- MDE: **ΔMRR ≥ +0.003**, with ≥4 net Rank-2/3→Rank-1 corrections per 500 molecules.
- FCLC promotion precision ≥0.45, positive four of five folds, and all candidate sets preserved.
- Kill if fewer than two reliable full formula groups are scored, if runtime pushes the notebook beyond 8.5 hours, or if any local panel regresses more than 0.003.

**Cost.** Local ICE+GL replay: approximately 10–20 minutes on the 4080. Kaggle T4: +30–50 minutes, two dataset slots, and substantial timeout risk if combined with every other simulator.

**Failure modes.** The weak mask is not transportable, the model simulates only part of a formula group, duplicate tautomer identities invalidate the margin test, or FCLC fires too rarely to matter.

---

### Rank 5 — H2: All-adduct and negative-mode forward simulator

**Mechanism.** A true all-adduct forward model can rank same-formula isomers where current positive-only simulators have no evidence. The Dec-6 prototype combines a 6-layer GINE, 4,263-bit Count Multi-FP, adduct/CE/instrument FiLM conditioning, and dual 4,096-bin fragment and neutral-loss outputs in [the public notebook](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/dec6_kernels/casmi26-forward-ms2-alladduct-fold0/casmi26-forward-ms2-alladduct-fold0.ipynb).

This is conceptually supported by `waveform-inversion`’s “simulator in the loop” evidence, but in this competition it is only an engineering hypothesis. The snapshot contains no result, and FIORA-v2 already showed that a stronger standalone simulator can be nearly neutral in the full ensemble: v1/v2 row correlation was 0.9934 and the combined Fold-1 effect versus v1 was −0.00052.

**Exact zero-leakage test.**

- Train only from official `train.parquet`; assert Zero-NIST and no external weights.
- Use identity/scaffold-disjoint folds; exclude all of NP250, VT0, `P_CB`, `P_HARD`, and Val1000 from training.
- Evaluation candidate sets must include real PubChem/timsTOF distractors, not only same-formula peers.
- Evaluate four disjoint slices: `[M+H]+`, `[M-H]-`/formate, Na/K/NH4, and dual-polarity.
- Integrate only as a within-formula residual. Preserve base Rank 1 unless a full-group consensus gate passes.
- First run one fold; do not launch five folds or two seeds until the downstream result clears.

**MDE and kill gate.**

- Overall downstream MDE: **+0.002 MRR** on the pooled local panels.
- No-standard-positive-adduct slice must improve by **≥0.015 conditional MRR**.
- Negative-only candidate true-versus-best-decoy AUC must be ≥0.60.
- Kill if same-formula AUC <0.60, if `[M-H]-` regresses, if gains vanish under the full S17 ensemble, or if training exceeds six hours without a positive downstream trend.

**Cost.** One fold: approximately 3.5–6 GPU hours. Three folds: 12–18 hours. Two seeds: 24–36 hours. T4 inference: +10–20 minutes; one weight/code dataset slot.

**Failure modes.** Hidden nonstandard-adduct prevalence is too small, source/order bias in spectrum caps, NIST provenance contamination in an upstream cache, fragment-token mass resolution losing 10-ppm isomer information, or the model teaching training-chemical composition rather than fragmentation.

---

### Rank 6 — H6: Conditional Dual-FIORA integration

H6 has no independent expected gain until `S16a/S16b/S16c2` return. If either socket shows a robust positive LB delta and survives integration into the S17 score decomposition, it can jump to rank #1. If both are flat or negative, do not spend another submission on it.

**Mechanism.** Dual-FIORA can improve Virtual-Tier ordering and PubChem Top-100 ordering. The problem is not the model itself but the interaction with S17:

- S17 changes `pc_fz` using norm-matched D2.
- S17 then applies variance-matched DreamsNX.
- S16b adds FIORA to `pc_fz`.

Concatenating the cells is unsafe because DreamsNX interprets `u_sc − raw_fz` as the prior term. If FIORA is inserted after DreamsNX without decomposition, it can be mistaken for prior or trigger recalibration drift.

The graft must place FIORA inside the MS2/fingerprint component before variance matching, preserve promotion evidence, and rescale the entire candidate universe consistently.

### H6 decision matrix

Definitions:

- `+`: observed score delta ≥ +0.004, approximately one public Rank-2→Rank-1 improvement.
- `0`: delta within (−0.004, +0.004).
- `−`: delta ≤ −0.004.
- `A = S16a − S15c`; `B = S16b − S15c`; `C = S16c2 − S15c`.

| A | B | C evidence | Decision |
|---|---|---|---|
| + | + | `C ≥ max(A,B) − 0.002` and `C ≥ +0.004` | Build S17 + both sockets, one integrated score path |
| + | + | `C < max(A,B) − 0.004` or `C < 0` | Reject combined socket; build S17+A and S17+B separately, pick one |
| + | 0/− | Any | Graft A only, subject to local integration gate |
| 0 | + | Any | Graft B only |
| − | + | Any | Graft B only |
| 0 | 0 | C+ | Hold; combination only if local S17 interaction ≥+0.003 and CI>0 |
| 0 | 0 | C0/− | No graft |
| + | − | C+ | Do not trust C alone; A only |
| − | − | Any | Keep S17 unchanged |

Mandatory integration gates:

- Zero-weight behavior is bit-exact.
- Candidate membership and promotion evidence are unchanged.
- S17’s Class-1 guard remains exact.
- Only PubChem and VT-active strata may change.
- T4 smoke completes below 8 hours and leaves at least 45 minutes of recovery margin.
- No graft without a separate scoring submission; each socket remains attributable.

---

## 3. Submission budget and endgame portfolio

Use a hard operational cap of **two scoring submissions per day**, even though Kaggle allows five. The other three are recovery capacity.

| Date | Wave | Maximum scoring shots | Purpose |
|---|---|---:|---|
| Dec 6 | Pending readout | **0 new** | Consume S16a/S16b/S16c2 scores; verify S17 smoke |
| Dec 7 | Wave 11 | **2** | Score S17; one conditional H6 graft only if matrix says GO |
| Dec 8 | Wave 11 | **2** | Candidate-survival challenger; corrected identity / family union |
| Dec 9 | Wave 11 close | **1** | Best measured H4s+H5 interaction, only if incremental |
| Dec 10 | Wave 12 | **2** | H1 10k-arm; H1 4.3k-arm or H2 fold-0 integration |
| Dec 11 | Wave 12/13 | **2** | Best H1 blend; FCLC branch only if its fixed local gate passes |
| Dec 12 | Wave 13 | **2** | Full-prior champion and Pure-MS2/low-prior hedge; last new-method submission by 23:00 UTC |
| Dec 13 | Freeze | **0–1 emergency** | No new code/data/model; only broken-kernel recovery |
| Dec 14 | Final selection | **0–1 emergency** | Validate, select two final submissions by 20:00 UTC |

Operational rules:

- **Hard freeze: 2026-12-13 00:00 UTC.** That creates the requested final 48-hour window before the deadline.
- Never submit two variants from the same one-family threshold sweep.
- Every submission must name one exact parent and one changed mechanism.
- A score within ±0.004 of its parent is neutral; use local paired evidence, not LB ordering.
- If S17 scores below 0.526, revert the champion branch to S12b and stop building later waves on S17.
- Confirm entry/team status before the Dec-7 23:59 UTC entry/merger deadline.

### Final two submissions

1. **Full prior + multi-family champion:** S17 plus the strongest validated combination from H4s, H5, H1, and, conditionally, H6.
2. **Pure-MS2 / low-prior shakeup hedge:** S14c or a newer pure-MS2 branch that keeps the same spectral evidence while disabling document, PubChem popularity, NPX, E180X, and overlay components. It should have a scored score near 0.523–0.526 and materially different Rank-1 decisions from the champion.

Do not select two correlated full-prior variants. If no low-prior hedge clears 0.520 by Dec 12, use S14c or S12b rather than inventing one during the freeze.

---

## 4. Immediate 24-hour execution sprint

All of this is local and non-scoring. No Kaggle push or submission unless separately approved.

### T+0 to 0:30 — consume measurements

- Inspect the S17 T4 smoke receipt: FP16 recipe applied, D2/DreamsNX hashes verified, no time-budget skip, no fallback, valid output.
- When S16 scores appear, calculate `A`, `B`, and `C` against 0.521 and fill the H6 matrix immediately.
- Hash and archive the exact S17 repository/notebook so no later experiment silently changes its parent.

### T+0:30 to 2:00 — candidate-survival and identity audit

- Build rank-state histograms for S17, S12b, and S16 parents on NP250, VT0, `P_CB`, and `P_HARD`.
- Recompute the molecule-level Top-100 union and corrected metric identities.
- Quantify:
  - truths recovered at 25/50/100;
  - Rank-1 gain/harm;
  - false-novel candidates caused by shipped-key mismatches;
  - actual impact of delta/growth PubChem families.
- No model training and no submission.

### T+2:00 to 6:00 — H4s challenger

- Construct a fixed candidate table from the existing S17 channels.
- Train the low-capacity conditional-logit/LambdaRank model with five scaffold-grouped folds.
- Evaluate source-blind and popularity-gated arms separately.
- Kill early if Top-25 coverage does not improve by at least two percentage points or if Rank-1 harm exceeds 0.005.

### T+4:00 to 8:00 — H1 pilot preparation and run

- Prepare one immutable model cache: 96–100 peaks, adduct/mode metadata, exact metric keys, and either 10,226-bit or 4,263-bit targets.
- Launch a **25k-step pilot**, checking at 12.5k and 25k.
- Do not commit to 100k until the slope is positive and the model is meaningfully decorrelated from Long.
- If H1 plateau appears, cancel the remaining run and launch the public all-adduct Fold-0 pilot instead.

### T+8:00 to 14:00 — winning GPU branch

- If H1 passes: continue to 100k seed 42; only then queue seed 1337.
- If H1 fails: train the all-adduct Fold-0 prototype for a maximum of six hours and evaluate only downstream same-formula deltas.
- Run H4s CPU feature work concurrently; do not contend two GPU jobs on the single 4080.

### T+14:00 to 20:00 — gate evaluation

Produce one decision page with:

- H4s: coverage, MRR, Rank-1 precision/harm.
- H5: affected candidate count, truth recoveries, duplicate-key changes.
- H1: Val1000, Fold0-only, NP250, VT0, correlation, and seed trend.
- H2 if launched: mode/adduct downstream delta.

### T+20:00 to 24:00 — Wave-11 submission slate

- If H4s and H5 pass, prepare one combined single-change replay and one attribute-only ablation.
- If only H1 passes, prepare the two model arms separately.
- Do not reuse a failed arm merely to fill a daily slot.
- Keep every output in isolated run directories and preserve exact parent hashes.

---

## Bottom line

The ruthless plan is:

1. **Secure S17’s measurement first.**
2. **Fix candidate survival and identity semantics before adding another simulator.**
3. **Use the 4080 for two genuinely different scaled candidate models, not another 20k steps of the already-consumed Long model.**
4. **Treat raw AN2 as rejected, FCLC as conditional, and all-adduct as a bounded pilot.**
5. **Freeze all new methods on Dec 13 UTC and choose a full-prior champion plus a low-prior hedge.**

This should over-invest in H4s/H5/H1 and under-invest in new large architectures. It gives the plan a credible path to **0.545–0.552**, but 0.550 should remain an upper-tail outcome rather than the central case.

This audit remained strictly read-only; no workspace files were edited, created, or deleted, and no Kaggle action was taken.