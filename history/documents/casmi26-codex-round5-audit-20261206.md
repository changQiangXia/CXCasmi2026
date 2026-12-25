# CASMI26 Codex Round-5 Adversarial Audit (2026-12-06)

## Verdict

`fe_D.pt` is **not falsified as a PubChem-channel complement**, but it is **not a clean, deployable winner yet**. The numerical gain is real; the generalization estimate is still NP-development-set optimistic and prior/gate dependent. The defensible position is:

- **Conditional YES** for a conservative PubChem-only reranker pilot.
- **NO** for any VT0 use.
- **NO** for treating `fe_D` as a general replacement for FPNet A+B.

No files were modified and no submissions were made.

## 1. `fe_D.pt`: real signal, fragile claim

The evaluator work itself is strong. Baseline arms reproduce the official replay exactly, official metric identities are applied, and the full PubChem pass-1 contains all 1,939,476 rows. Strictly, however, the complete 10,226-bit pass is only computed over the union shortlist used by production, and D itself has no independent reference to reproduce. So this proves the harness, not D’s hidden-test generalization. See [np250_fullwindow_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/np250_fullwindow_report.json) and [verify_np250_prod_gate_and_fiora.py](/root/autodl-tmp/enveda-casmi-2026/scripts/verify_np250_prod_gate_and_fiora.py:107).

The evidence does **not** support the statement that D decisively beats 40k FPNet:

- Pool-window panel-NP: D `0.6385` versus A+B `0.6277`, only `+0.0108`.
- Full-window D alone: `0.5110` versus A+B `0.5120`, essentially a tie or slight loss.
- The useful result is complementarity in the mixture, not standalone superiority.

The main win, on pure MS2 at `0.50*D`, is `+0.0279`. But production relevance changes sharply:

| Regime | `0.25*D` | `0.50*D` |
|---|---:|---:|
| Full-window fp-only | `+0.0174` | `+0.0279` |
| Full-window truth-pop0 | `+0.0118`, CI positive | `+0.0118`, CI includes 0 |
| Full-window real v10 prior | `-0.0033` | `-0.0016` |
| Exact gate, v10 dbdrop | `-0.0008` | `-0.0007` |
| Exact gate, truth-pop0 dbdrop | `+0.0087`, CI `[+0.0006,+0.0190]` | `+0.0044`, CI includes 0 |

`0.50*D` improves `lib` `0.9249→0.9283` and `nospec` `0.9202→0.9222`, but D’s aggregate edge disappears under the production popularity prior. No weight dominates every stratum.

The S16b super-additive result is also softer than the headline:

- It is computed on **231 molecules**, not 250.
- PureMS2 `0.4078→0.4453` is on that conditional denominator; whole-250 equivalent is about `+0.0347`, still positive.
- TruthPop0 `+0.0113` and RealPop `+0.0046` both have confidence intervals crossing zero.
- It is an AB+D+FIORA auxiliary replay, not the exact AB+F0 production mixture.

These are material but not fatal.

### Remaining confounds

1. **Development-set selection.** The training-code record says D’s `np` fold never supplied positives, negatives, or decoys, so exact-label leakage is not evident. But NP250 is precisely the `np-dev` set used for validation, kill decisions, and D2 checkpoint selection. Evaluating multiple D weights on that same panel creates selection bias. See the [training-code record](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-training-code/data#1).

2. **NP-only chemistry.** NP250 is Enveda timsTOF natural products; 249/250 are in COCONUT. It does not test non-NP compounds or true Class-3 molecules absent from PubChem.

3. **No nested weight selection.** The `0.25/0.50/0.75` sweep was not selected inside scaffold folds. IID molecule bootstrap does not correct for weight selection or chemistry clustering.

4. **Real-prior cancellation.** The large fp-only gain does not survive `v10_prior`, which is closer to production than pure MS2.

5. **Class-3 exposure.** D cannot create recall for a true Class-3 answer absent from PubChem. It can only help Class 1/2 and can hurt Class 3 by promoting a decoy.

### Does VT0 contradict the NP result?

Not directly. VT0 is mostly low-mass MassBank chemistry and not timsTOF:

- VT0 median precursor: about `139 Da` without CE and `192 Da` with real CE.
- Visible test median precursor: `329 Da`; documented hidden neutral-mass median: `348 Da`.
- NP250 median neutral mass: `354 Da`.
- Hidden test is entirely timsTOF; VT0 is QTOF/Orbitrap/Other.

Thus VT0 is a poor transfer test for the hidden distribution, but it is a decisive rejection for **using D in VT**. The corrected VT0 report shows D50 at `-0.0200` overall and `-0.0076` even on the 25 real-CE molecules ([vt0_fair_350_fiora_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/vt0_fair_350_fiora_report.json)).

The broader pool-window audit is more concerning: D loses by roughly `-0.06` versus A+B on `hold_300` and `train_300`, whose spectra are about half timsTOF. So D is NP-domain-specialized, not universally instrument-specialized. See [dreamsfp_poolwindow_leakage_audit.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/dreamsfp_poolwindow_leakage_audit.json).

### Safest integration if approved

Use `0.25*D`, not `0.50`, for the first production pilot:

1. Keep the PubChem candidate universe and S16b Dual-FIORA path fixed.
2. Compute `P0 = AB + 0.5*F0`.
3. Add D only for final candidate ordering:
   `Z = scale * (P0 + 0.25*D)`.
4. Set `scale = median||P0|| / median||P0 + 0.25D||` using label-free molecule logits.
5. **Freeze `S`, `top_pop`, `cand_rel`, and the existing promotion decision to P0.** Let D rerank already-eligible PubChem candidates; do not let D create new promotions in the first experiment.
6. Keep S16b Dual-FIORA after/beside D as the final hard-candidate reranker.
7. Apply **zero D in VT0**.
8. If D is allowed inside the gate formula instead, norm matching is mandatory; otherwise the `S>6`, `pop>=5`, and `rel>150` thresholds are no longer calibrated.

`0.75` is unjustified. `0.50` can be tested only after D2 or nested validation shows a stronger real-prior result. A realistic LB estimate is **+0.001 to +0.004** for the conservative integration, with meaningful probability of exactly zero. It is not a Gold-level lever by itself.

## 2. What the `precursor_mz==0` catch means

All conclusions from the old `vt0_rigorous_report.json` about D rescuing VT0 are invalid. The corrected 350-molecule benchmark raises baseline MRR substantially and reverses the fe_D conclusion.

For S16a:

- Real-CE 25: `0.5752→0.6245`, `+0.0493`, but bootstrap CI `[-0.0209,+0.1196]`, `P(Δ>0)=0.918`.
- Rank-1 count is unchanged: 12→12, with one gain and one loss.
- Missing-CE 325: `-0.0041`, 27 wins/73 losses.
- Of the 25 real-CE molecules, 21 are Class-2-like with truth in PubChem and only 4 are `truth_pc=0`.

So S16a’s real-CE result is a **positive but underpowered hypothesis**, not a validated `+0.049` production gain. The no-CE result is largely irrelevant to the hidden test because every visible test spectrum has finite CE, all at `20/40/60`, and non-zero precursor. The bug was in the audit construction, not the submitted production data path.

As of this audit, S15c, S16a, S16b, and S16c2 all remain `PENDING`. Their visible-test behavior is highly correlated:

- S15c made zero visible changes.
- S16a changed the same 12 molecules identified in S16b’s receipt.
- S16b changed those 12 molecules and changed three top-1 choices.
- S16c2 combines both on the same small subset.

Therefore the public LB differences among A/B/C2 are not independent, high-power tests. A change of one or two favorable scored molecules can dominate them.

Interpretation after scores return:

- **S16a positive, S16b positive, C2 highest:** retain both; C2 has plausible interaction.
- **S16a flat/negative, S16b positive, C2 follows B:** use B alone; do not spend slots on S16a later.
- **S16a positive, S16b flat/negative:** retain the CE-conditioned VT change only.
- **Both positive but C2 below either:** production interaction/overwrite problem; reject C2 regardless of point estimate.
- **All within roughly `±0.005–0.010`:** public LB is inconclusive. Use the real-CE and NP250 strata plus code invariants, not leaderboard ordering.

## 3. Highest-EV route to Gold

The gap is about `0.021`. At roughly 400 final molecules, that is about 8.4 missing-to-Rank-1 rescues or 16.8 Rank-2-to-Rank-1 flips. The survival report confirms where to attack: `0.1803` of fp-only gap is Rank 2–5, `0.1051` is Rank 6–25, `0.1200` is Rank 26–100, and `0.0600` is beyond 100. See [np250_survival_funnel_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/np250_survival_funnel_report.json).

| Rank | Move | Realistic LB gain | Why |
|---|---|---:|---|
| **1** | Cross-fitted same-formula Rank-1 challenger | **+0.004–0.010** | 92.3–96.5% of Rank>1 errors are same-formula isomers; Rank 2–5 alone supplies `0.1803` headroom |
| **2** | Molecule-level candidate survival and multi-spectrum/adduct union before truncation | **+0.003–0.008** | Rec@25 is `0.800` versus Rec@100 `0.920`; current aggregation can discard evidence present in another spectrum |
| **3** | Evaluate D2/fe_D as a PubChem challenger, not a new full training project | **+0.001–0.004** | D is complementary; D2 already exists and is stronger on NP development, so validate before spending GPU time |

For move 1, use a small pairwise/listwise correctness model over existing top-25 candidates, cross-fitted by identity and Murcko scaffold. Features should include base rank margin, A/B/f0/D scores, Dual-FIORA agreement, ICE/GL, FLARE, fragment explanation, formula ambiguity, mode/adduct, and multi-spectrum agreement. Exclude source/library membership from the learned score. Permit at most one challenger into Rank 1 and start with challengers from ranks 2–5 or 6–10. Require promotion precision of roughly 45–50%, positive results in at least four of five folds, and no Class-1 guard damage.

For move 2, build the candidate union per molecule across spectra and adduct interpretations **before** the final top-25 cut. Require `Recall@100 - Recall@25 ≥ 5 percentage points` and at least `+0.004` final molecule-grouped OOF MRR. If expansion produces decoys faster than recoveries, stop.

For move 3, do not start a 40k multi-seed run first. The public **D2 checkpoint already exists**: 100 peaks, 60k steps, seed 12, selected at NP-dev `0.651` versus D1’s `0.5945` ([D2 dataset](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-dreamsfp-d2#1)). Score D2 through this exact full-window harness, then test D1+D2 diversity, real v10 prior, exact gate, and VT rejection before training anything. Same-data multi-seed models are likely highly correlated; an additional 4080 training run is justified only if D2 itself produces a residual gain over S16b.

The omitted “obvious” levers should remain closed: VT head-preservation already regressed on the leaderboard, generic Main Engine retraining is redundant against the existing full1 ensemble, and hard gate-threshold tuning on NP250 is likely panel overfit. Fold those concerns into the cross-fitted challenger instead.

Realistically, these three moves together offer perhaps `+0.008–0.018`, with the high end requiring a genuine candidate-coverage gain or favorable hidden class mix. Reaching `0.547` is possible but not probable from model averaging alone. Preserve S12b/S14c as the conservative hedge, keep the two submission slots frozen until the pending queue and the pre-registered validations resolve, and do not introduce a new method after the December 12 freeze.
