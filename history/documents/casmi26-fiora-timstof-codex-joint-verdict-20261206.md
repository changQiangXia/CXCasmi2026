## Strict verdict

**Gate 2 failed, so `S16 = replace FIORA-OS with FIORA-timsTOF inside the existing S15 stack` should not ship now.** This is not because the standalone result is uninteresting; it is because standalone validity and ensemble marginal value are different claims. The second claim was pre-registered and was not demonstrated.

The correct status assignment is:

- **`FIORA-timsTOF` standalone:** genuine, retained challenger.
- **`S16` swap:** rejected for the current architecture.
- **Top-100 rescoring use:** promising, but still an untested hypothesis.
- **Current production path:** S15, or S15c only if S15c independently passes its own locked gates.

The Gate-2 result is not marginal hand-waving: `P_2K` regressed, combined gain was `+0.00021` with a CI crossing zero, and both external ensemble evaluations regressed. The apparent `P_HARD` threshold pass also has a bootstrap CI crossing zero, so it is especially weak evidence.

## Why standalone exploded but the ensemble did not

The honest answer is **not one of (a)–(d); it is a different mixture on each slice.**

| Slice | Most likely explanation |
|---|---|
| `P_CB` ensemble | Almost entirely **(c), the Y2 gate**. KEEP1 and FullRank were exactly tied; one molecule explains the entire `-0.5/120`. The timsTOF80 loss is likewise exactly consistent with one molecule. |
| `P_2K_f0` ensemble | Committee headroom/consensus, score blending, and a small Y2 harm. `tims_fitted` alone reached `0.92107`, but `blend50_fitted` fell to `0.91940`. The 50/50 score blend erased the positive channel signal. |
| Negative-only ensemble | **(b) is a serious red flag.** `w_neg=[1,0,0]` is a degenerate calibration and the ensemble negative slice got worse. |
| `P_HARD_f0` ensemble | **(d), genuine hard-case complementarity**, but the evidence is weak because the CI crosses zero. |
| PubChem Top-100 / outsider rescue | **(d) is plausible and has much larger upside**, but it has not yet been measured directly. |

Several important nuances:

1. **`0.920` is high, but not a literal ceiling.** At roughly `87.3%` R1, there is still about `12.7` percentage points of R1 headroom. The real issue is that FIORA-timsTOF, despite improving itself from roughly `0.70` to `0.83`, is still below the five-family ensemble. A model can beat the old FIORA channel and still be too weak or correlated to improve the committee.

2. **Do not automatically conclude the `0.18` weight is too low.** It attenuates the contribution, but a stronger individual model does not necessarily deserve a larger share. A correlated model can deserve a low weight. Hand-increasing its weight after seeing Fold 0 would be gate-shopping. Any changed weight must be fitted out-of-fold and verified on a new split.

3. **The score-blend behavior is diagnostic.** On `P_2K`, the FIORA channel alone improved the ensemble by `+0.00091`; the 50/50 score blend changed that into `-0.00076`. This suggests a fusion/calibration incompatibility, not simply “the model has no value.”

4. **`w_neg=[1,0,0]` is not trustworthy as a general solution.** The standalone result was positive on negative-only, yet the ensemble negative-only slice regressed. That indicates the negative signal was lost or inverted during fusion/postprocessing. It is worth diagnosing, but not by retuning on the consumed Fold 0.

5. **The massive standalone gain is credible but not directly transferable.** Its candidate universe and estimand differ from the five-family ensemble evaluation. It proves the spectrum model learned something useful; it does not prove it will rescue truths from ranks 26–100.

## Exact next action

The priority is **the actual bottleneck, not another seed of the current ensemble swap**.

1. **Do not ship or rename the S16 swap as champion.**  
   Keep it as a frozen standalone challenger and preserve every prediction/artifact/hash.

2. **Let S15c finish and evaluate it independently.**  
   Snapshot its config, predictions, and exact score. Compare it against the locked S15 under identical gates. Do not insert FIORA-timsTOF after seeing S15c’s result. If S15c passes its own predeclared gates, it becomes the safe production candidate; otherwise S15 remains live.

3. **First run the fixed-universe Top-100 diagnostic.**  
   Use `e004_candidate_inputs.json` and `NP250 dbdrop PubChem Top-100` without retraining if possible. Measure:
   - truth-present coverage in the generated pool;
   - `ΔRecall@25`, `ΔMRR@100`, and `ΔR1`;
   - truths rescued from ranks 26–100 into the Top-25;
   - true Top-25 items displaced out of the Top-25;
   - results by polarity, CE, and baseline-rank bucket;
   - FIORA-tims alone versus current FIORA-OS, FLARE, and combinations.

   The central statistic is **net rescued truths minus harmed truths**, not just average MRR. Also verify that FIORA adds rescue beyond FLARE rather than merely reranking the same easy cases.

4. **Use `e004` as a challenger rescoring channel, not as another 0.18 swap.**  
   Test it as an additional score/rank channel alongside FIORA-OS, and compare score fusion with probability fusion. Do not tune on Fold 0. Treat Fold 0 and P_CB results from here onward as exploratory development evidence, because both have already been observed.

5. **Run Seed 2 and cold-decoy work in parallel if compute is free; do not make them the first sequential priority.**  
   If there is only one execution slot, Top-100 rescoring comes first. If S15c finishes and another GPU is available, launch Seed 2 plus cold-decoy overnight as a frozen robustness experiment. They help establish whether the standalone gain is reproducible and decoy-robust, but they do **not** retroactively validate the failed swap.

6. **Build the 6-channel challenger only on a fresh, predeclared split or nested cross-fit.**  
   Keep FIORA-OS and FIORA-timsTOF as separate channels, allow timsTOF weight to be zero, learn weights out-of-fold, and test multi-CE negative fusion versus the collapsed `[1,0,0]`. A negative specialist is justified only after a frozen ablation shows the expected negative-slice failure. Do not optimize these choices on Fold 0 or repeatedly on P_CB.

7. **Promotion should require the new socket to pass its own gates.**  
   At minimum: Top-100 rescoring produces a paired-bootstrap-positive Recall@25/MRR result on a fresh split, preserves Top-1 performance within a predeclared tolerance, and has no material polarity regression. Seed/cold-decoy confirmation should follow before official adoption.

One audit-hygiene point: the reported `p=0.9985`, `p=0.9994`, and `p=1.0000` values look like directional bootstrap probabilities such as `P(Δ>0)`, not conventional p-values. If they are ordinary one-sided p-values, they have the opposite interpretation. The confidence intervals still support the standalone claim, but label this quantity correctly in the frozen report.

The right conclusion is therefore:

> **The timsTOF candidate is not disproven. The proposed replacement socket is disproven. Keep the weapon, reject this deployment, and test it first where the ranking problem actually has headroom.**