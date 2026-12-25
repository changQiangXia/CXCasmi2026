**Verdict:** The gold path is **S16c first, F/negative-mode integration second, FIORA-timsTOF-v2 overnight, then molecule-level multi-adduct fusion**. Do not start B or C first. The checkpoint-selection defect is real and could erase most of v2’s value.

The target is concrete: on roughly 400 scored molecules, +0.021 MRR is about **8.4 rank-1-equivalent corrections**. That is significant, but achievable with 4–6 independent mechanisms. The +0.092 on timsTOF80 must not be extrapolated directly to LB; it is a model-level candidate-ranking gain, not an MRR gain.

## 1. Seed-1337 lesson and locked checkpoint rule

`best_fold1_state.pt` selected Epoch 2 because the aggregate proxy improved by **0.00004**, which is numerical noise. Epoch 5 then trained through the representation regime that actually matters for OOD timsTOF, hard isomers, negative mode, and calibration. This is not evidence that Epoch 2 is equally good; it is evidence that the selector optimized the wrong loss at the wrong resolution.

The failure mechanism is:

- Synthetic Fold-1 decoys were dominated by easy negatives.
- The selector used one aggregate checkpoint metric without bootstrap uncertainty.
- `min_delta` was effectively zero, so a microscopic fluctuation restored Epoch 2.
- Macro-KL was worse at Epoch 2: 0.6764 versus 0.6459 at Epoch 5.
- Seed 42 and seed 1337 both worked at Epoch 5, while the mechanical selector chose Epoch 2. That is a systematic selection bug, not seed randomness.

**Lock this rule for every future FIORA run:**

1. Split and deduplicate by the final **metric IK14 after stereo removal and tautomer canonicalization**. Never split by raw InChIKey14 or row.
2. Train on folds 2–4. Use Fold 1 only for checkpoint selection.
3. Fold 0, NP250, and P_CB are final gates only. They are never consulted for epoch, threshold, architecture, seed weight, or prompt selection.
4. Train at least five epochs with no early restoration. Use `patience >= 4` and `min_delta = 0.003` if early stopping is retained.
5. Evaluate every epoch against fixed, inference-matched lists containing:
   - real mass-window PubChem negatives,
   - hard same-formula negatives,
   - single-CE and stepped-CE spectra,
   - positive and negative polarity.
6. Rank epochs using a fixed composite such as:
   `0.50 * MRR_union@25 + 0.20 * R@1 + 0.15 * R@5 + 0.15 * hard_negative_AUC`,
   after applying hard floors against the v1 baseline in both polarities.
7. Accept an epoch only if its **paired molecule-level bootstrap lower 95% bound** for incremental `MRR_union@25` is positive. A 0.00004 point estimate is not a win.
8. If epochs are within one bootstrap SE, prefer lower macro-KL, then the later EMA checkpoint. Deploy `EMA(4:6)` or `checkpoint_ep5_state.pt`; never deploy `best_fold1_state.pt`.

For the first final Fold-0 check, evaluate once. If it fails, fix by Fold-1 evidence, not by another Fold-0 epoch sweep.

## 2. Bets ranked by risk-adjusted LB gain per GPU-hour

The estimates below are transfer to the scored molecule-level LB after integration, not simulator win rates. They are planning priors and are not additive.

| Rank | Bet | ΔLB if it transfers | Transfer probability | Risk-adjusted Δ | Training GPU h | Kaggle delta |
|---:|---|---:|---:|---:|---:|---:|
| 1 | F: Dual-FIORA final Wave-8 | +0.0045 [0.001, 0.008] | 0.50 | **0.0023** | 0 | +5–12 min |
| 2 | E: Dual-FIORA Spectral Parallax | +0.0035 [0, 0.007] | 0.45 | **0.0016** | 0 | +10–18 min |
| 3 | D: BASE Top-50/100 + negative specialist | +0.0030 [0, 0.006] | 0.40 | **0.0012** | 0; +3–5 for specialist | +10–20 min |
| 4 | A: FIORA-timsTOF-v2 curriculum | +0.0070 [0.002, 0.012] | 0.50 | **0.0035** | 14–20 | +8–15 min |
| 5 | B: Isomer-contrastive listwise FT | +0.0035 [0, 0.007] | 0.45 | **0.0016** | 6–10 | +5–10 min |
| 6 | C: 10,226-bit FPNet-v2 / DreaMS | +0.0045 [0, 0.010] | 0.35 | **0.0016** | 20–32 | +2–5 min |

F, E, and D dominate a literal gain-per-GPU-hour ranking because their training cost is zero. Among tractable training bets, A is approximately `0.0035/17 ≈ 2.1e-4` expected LB per GPU-hour; B is roughly the same at `2.0e-4`; C is approximately `6e-5`. A wins the overnight slot because its upper tail and downstream value are larger.

### F — Upgrade S15c Wave-8 to Dual-FIORA

This is the safest new model bet because it patches a direct omission: S15c currently uses only Frozen FIORA-OS. Use Frozen plus the mean of seed-42 and seed-1337 Epoch-5 timsTOF FIORA. Keep the total FIORA weight fixed and split the cold-model component equally across seeds.

It can fail because Cell 37 decisions are sparse, the existing thresholds were calibrated for FIORA-OS, and a rank-1 challenger can replace a correct rank 1. A positive-mode-only improvement may not transfer to negative mode.

**30-minute killer test:** Replay Cell 37 on 150–200 cached Fold-1 molecule groups. Require both seeds to beat the maximum same-formula reference, then simulate only the final rank changes. Kill if achieved improvement precision is below 20%, if fewer than three net true top-5 improvements occur per 100 molecules, or if the one-sided 95% bootstrap lower bound is non-positive.

GPU: zero. Kaggle runtime: approximately +5–12 minutes over the existing pipeline.

### E — Socket 4 Spectral Parallax

The public mechanism covers the 67.5% weak stratum and keeps rank 1 locked, but its `0.045` dual-ref and `0.085` single-ref thresholds are ICEBERG/GLACIER-specific. Copying those thresholds onto FIORA scores will over-insert candidates.

The mechanism also cannot repair a wrong rank 1, which caps its value. Near-isomer formula neighbors are the likely false-positive source.

**30-minute killer test:** Use 200 Fold-1 weak molecules. Reconstruct the `-1.5 ppm ± 8 ppm` candidate union, require a common challenger, and recalibrate thresholds on Fold 1 only. Accept one insertion into ranks 2–5. Kill if insertion precision is below 25%, if one seed rejects the other, or if fewer than six net positive corrections occur per 200 molecules.

GPU: zero. Kaggle runtime: roughly +10–18 minutes. The public Spectral Parallax notebook already runs in about 45 minutes on T4×2 ([Spectral Parallax](https://www.kaggle.com/code/romantamrazov/casmi-2026-spectral-parallax)).

### D — BASE pre-truncation Top-50/100 and negative specialist

This directly addresses the absence of forward-simulator coverage in BASE and the current Top-25 truncation. It can fail because widened lists create more near-isomer false positives, and a true candidate promoted only to rank 25 contributes just `0.04`.

**30-minute killer test:** On 200 cached BASE Fold-1 queries, measure how many truths currently at ranks 26–100 are given a positive Dual-FIORA margin over all same-formula references. Kill if widening adds fewer than two true candidates per 100 molecules, or if simulated false-positive displacement exceeds positive rewards. For the specialist, kill if negative-mode true-versus-best-decoy AUC is below 0.60.

GPU: zero for pre-truncation; 3–5 hours for a specialist. Kaggle runtime: +10–20 minutes.

### A — FIORA-timsTOF-v2 curriculum

This is the correct overnight training bet. V1’s weakness is not insufficient capacity; it is missing natural-product chemistry and stepped-CE timsTOF data. The external replication is unusually strong, and the same instrument is used for the hidden test.

Use:

- Stage 1: 1 – two epochs over all 1,552,556 FIORA-compatible spectra, sampled by molecule rather than raw spectrum so enveda-180 does not dominate.
- Stage 2: three epochs on the approximately 773k timsTOF single- and stepped-CE spectra.
- Aggregate stepped-CE spectra with `prob_avg`.
- Exclude Fold 0, NP250, and P_CB molecule identities under metric IK14 from all training.
- Parse collision energy from `collision_energy_ev`, never the signed original negative-mode column.
- Add an instrument token or zero-initialized instrument residual only if it is bit-exact at initialization. Otherwise keep the curriculum simple.

Failure risks are instrument dilution during Stage 1, leakage through alternate tautomer keys, and stepped-CE spectra being counted as independent examples.

**30-minute killer test:** Freeze the backbone, adapt only the final fusion block for 300–500 steps on a stratified 30k-spectrum sample, and evaluate on Fold 1. Kill full training if incremental `MRR_union@25` is below 0.003, hard-negative AUC is below 0.60, or either polarity regresses.

GPU: 14–20 hours for seed 42 alone; repeat seed 1337 only after Fold-1 success. Kaggle runtime: +8–15 minutes.

### B — Isomer-contrastive listwise fine-tuning

Run this only after v2. Otherwise you are sharpening a model trained with no natural-product spectra.

Deduplicate hard negatives by metric IK14. Because scoring strips stereochemistry, two stereoisomers are not useful hard negatives.

Failure risk is high: same-formula isomers often have nearly indistinguishable fragmentation, and a sharpened listwise loss can increase confidence without increasing correctness.

**30-minute killer test:** On 2,000 hard Fold-1 queries, measure oracle headroom and true-versus-best-isomer separability. Run 200 head-only contrastive steps. Kill if AUC is below 0.60 or if `MRR_union@25` improvement is below 0.003 with KL degradation above 0.03.

GPU: 6–10 hours after v2. Runtime impact: +5–10 minutes.

### C — 10,226-bit FPNet-v2 or DreaMS-to-FP

This has the broadest architectural upside but is not actually a five-second drop-in. DreaMS produces a 1,024-dimensional vector, not bits indexed in the candidate `fp_bits` space. It needs a trained 10,226-dimensional fingerprint head or projection. A raw DreaMS vector cannot be dotted with the candidate fingerprint matrix coherently.

Its training provenance also needs an artifact-level audit. The base DreaMS checkpoint has an auditable GNPS/GeMS pretraining path, but third-party derivatives require their own training recipe under the host clarification ([compliance discussion](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/749217)).

**30-minute killer test:** On Fold-1 BASE lists, calculate incremental union coverage from the existing three FPNet models plus a 10-minute linear probe from DreaMS features into the fingerprint space. Kill if it adds less than 1.5 absolute percentage points at Recall@25 or less than 0.005 incremental MRR. If the current three-model oracle union is already nearly saturated, the full 20–32-hour run is unjustified.

GPU: 20–32 hours. Runtime impact: only +2–5 minutes.

## 3. What #1 may be doing that you are not

### Molecule-level multi-adduct and polarity consensus

The metric scores per molecule, and the host EDA reports 108/400 visible molecules with multiple adducts and 97 measured in both polarities ([host EDA](https://www.kaggle.com/competitions/enveda-CASMI26-molecule-id-mass-spectra/discussion/741423)). Different adducts agree on neutral mass to a median 1.3 ppm.

A simple score average leaves value on the table. Test four molecule-level fusions against Fold 1: arithmetic probability mean, mean calibrated logit, weighted product, and rank consensus. Weight spectra by peak count, precursor presence, CE availability, and adduct reliability. Also mask candidates incompatible with the multi-adduct neutral-mass consensus.

Kill unless it yields at least +0.0015 MRR overall, or at least +0.004 on the multi-adduct subset.

### Per-adduct mass correction and multi-formula hypothesis

The timsTOF precursor mass has a measured systematic offset near +1.5 ppm; the candidate-pool documentation reports a median +1.54 ppm on `enveda-np-examples` ([candidate pool documentation](https://www.kaggle.com/datasets/kitopl/casmi-2026-candidate-pool-fingerprints/data)). The hidden test can contain more adducts than the visible file.

Test adduct-specific center corrections derived from training spectra or physical mass calculations, the asymmetric `-1.5 ± 8 ppm` window, and two formula hypotheses. Do not tune this on visible-test adduct frequencies.

Kill if Recall@25 improves by less than 1.5 absolute points or incremental MRR is below 0.0015. Merely widening to 20 ppm is not acceptable; it adds decoys.

### Two-step analog candidate expansion

NP250’s current all-candidate ceiling is 93.9%, so 6.1% of molecules are outside the present retrieval set. #1 may be recovering some through a second step: find a spectral analog, propagate its structure, then apply a restricted set of formula-consistent transformations such as hydroxylation, methylation, glycosylation, oxidation/reduction, acetylation, and neutral-loss edits.

Test this on Fold-1 misses only. Add generated candidates when they are within 10 ppm, match the dominant formula hypothesis, and deduplicate under metric IK14. Measure oracle rescue before training any ranker.

Kill if the expansion covers fewer than 2% of current misses or if simulated wrong-candidate displacement exceeds the positive reward.

These three blind spots are more likely to explain the final 0.02 than another generic blend of correlated FPNet scores.

## 4. Exact next 24 hours

Use relative time `T+0` from now.

### T+0 to T+00:30 — stop the checkpoint contamination

- Mark seed-1337 Epoch 5 as the deployment checkpoint.
- Preserve `checkpoint_ep5_state.pt`; quarantine `best_fold1_state.pt` from deployment.
- Hash seed-42 and seed-1337 NP250/VT0 score arrays.
- Compute top-100 correlation, top-1 overlap, and accepted-set overlap.
- Use equal weights for the two cold seeds unless one is demonstrably worse on Fold 1. Do not increase total FIORA weight merely to accommodate the third model.

### T+00:30 to T+03:00 — consume S16a and S16b correctly

- Complete the S16a receipt audit and submit immediately.
- Push S16b immediately after S16a.
- While Kaggle runs, prepare the A-v2 manifest, metric-IK14 exclusions, and 30k stratified smoke set.
- Do not launch full v2 until the smoke test clears.

### T+03:00 to T+04:00 — make the overnight decision

Run the 30-minute A-v2 smoke test. If it passes, launch Stage 1 for two epochs, saving every epoch and an EMA. Run Stage 2 tomorrow morning only if Stage-1 Fold-1 diagnostics do not regress.

### Slot #3 today

**Primary choice: S16c = S16a ∪ S16b**, replacing the cold-model component with the mean of seed-42 and seed-1337 Epoch 5 while preserving the existing total FIORA weight.

Submit S16c if both component submissions are non-regressive and their per-molecule accepted-change overlap is below roughly 35–50%. This is more reliable than spending the slot on an uncalibrated new Socket 4.

**Fallback: Bet F.** If S16a or S16b regresses, or their corrections overlap heavily, submit the Wave-8 Dual-FIORA upgrade instead, provided its 200-molecule proxy passes.

Do not make Slot 3 the first E or D experiment. S16a already touches the VT challenger path and S16b already widens PubChem; E and D should be evaluated against those measured corrections first.

### Remaining eight days

- **Day 1:** Finish A-v2 Stage 1; complete S16c/F LB attribution.
- **Day 2:** Stage 2 timsTOF calibration; evaluate Fold 1 only.
- **Day 3:** Train seed 1337 v2 if seed 42 passes; integrate the best v2 into Socket 2 and Wave 8.
- **Day 4:** B isomer FT on the successful v2, not v1.
- **Day 5:** Implement the strongest molecule-level multi-adduct or mass-window blind spot.
- **Day 6:** C only if its complement test passes; otherwise spend the GPU on D’s negative-mode specialist or a second v2 seed.
- **Day 7:** Calibrate final insert thresholds and choose the best two diverse final submissions.
- **Day 8:** No new model ideas. Freeze code, verify Zero-NIST provenance, rerun the final notebook, and preserve S14c as the Zero-Bio hedge if the full branch has any private-LB or compliance uncertainty.

A realistic disciplined outcome is **0.539–0.549 before the final fusion**, with **0.550–0.555 possible if A-v2 and the molecule-level fusion both transfer**. Gold is plausible, but not secure: I would put it around 35–45% under this allocation. C-first or B-first is how you remain stuck near 0.53.

Evidence note: the local command sandbox failed before process launch (`bwrap` user-namespace error), so I could not perform a line-level audit of the local pipeline. The checkpoint and allocation conclusions above use your supplied measurements plus the host/public artefacts cited.