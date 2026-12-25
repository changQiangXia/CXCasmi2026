## FINAL LOCK — approved with five corrections

### 1. Data and cache

**Locked**

- Build the cache once on 10 deterministic CPU workers.
- Parse `Metabolite` and `fragment_MOL(depth=1)` once per canonical graph key.
- Match every spectrum using the custom, non-mutating `+=` builder:
  \[
  T_e \mathrel{+}= \frac{I_p}{\sum_{f\in M(p)} \operatorname{num\_edges}(f)}
  \]
  for every edge \(e\) belonging to each matched fragment \(f\).
- Never reuse or mutate a cached `Metabolite` graph property.
- Keep `instrument="HCD"` in both training and scoring.
- Apply:
  - `num_peak_matches >= 2`
  - finite, positive target sum
  - canonical peak hash
  - deduplicate on `(inchikey14, adduct, ce_int, peak_hash)`
  - deterministic cap of 8 spectra/molecule, stratified across adduct and CE, never random.
- No polarity balancing or weighted loss.
- Use folds 2–4 for training, fold 1 for every selection decision, and leave fold 0 unused until Gate 1.

**Correction:** `344,490` is the authoritative declared pool only if it is already post-filter, post-dedup, and post-cap. Otherwise the training-set size is `N_post`; do not pad or resample to force `344,490`. The lock is “all surviving rows, with no random subsampling,” not a hard-coded count.

For every spectrum, require the accumulation contributions to be processed in a canonical order—for example sorted by `(edge_id, canonical_peak_key)` before summation. A naive reversed `+=` loop can still differ in the last floating-point bits. Exact peak-order invariance means `torch.equal`, not `allclose`.

Before cross-adduct graph reuse, assert that the graph is adduct/CE-independent; otherwise cache by `(canonical_SMILES, adduct)` rather than SMILES alone.

---

### 2. Model, loss, and optimizer

**Locked**

- Initialize strictly from `fiora_OS_v1.0.0_state.pt`; unchanged parameters JSON; strict load with no missing or unexpected keys.
- Patch `EdgePropertyPredictor.concat_node_pairs` using `_fixed_concat_node_pairs`.
- Replace `_compile_output` slice assignment with out-of-place `torch.cat`.
- Loss:
  - `GraphwiseKLLoss(normalize_targets=True, normalize_pred=True)`
  - no `weight_tensor`
  - no polarity weighting
- AdamW defaults: `betas=(0.9, 0.999)`, `eps=1e-8`.
- `weight_decay=1e-5`; no decay on any `.bias` or `layer_norms.*.weight`.
- Global gradient clipping: `1.0`.
- Dropout: `0.25`.
- Pure FP32: no autocast, no gradient scaler, TF32 disabled.
- Five epochs.
- Effective batch size: exactly 64.
- Linear warmup: 600 optimizer steps.
- Cosine decay after warmup to `5e-6` per parameter group.

Learning rates:

| Parameters | LR |
|---|---:|
| `node_embedding`, `edge_embedding`, graph layers/LayerNorms 0–4 | `2.5e-5` |
| Graph layers/LayerNorms 5–9 | `5.0e-5` |
| `edge_module`, `precursor_module` | `1.0e-4` |

A node/edge safety cap may change the microbatch size, but not the effective batch: accumulate until exactly 64 examples per optimizer update. The schedule is defined in those effective optimizer steps. For 344,490 rows that is 5,383 steps/epoch and 26,915 total steps.

**Correction:** five epochs is approximately **52 minutes** of pure optimization at 550 spectra/s, plus evaluation—not the earlier four-epoch, 40-minute estimate.

---

### 3. Inner-dev selection

**Locked**

Every epoch, using fold 1 only:

- Fixed deterministic stratified calibration sample: `2 polarities × 3 CEs × 200 spectra = 1,200`.
- Report entropy similarity, no-precursor entropy similarity, predicted-vs-true precursor probability, and KL.
- Evaluate all `P_HARD fold==1` and `P_2K fold==1`.
- Checkpoint metric:
  \[
  M_{fold1}=\frac{100M_{P\_HARD}+400M_{P\_2K}}{500}
  \]
- Select highest \(M_{fold1}\).
- Tie-break by macro entropy similarity; then by earlier epoch.

After freezing the epoch checkpoint:

- Fit stepped-CE weights `(w20,w40,w60)` per polarity on folds 2–4 only.
- Require a nonnegative simplex: `w_i >= 0`, `sum(w)=1`.
- Compare:
  - prob-space, spec-space, uniform `(1/3,1/3,1/3)`
  - timsTOF alone
  - `0.5*frozen + 0.5*timsTOF` in both prob-space and score-space.
- Evaluate every variant on fold-1 stepped spectra, fold-1 standalone MRR, and the unchanged 5-family ensemble.
- Select by highest 5-family weighted combined MRR; tie-break by standalone weighted MRR, then macro entropy similarity.
- Freeze this choice before Fold 0.

No fold-0 metric may influence checkpoint, mixer, fusion space, backbone blend, ensemble weight, or Y2 R1 gate.

---

## 4. Fold-0 gate thresholds

Let `B_*` denote the paired frozen-FIORA or frozen-S15 baseline on the exact same candidate lists.

### Gate 1 — standalone, Seed 1 only

All three must pass:

- `P_HARD_f0`: `MRR >= B_H + 0.0200`  
  With the supplied baseline, approximately `>= 0.7260`.
- `P_2K_f0`: `MRR >= B_2K + 0.0050`  
  With the supplied baseline, exactly approximately `>= 0.87556`.
- Combined N=500:  
  `MRR >= B_combined + 0.0080`, where `B_combined=(100*B_H+400*B_2K)/500`.

Do not impose `+0.020` on `P_2K`; that is not realistic near the current ceiling.

### Gate 2 — final ensemble and guards

The candidate must be the same S15-family configuration with only the FIORA block replaced:

- `P_HARD_f0` ensemble: `MRR >= B_ensemble_H + 0.0030`
- `P_2K_f0` ensemble: `MRR >= B_ensemble_2K + 0.0010`
- Weighted N=500 ensemble: `MRR >= B_ensemble_combined + 0.0014`

All other family predictions, blend weights, normalization, and Y2 R1 gate remain bit-identical.

Cold-decoy sidecar:

- Retrain the mirrored FIORA sidecar with the union of every Fold-0 true key and decoy molecule removed from folds 2–4.
- Keep the original Fold-0 query/decoy lists unchanged.
- Require:
  - cold `P_HARD` gain `>= +0.0015`
  - cold `P_2K` gain `>= +0.0005`
  - cold combined gain `>= +0.0007`
  - at least 50% of the corresponding warm ensemble gain retained on both panels.

External guard:

- `P_CB`, all N=120 ensemble: no more than `-0.0030` MRR versus the paired frozen-S15 baseline.
- `P_CB`, timsTOF N=80 ensemble: no more than `-0.0050`.
- Standalone selected FIORA component on timsTOF N=80: no more than `-0.0050`.
- Preflight must confirm zero `P_CB` true-key overlap with training; otherwise `P_CB` cannot be called external.

### Seed rule

One Seed-1 is sufficient **only** to pass Gate 1 and authorize exactly one Seed-2 replication run. A single seed is never sufficient for final promotion.

- If Seed 1 fails Gate 1: stop; do not train Seed 2.
- If Seed 1 passes: run exactly one Seed-2 with identical specification.
- Gate 2 requires both seeds to independently meet the unrestricted `P_HARD` and `P_2K` ensemble thresholds.
- No third seed, seed shopping, or post-Fold-0 threshold adjustment.
- Seed 1 remains the deployable artifact unless two-seed averaging was separately predeclared; do not choose or average based on Fold-0 performance.

## Mandatory acceptance tests

1. **Target invariance:** reverse and two additional permutations on all 120 measured real spectra plus shared-edge synthetic fixtures; assert exact `torch.equal`, `max_diff == 0.0`.
2. **Graph immutability:** byte/tensor checksum of every `Metabolite` graph identical before and after target construction.
3. **Aliasing:** build target A, target B, then A again; assert A is exactly unchanged and all targets have independent storage.
4. **Strict model load:** identical state-dict keys; no missing/unexpected parameters.
5. **Concat parity:** variably sized and permuted batches forward `<1e-6`; all-parameter backward parity `<1e-5`.
6. **Output compile parity:** same-device `torch.equal` forward result versus original, plus finite nonzero gradients.
7. **Optimizer partition:** every trainable tensor assigned exactly once; no-decay group contains only biases and LayerNorm weights.
8. **Leakage assertions:** zero eval-panel true-key overlap in training; reproduce `1,293/2,117` and `4,668/9,033` decoy-overlap audits after deduplication.
9. **Mixer assertions:** finite weights, nonnegative, sum to one within `1e-12`, fit only on folds 2–4.
10. **Gate freeze:** hash the frozen checkpoint, mixer, fusion choice, ensemble weights, and thresholds before the first Fold-0 run.

**Final lock: proceed with the above updated counts, canonical target accumulation, fixed effective batch schedule, relative ensemble gates, and conditional two-seed promotion.**