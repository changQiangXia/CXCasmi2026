## Verdict

Track-1 is mechanically sound but **does not contain a credible path from `0.527` to `0.540+`**.

After removing the non-transferable mass-cluster effects and discounting the stage-rollback result:

- **Central realistic Track-1-only LB:** `0.529–0.531`
- **Optimistic Track-1-only ceiling:** `0.532–0.533`
- **`0.538` from post-processing, gating, slots, or mass windows:** not supported by the evidence
- **Gold:** requires one genuinely new full-slate isomer-ranking capability plus careful calibration. A new negative-mode forward simulator alone is not enough.

I would not currently forecast Gold. I would fund a 48-hour modeling pilot and only make a Gold forecast if it produces a clear residual over the existing 6P stack.

---

## 1. Integrity and code audit

The certified manifest is untouched:

```text
cv42_manifest.json
7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a
```

I rehashed the manifest’s checkpoints, scripts, import closure, parquet files, and certified outputs: **98/98 hashes passed**. The 19 Arm-1A reported means also reproduce from the output parquet.

### What is correct

- `Global_20ppm_Prior10` computes `ppm_dev` exclusively from candidate mass and query-derived `q_nm`; no truth mass enters the window or prior:
  - [cv42_item3_track1_ablation.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_item3_track1_ablation.py:378)
- `_tightest_cluster_nm` enforces the `count >= 2` guard and falls back to the median:
  - [cv42_item3_track1_ablation.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_item3_track1_ablation.py:105)
- `StrictMonoCont_PinR1` uses cumulative minima along the declared parent order and pins rank 1:
  - [cv42_item3_track1_ablation.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_item3_track1_ablation.py:585)
- The synthetic `np1500.base_score` defect is real: it still sorts the truth to rank 1 in all 1,500 molecules. Arm 1B correctly avoids it.
- Arm 1D independently reproduces: `4/4` wrong prefusion PubChem leaders repaired by Engine-2, `0/4` survived.

### Remaining issues

1. **The headline Arm-1A row is not atomic.**  
   `ClusterNM_8spec_Global20_Prior10` changes three things together: cluster mass, a global 20 ppm window, and a Gaussian prior. The individual arms permit a decomposition, but the `+0.01851` must not be called the isolated effect of cluster mass.

2. **The `hard` panel contains an oracle-mass artifact.**  
   Its `query_neutral_mass` was stored as the true mass, so the truth’s `cand_abs_ppm_cal` is exactly zero for all 500 molecules:
   - [build_hardiso_timstof500.py](/root/autodl-tmp/enveda-casmi-2026/scripts/build_hardiso_timstof500.py:355)

   Recomputing against measured query masses changes measured truth error to median `-1.55 ppm`, maximum `5.08 ppm`. StrictMono remains `+0.00681` versus the stored-mass `+0.00679`; removing the mass term entirely gives `+0.00739`. The artifact is real but **does not create the Arm-1B gain**.

3. **`library_max < 0.85` cannot be evaluated on `hard` or `np1500`.**  
   `hard` has no `library_max` column. In `np1500`, the column exists but is NaN for all 1,500 molecules. Only `cb` has usable `library_max`. Any claim of an exact combined guarded result across all three panels is unsupported.

4. **`effective_query_spectra.parquet` is not the NP250 benchmark.**  
   The candidate fixture contains only 12 molecules and 41 spectra. NP250 does not distribute spectra; the actual 1,184 Enveda-NP spectra were reconstructed from `input/train.parquet`. This distinction matters for any external reviewer trying to reproduce the transfer analysis.

---

## 2. Real-spectra transferability

The hidden test is unavailable. These results use the visible 400-molecule `test.parquet`, NP250, and the named local cohorts.

### Multimodal mass behavior

| Cohort | Molecules / spectra | Molecules with >10 ppm within-molecule mass range | >15 ppm | Cluster mode changes the window after guard |
|---|---:|---:|---:|---:|
| Visible Enveda test | `400 / 1,213` | `0` | `0` | `0` |
| NP250 Enveda timsTOF | `250 / 1,184` | `4` | `1` | `0` |
| `cb` raw replay | `120 / 1,563` | `4` | `4` | `0` |
| `tof2k` | `2,000 / 7,081` | `0` | `0` | `0` |
| `hard` | `500 / 3,190` | `0` | `0` | `0` |
| `np1500` external libraries | `1,500 / 3,668` | many | `24` | `4` |
| `sealed20` | `377 / 15,156` | — | `45` | `7`: `6` wins, `1` loss |

Visible test maximum spread is only **5.50 ppm**. NP250’s sole >15 ppm case is one corrupt `[M-H]-`-derived outlier among nine otherwise agreeing spectra; the `count >= 2` guard correctly keeps the median, so ClusterNM makes no window change.

### `sealed20` is a library-annotation artifact

Of the six positive ClusterNM events, all are in the `np` domain. Five have at least two source libraries and one GNPS-only case still has a **257,210 ppm** apparent mass disagreement. The six improvements involve within-molecule ranges from roughly **5,644 to 257,210 ppm**, or `0.56%–25.7%` mass disagreement. The one loss is a five-library `nplib` mixture with a `477 ppm` spread.

Those are metadata/adduct/library-annotation failures, not behavior seen in Enveda clean timsTOF spectra. The same pattern holds for MultiModeUnion: all nine improvements are from GNPS/drug-plus or external NP libraries and involve spreads from `1,860` to `53,587 ppm`.

**Conclusion:** `ClusterNM_8spec` and `MultiModeUnion` are near-zero transfer. On visible Enveda test, their trigger probability is literally `0/400`.

### Polarization and 4P fallback

“Negative mode” is not equivalent to losing ICEBERG and GLACIER. Only a molecule with no usable positive spectrum/proxy falls from 6P to 4P.

| Cohort | Pos-only | Dual | Neg-only | Any non-`[M+H]+` | Exact 4P fallback |
|---|---:|---:|---:|---:|---:|
| Visible test | `276 (69.0%)` | `97 (24.3%)` | `27 (6.8%)` | `142 (35.5%)` | `27 (6.8%)` |
| NP250 | `102 (40.8%)` | `130 (52.0%)` | `18 (7.2%)` | `184 (73.6%)` | `18 (7.2%)` |
| `cb` | `64 (53.3%)` | `49 (40.8%)` | `7 (5.8%)` | `75 (62.5%)` | `10 (8.3%)` |
| `tof2k` | `900 (45.0%)` | `600 (30.0%)` | `500 (25.0%)` | `1,338 (66.9%)` | `563 (28.2%)` |
| `hard` | `300 (60.0%)` | `168 (33.6%)` | `32 (6.4%)` | `342 (68.4%)` | `63 (12.6%)` |
| `np1500` | `578 (38.5%)` | `750 (50.0%)` | `172 (11.5%)` | `1,048 (69.9%)` | `209 (13.9%)` |

The current ICE filter is positive `[M+H]+/[M+Na]+` only at [fuse.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-iceberg/fuse.py:54). The current GL path adds `[M+H]+` plus NH4/H2O-loss proxies at [cell36_decoded.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/cell36/cell36_decoded.py:116).

So, yes, there is a negative/all-adduct blind spot, but it caps at roughly **6.8% of visible molecules** for 4P and another **1.75%** for 5P. It cannot close `+0.013` by itself.

---

## 3. Is `Global_20ppm_Prior10` new?

No. It is clean but mostly redundant with the live pipeline:

- V66AG Engine-1 already feeds `mass_ppm` and `mass_ppm_rank` into LightGBM:
  - [engine.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/working/baseline-smoke5/v43_v4code/casmi/engine.py:75)
  - [engine.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/working/baseline-smoke5/v43_v4code/casmi/engine.py:444)
- The live configuration also has the V8 mass prior/rank-1 rule, 3 ppm dual-mode mass synchronization, and `bio_mass_score`.
- The formula-consensus scorer in Cell 36 still incorporates a 5 ppm mass Gaussian even with `w_spec=0`.

Direct transfer probes:

- **NP250:** measured-vs-truth mass error has median `1.49 ppm`, maximum `8.77 ppm`, and **zero** molecules beyond 10 ppm. Adding `-(ppm/10)^2` to the replayed V66AG ranker changes **0/250 rank outcomes**.
- **`tof2k`:** adding another Gaussian to the already mass-aware incumbent changes MRR by only `+0.00019`.
- **`hard`:** `+0.000027`.
- **`np1500`:** `-0.00569`; its large mass errors are dominated by external-library/adduct corruption, not Enveda precursor behavior.

The sealed20 `+0.00337` on the 355 in-10 ppm groups happens because `Prod + 1.0D2` contains only fingerprint/product cosine and has no mass feature. Adding mass there tests a genuinely missing feature. Adding the same feature after V66AG/6P largely measures it twice.

**Verdict:** keep precursor-mass conditioning; do not wire another global 20 ppm Gaussian prior into the final stack.

---

## 4. Arm 1B live-wiring and exact gated results

### Mechanical leakage

`StrictMonoCont_PinR1` itself is clean. It uses fold-OOF continuous scores and only imposes a monotone score along the existing parent order.

The problem is `EvidenceRRF_PinR1`. Its `main_rank`, `prefusion_rank`, and `engine2_rank` are upstream stage decisions. This repository previously identified them as a rollback shortcut on Cohort B and explicitly excluded them from later models:

- [s1_s2_features.py](/root/autodl-tmp/enveda-casmi-2026/src/s1_s2_features.py:4)

The `+0.00369` is not a new spectral signal. It comes from six changed molecules:

- low-lib truth rank `18 -> 10`
- low-lib truth rank `21 -> 16`
- two low-lib truth ranks `3 -> 2`
- one high-lib truth rank `5 -> 3`
- one high-lib truth rank `3 -> 4`

Thus it mostly reapplies earlier engine consensus and can undo later formula/ICE/GL/6P changes.

### Exact `lib_max < 0.85` results

| Panel / operator | Δ MRR@25 | 95% CI | W/L | Scaffold Δ |
|---|---:|---:|---:|---:|
| `cb`, EvidenceRRF, low-lib | `+0.00327` | `[+0.00012,+0.00781]` | `4W/0L` | `+0.00341` |
| `cb`, Strict/Linear, low-lib | `-0.00052` | `[-0.00208,+0.00040]` | `2W/1L` | `-0.00054` |
| `hard`, Strict all | `+0.00679` | `[+0.00340,+0.01042]` | `40W/7L` | `+0.00551` |
| `np1500`, Strict all | `+0.00257` | `[+0.00076,+0.00440]` | `63W/30L` | `+0.00174` |
| Combined `hard+np1500`, Strict | `+0.00362` | `[+0.00200,+0.00527]` | `103W/37L` | `+0.00259` |

The `cb` EvidenceRRF gate is encouraging but only changes two folds and has no independent hard/NP confirmation because those panels cannot compute the gate. It should remain a diagnostic, not a promoted live rule.

### Live feasibility

- **EvidenceRRF:** directly computable from `frozen_candidate_evidence.parquet`; the exporter writes `main_rank` and `engine2_rank` for every candidate:
  - [export_evidence.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/working/baseline-smoke5/p2s_code/export_evidence.py:25)
- **StrictMono:** not directly computable from the current Cell-36 artifacts. `frozen_candidate_evidence` does not export the upstream continuous score. Using `1/(rank+2)` monotonized is a no-op.
- **`lib_max` guard:** available query-wide, but must fail closed when evidence coverage is incomplete. The checked-in smoke evidence contains full lists for only 12 molecules.

Realistic live contribution from Arm 1B if wired conservatively:

```text
StrictMono cascade: +0.001 to +0.003 LB
EvidenceRRF:         0 to -0.001 LB after rollback risk
Combined:            +0.001 to +0.003 LB
```

---

## 5. Arm 1C high-library anomaly

`lib_max >= 0.90 & r1_score < 0` occurs in:

| Class | High-lib molecules | Negative `r1_score` |
|---|---:|---:|
| Class 1 | `64` | `2` |
| Class 2 | `9` | `2` |
| Class 3a | `9` | `5` |

The five Class-3a cases are BLG, JYX, RGN, XGY, and ZFX. JYX is already at rank 2; the other four are the four misses.

Relaxing the PubChem merge gate for this condition produced:

- `C1 Δ = 0.00000`
- `C2 Δ = 0.00000`
- `C3a Δ = +0.00400` (`4W/0L`)
- Four truths entered at rank 4
- **E2E panel delta = `+0.00080`**

So it is empirically zero-harm on this panel, but the condition is not semantically specific: three of the nine flagged molecules are already at rank 1. It is safe only because the merge does not move those leaders. Forcing a PubChem candidate to rank 1 would reintroduce real C1/C2 risk.

**Verdict:** `+0.000` to `+0.001` live. Not a Gold lever.

---

## 6. Gold-gap verdict

Gold requires approximately:

```text
0.540 - 0.527 = +0.013
+0.013 × 400 ≈ 5.2 rank-1-equivalent units
```

That is roughly five missing truths becoming rank 1, or about ten rank-2 truths becoming rank 1.

### What the evidence proves

- Sealed20’s in-window errors are **94.8% same-formula**, only 5.2% cross-formula.
- On NP246’s PubChem Top-100, all **230/230 present truths are already inside the top 100**.
- FPNet places `197/230` in Top-25; D2 `205/230`; D2+0.5DNX `211/230`.
- Therefore the immediate bottleneck is not another 94M-structure catalogue. It is selecting and ranking the correct isomer from candidates already present.
- V11 already covers the proposed “all-adduct, positive/negative, multi-CE, same-formula, multi-spectrum” idea:
  - [v11_isomer_crossphys_kit.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/kits/v11_isomer_crossphys_kit.py:6)
  - It explicitly selects up to four cross-polarity/cross-CE spectra.
  - It performs candidate-conditioned peak/atom cross-attention.
  - It trains with a same-formula slate softmax at [v11_isomer_crossphys_kit.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/kits/v11_isomer_crossphys_kit.py:824).

A new “ICEBERG/GLACIER all-adduct generator” would therefore be substantially redundant. The missing architecture is a **candidate-to-candidate relational reranker**, not another independent query-candidate scorer.

## Recommended modeling portfolio

| Rank | Option | Realistic live ceiling | Why |
|---:|---|---:|---|
| **1** | **Full-slate Peak×Fragment candidate-set transformer** over Top-64/100 | `+0.006–0.012` | Attacks the dominant same-formula errors and the 19–33 truths outside Top-25; explicitly compares candidate isomers rather than scoring each independently |
| **2** | **Calibrated cross-source listwise meta-ranker** using OOF traces from FPNet, D2, PubChem, V10/V11, ICE/GL | `+0.002–0.005` | Cheap, feasible, and likely needed to convert the new scorer and retrieval changes into rank gains |
| **3** | **Top-100 allocation / stronger candidate routing** | `+0.003–0.008` with #1; near zero alone | NP246 has 19 truths still below rank 25 after the D2/DNX blend |
| **4** | **All-adduct negative/CE specialist** | `+0.001–0.004` | Useful for 4P/5P molecules, especially `tof2k`, but only 6.8% of visible test is 4P and V11 already handles negative/multi-CE |
| **5** | **De-novo / Spec2Mol / RAG analog generator** | `-0.002–+0.005`, high variance | Only useful as a tail candidate source for retrieval-absent structures; a from-scratch model is not a six-day Gold bet |

The high-ceiling model should make one genuinely new comparison:

```text
multi-spectrum query
  × K candidate structures
  × candidate-to-candidate isomer relationships
  × literal peak-to-fragment/neutral-loss evidence
  → one jointly calibrated candidate-slate posterior
```

V11 already scores the `(query, candidate)` pairs. The added value must come from **candidate-set context**: pairwise Tanimoto/substructure relationships, shared-vs-unique explained peaks, differential neutral losses, candidate-source calibration, and explicit competition among isomers. Freeze or lightly adapt V11 rather than training another foundation backbone from scratch.

### Kill gates for the 48-hour pilot

Advance only if all are true:

- same-formula MRR improves by at least `+0.008` over the existing 6P stack;
- Top-25 recall improves on the full Top-100 candidate trace;
- at least `+0.005` paired end-to-end MRR on real timsTOF data;
- no controlled panel regresses by more than `0.002`;
- the new model’s score residual versus existing 6P has meaningful variance, not correlation above roughly `0.98`;
- five identity/scaffold-disjoint folds, not random spectrum folds;
- T4 inference remains below roughly 5.5 hours with the current pipeline.

If the pilot misses those marks, Gold should be treated as out of reach rather than patched with more post-processing.

## Final realistic forecast

```text
Track-1 post-processing alone:       0.529–0.531 central
Optimistic post-processing ceiling:  0.532–0.533
Successful full-slate model:         0.535–0.545 possible
0.550+ on current data:              needs a second independent
                                     retrieval/library or model breakthrough
```

The only defensible Gold strategy left is to make one concentrated modeling bet on **full candidate-slate hard-isomer ranking**, then use a small OOF meta-ranker for calibration. More ClusterNM, mass windows, slot expansion, or EvidenceRRF tuning will not close the gap.

No workspace files, Kaggle state, or submissions were modified; all independent checks used `.mamba-repro312/bin/python -B`.