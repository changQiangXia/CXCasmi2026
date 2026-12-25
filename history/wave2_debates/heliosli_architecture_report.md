# Heliosli Deep-Dive Architecture & Methodology Report (`0.531 -> 0.541 #53`)

> **Audit Scope**: Full code-level analysis of `heliosli`'s public CASMI 2026 kernels (`v0..v4-final`), 10 public datasets (`rr-v3`, `pxv2-deploy`, `m5-v2d`, `j2-judge`, `joint-ranker`, `rt-np`, `frigid-e1`, `denovo-v3`, `analyticon-megx`, and Dec 9 `casmi26-regio-xl-ckpt` metadata/training curve). Strictly methodology & architecture study (zero third-party weights used).

---

## 1. Core Thesis: Why `heliosli` Jumped `0.531 -> 0.541 (+0.010)` While `R2-25` Stacking Stalled at `0.531`

Our `S35` (`V12-XL`) proved that adding a stronger **independent per-candidate forward-fragmentation scorer** inside `sanpier 0.531`'s `KEEP1=True` `e160` + `c2a cap=15` slot yields `< +0.001` on Public LB.

`heliosli` broke out to **`0.541 (#53)`** (just 7 hours after uploading `casmi26-regio-xl-ckpt` on `2026-12-09 16:05 UTC`) by attacking **THREE structural bottlenecks** that `sanpier 0.531` leaves untouched:

1. **Paradigm Shift in Isomer Scoring (`Regio-XL` 61.5M + `PX v2`) — From Independent Scalar Cosine -> Peak-Level Cross-Candidate Slate Comparison + Absent/Unexplained Peak Detection!**
2. **True Multi-Stage Rank-1 Adjudication (`GP1` Low-Confidence Gate + Pairwise Comparator + `J2` Physical-Chemistry/Prior Judge) + Training-Structure Debiasing (`RR-v3 FREEZE/DEBIAS`)!**
3. **Full-Universe Recall & Pre-Fusion (`CV-JOINT` over ALL PubChem-tier + NPDB isomers -> Top-20 Pairwise Adjudication, plus `FRIGID/DeNovo` on 2nd T4)!**

---

## 2. Crown Jewel Discovery: `Regio-XL` (`61.46M` params, `2026-12-09 16:05 UTC`)

From `best_regio_xl_ema.pt` config/tensor topology & 10-epoch `train_history.json` (`73.7 min/ep`, ~12.3h total):

### Architecture Topology
```
cfg = {
  d=512, n_heads=8, dropout=0.1,
  gnn_layers=6 (+ global_blocks), max_atoms=112, max_frags=192,
  adduct_offs=(25, 2, 14), adduct_acts=(25, 2, 14),   # 14 exact ion/H-shift/NL channels per (adduct, mode)!
  spec_layers=4, max_specs=6, peaks_per_spec=40, ce_centers=(10,),
  cross_layers=3,                                      # Exact-Mass Peak <-> Fragment Cross-Attention!
  peak_slate_layers=2,                                 # PEAK-LEVEL CROSS-CANDIDATE SLATE ATTENTION!
  cand_set_layers=3,                                   # CANDIDATE-SET TRANSFORMER OVER WHOLE SLATE!
}
```
### Key Innovations vs Our `V12-XL` / `V14`
1. **Multi-Spectrum Joint Encoding (`max_specs=6 × 40 peaks`, 10 CE RBF centers)**: Reads all collision energies & dual polarities jointly (no information-destroying spectrum merging).
2. **Exact-Mass Peak ↔ Fragment Cross-Attention (`cross_layers=3`)**: Unlike our failed blind `Peak↔Atom` (`V13=0.161`) and unlike scalar dot-product `V12/V14`, it uses **exact-mass fragmentation physics (`192` fragments × `14` adduct-conditioned channels)** as the bridge for deep cross-attention between observed peaks and molecular substructures/cleavage sites!
3. **`peak_slate_layers=2` (Peak-Level Cross-Candidate Attention)**: **THE BIGGEST ARCHITECTURAL DIFFERENCE.** At every observed peak $p$, all candidates in the same-formula slate attend to each other. Instead of comparing two isolated scalar cosine scores, the network directly sees *"Candidate A explains peak $m/z=167.034$ via a clean 1-bond cleavage while Candidates B–K miss it or need a 2-bond +2H rearrangement!"*
4. **`cand_set_layers=3` (Listwise Candidate-Set Transformer)**: Global slate comparison before `score_head (536 -> 256 -> 1)`.
5. **Explicit Unexplained-Peak & Truth-Absent Novelty Heads**:
   - `unexp_peak_proj (1549->512)` + `peak_novel_head (525->256->1)` + `unexp_pool_w` + `slate_nov_norm (12)`
   - `absent_head (1548->512->256->1)` -> directly evaluated on **`val_absent_timstof (282 pairs): AUROC 0.612 -> 0.696, TPR@1% 5.7% -> 17.0%`**!
   - Solves TWO problems simultaneously: (a) forces the encoder to penalize peak-level contradictions ruthlessly; (b) provides a calibrated **Rank-1 uncertainty / truth-absent signal** telling the pipeline *when* Rank-1 is wrong or the truth is missing from the slate!

### 10-Epoch Convergence Curve (`train_history.json`)
- `tb_e180 (n=167)`: `MRR 0.7880 -> 0.8302` (`T1 0.7485`, **`gt450_mrr = 0.9167`**!)
- `ta_nov100_c3 (n=36, novel Class-3)`: `MRR 0.5772 -> 0.6079` (`gt450 = 0.7476`)
- `tb_npex (n=120)`: `MRR 0.2134 -> 0.2777` (still climbing monotonically at ep10!)
- `val_absent_timstof (282 pairs)`: `AUROC 0.6120 -> 0.6958` (`TPR@1% 0.0567 -> 0.1702`)
- `shuf_e180_mrr`: `0.2371–0.2612` (zero shortcut / strong shuffle collapse!)

---

## 3. Six Additional High-Leverage Engineering Principles from `heliosli`'s Full Stack

1. **`PX v2` (`px_model.py`, `px_data.py`) — Neutral-Loss Attention Bias + Absent-Fragment Tokens + Antisymmetric Multi-Spectrum Pairwise Comparator**:
   - Peak self-attention gets a **41-channel neutral-loss relation bias** (20 common monoisotopic neutral losses ±0.005 Da, fwd/bwd/self).
   - Token-to-atom cross-attention gets **exact fragment-match bias (`share`, `cut_in`, `cut_out`)**.
   - Samples **`N_ABS = 16` absent fragments** (`typ=2, lab=0`, 4× preference for 1-cut) so the forward head is penalized for predicting intense fragments that are missing from the observed spectrum!
   - **Antisymmetric Pairwise Comparator**: `z(A, B) = 0.5 * (f(A, B) - f(B, A)) + beta * sum_s delta_s` across up to 4 distinct-CE spectra, guaranteeing exact `P(A>B) + P(B>A) = 1`.
2. **Training-Structure Distribution Shift Discovery (`rr_v3.py`, `rr_data.py`)**:
   - **Critical Finding**: Discriminative/listwise rerankers trained with `train.parquet` truths vs `PubChem/COCONUT` decoys learn a **`-0.34 SD` bias against training-set structures** (or conversely a "library-likeness" shortcut)!
   - **Two Fixes**:
     * **Training-time (`rr_data.py`)**: `decoy_pop="spectra"` (decoys from same population as truths) + `synth` (ICEBERG spectra of COCONUT-only molecules as truths) + **`TEST_ADDUCTS` filter** (drop 13% dimers/multimers absent from test!).
     * **Inference-time (`rr_v3.py`)**: **`FREEZE` / `DEBIAS`** — check `in_train` (`ik14 in train_ik14`) so Class-1 hidden-test truths are NEVER demoted by training-set bias! (Note: we NEVER checked whether our `V12-XL-Full` has an `in_train` offset!)
3. **Calibrated Rank-1 Uncertainty Gating (`GP1` + `M5` + `J2P`)**:
   - `GP1` (Cell 25): L2 logistic over multi-engine agreement (`v2, main, engine2, prefusion, pubchem, ice, gl, rr3` top-1 & gap, `n_agree`, `train1`, `lib_max`) isolates the **bottom 30% lists (`P1_LOW`)** where Rank-1 accuracy is only **22%** (vs **56%** elsewhere!).
   - **Decoupled "When to Swap" vs "Who Wins" (`J2P`)**: `M5` decides *whether* Rank-1 is broken (only in `P1_LOW`/`np` when `lib < 0.90` and pairwise `z > tau`), then `J2` multi-evidence judge picks *which* challenger takes Rank-1 — including **physical-chemistry `adduct × functional-group` interactions** (`[M-H]- × acid/phenol`, `[M+Na]+ × glycoside/ester`, `[M+NH4]+ × amine/ester`, `[M-H2O+H]+ × tertiary alcohol`)!
4. **Full-Universe Retrieval + Pairwise Rerank (`CV-JOINT`, Cell 26)**:
   - Doesn't stay trapped inside Top-25! Unions `Top-120` channel score + `Top-120` `RT` dual-encoder over ALL PubChem-tier + NPDB (`COCONUT + LIPID MAPS + HMDB`) same-formula isomers -> `LightGBM LambdaRank` -> runs **`PX v2` pairwise comparator on Top-20** -> directly replaces Rank-1 when `comb margin >= 2.66` (91% vs 0.8% precision in-domain) or inserts at Rank-2 (`>= 0.58`)!
5. **Instrument-Specific Noise & Peak Absence Calibration (`d5_noise.json`, `M5`)**:
   - Empirically tabulates `p_present_other`, `p_absent_other`, `sd_log10` by `(instrument_type, intensity_bin)` (`timsTOF` vs `Orbitrap` vs `QTOF`), plus custom-trained `ICEBERG` (`fullT`).
6. **2nd-T4 Asynchronous De Novo Generation (`FRIGID + E1` / `DeNovo v3`)**:
   - Runs `MIST` subformula-tree encoder + `FRIGID` discrete diffusion formula-filtered generator on `CUDA_VISIBLE_DEVICES=1` for `7.6 h` in parallel, inserting `sim >= 0.7, heavy_atoms <= 30` at Rank-2 (targets Class-3 completely novel molecules absent from all databases!).

---

## 4. Contrast: `cosmorin` (`0.532`, `+0.001`) vs `heliosli` (`0.541`, `+0.010`)
- **`cosmorin/casmi26-0532-repro-iter17-keep1` (`0.532 #314`)**: Stacked **8 diverse self-trained architectures** (`EM-FPFormer`, `SpecConvResNet`, `CrossAttn-SpecMol v3`, `IsoSet-CrossAttn v2`, `MolGraph-2D v2`, `AtomPeak-Bridge v1`, `FragDiff-EMFormer v2`, `FragDiff-Bridge v1`) + `e160 4P` via Hybrid Z-RRF on `R2–25 KEEP1=True` (`lib < 0.80`) -> **only `+0.001` (`0.531 -> 0.532`)**! This independently confirms our finding: **`R2–25 KEEP1` has a hard ~`+0.001–0.002` ceiling!**
- **`heliosli` (`0.541 #53`, `+0.010`)**: Broke through `0.531` by **leaving `R2–25 KEEP1` behind** — building **`Regio-XL` (`Peak↔Frag` + `Peak-Slate` + `Cand-Set` + `Unexp/Absent` head)** and **high-precision Rank-1 adjudication + full-universe retrieval**!
