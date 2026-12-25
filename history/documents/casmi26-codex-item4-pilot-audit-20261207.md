# Hostile Audit Verdict

**Integrity: PASS with caveats. Scientific result: HARD KILL S26 frozen-residual reranking. Gold: conditional upside only, not an evidence-based forecast.**

The protected [cv42_manifest.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv42_ruler/cv42_manifest.json) remained unchanged throughout the audit:

```text
7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a
```

I did not invoke Kaggle, write repository files, or modify checkpoints/caches. Python ran with bytecode writes disabled.

## 1. Artifact and leakage verification

- Six-panel union reproduced exactly: **759,471 keys**, SHA-256 `cb69d2d24bd39fdc45713cc800749e55874a3612ee419fcef75a93eae9eb7458`.
- `train_slates.parquet`: **8,902 slates / 54,642 molecules**.
- `dev_slates.parquet`: **1,776 slates / 13,866 molecules**.
- Train/dev candidates or queries intersecting any panel key: **0**.
- Train/dev molecule-key overlap: **0**.
- Train/dev designated group-primary scaffold overlap: **0**.
- Every stored true position resolves to the declared query; K, spectra counts, slate IDs, and cache offsets are consistent.
- All six residual caches contain finite values; Tanimoto and predicted-cosine matrices are symmetric with unit diagonals.

One important qualification: “primary scaffold” is not the same as “every individual candidate scaffold.” I found **2,390 shared exact candidate Murcko scaffolds** and **248 shared query Murcko scaffolds** across train/dev because a formula group’s primary scaffold does not describe every constituent isomer. This passes the stated primary-scaffold criterion, but it must not be described as all-scaffold disjointness.

The clean slate split is also not a blanket proof that every frozen backbone is blind. One CB truth, `GACDQMDRPRGCTN`, appears in the original S20 training library, and jnliang’s missing signed training manifest prevents a global upstream-blindness certificate.

### Hidden shortcut audit

No candidate position embedding, absolute positional encoding, raw molecular graph embedding, adjacency tensor, atom token, SMILES token, molecule index, or scaffold embedding appears in [s26_slatediff_model.py](/root/autodl-tmp/enveda-casmi-2026/src/s26_slatediff_model.py). The checkpoint state dict contains no positional or graph modules. `torch.arange(K)` only identifies top-k elements; the self mask is a permutation-invariant diagonal.

WithTan is different: it explicitly receives a graph-derived candidate-to-candidate Tanimoto matrix. That is an intentional graph-similarity channel, not a hidden embedding.

I reproduced the equivariance results exactly:

| Arm | FP32 raw max error | FP32 standardized max error | FP64 max error |
|---|---:|---:|---:|
| Arm1 | `2.426e-05` | `1.452e-04` | `1.776e-15` |
| Arm2 NoTan | `4.601e-05` | `9.222e-05` | `2.665e-15` |
| Arm2 WithTan | `1.019e-04` | `2.202e-04` | `1.776e-15` |
| TanOnly | `2.384e-07` | `4.068e-06` | `3.331e-16` |

The quoted `2.4e-5..2.2e-4` range mixes raw and standardized errors. The behavior is normal FP32 reduction-order sensitivity in layernorm, softmax, matmul, and top-k; under FP64 it collapses to machine precision. A true position or graph shortcut would persist in FP64. The gate still fails C10 for the three neural arms because C10 uses the standardized FP32 threshold `<1e-5`; that is a numerical gate failure, not evidence of a hidden-position bug.

### Reporting defects found

- For hard/NP1500/tof2k, standalone `Scalar_4BB` is `0.82792/0.88188/0.90689` in the report, but `0.82567/0.88048/0.90260` in `extract_summary.json`. The cause is that `eval_standalone_mrr` assigns zero-score tie credit on S=0 slates; the extraction diagnostic sets their RR to zero. C1-fused headline results are not materially affected, but standalone numbers are not comparable across artifacts.
- tof2k has **118 extra duplicate candidate SMILES rows across 89 molecules**; these collapse in the SMILES-keyed score dictionaries. Re-evaluating S26 positionally instead of by dictionary changed all four tof2k fused scores by exactly `0.00000`, so it is a hygiene defect, not the source of the result.
- `tof2k_jn_scores` covers 1,990/2,000 molecules; the same ten molecules are absent from all four score files.

## 2. Independent metric reconstruction

I reimplemented same-slot, same-formula fusion and recomputed the following from raw predictions, panel rows, and scoring parquet. Scalar fusion uses lambda `0.40`; TanOnly uses its frozen lambda `0.15`.

| Panel | C0 | C1 | S20 stand. | C1+S20 | 4BB stand. | C1+4BB | TanOnly stand. | C1+TanOnly |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cb | `0.93169` | `0.93048` | `0.81580` | `0.93122 (+.00074)` | `0.83835` | `0.93213 (+.00165)` | `0.20305` | `0.93048 (+.00000)` |
| hard | `0.77617` | `0.78296` | `0.82647` | `0.78328 (+.00032)` | `0.82792` | `0.78217 (-.00079)` | `0.60792` | `0.78982 (+.00686)` |
| np1500 | `0.87313` | `0.87569` | `0.87111` | `0.87546 (-.00023)` | `0.88188` | `0.87560 (-.00009)` | `0.24037` | `0.87485 (-.00084)` |
| tof2k | `0.89764` | `0.89827` | `0.90046` | `0.89819 (-.00009)` | `0.90689` | `0.89823 (-.00004)` | `0.17064` | `0.89831 (+.00003)` |

C1 improves over C0 by `+0.00679` on hard, `+0.00257` on NP1500, and only `+0.00063` on tof2k; it loses `-0.00121` on cb.

My exact conservative recomputation of `PinR1 + 4BB_only` is:

```text
hard    0.78032   (C1 -0.00264)
np1500 0.87426   (C1 -0.00143)
tof2k  0.89592   (C1 -0.00235)
```

These are within roughly `0.0006` of the supplied `0.78041/0.87441/0.89532`; all remain below C1.

### Arm results and kill gate

| Arm | cb | hard | np1500 | tof2k | hard vs C1 | np vs C1 | tof2k vs C1 | Best oracle Δ np / tof |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Arm1 | `0.93196` | `0.78503` | `0.87541` | `0.89832` | `+0.00207` | `-0.00028` | `+0.00005` | `+.00026 / +.00033` |
| Arm2 NoTan | `0.93154` | `0.78547` | `0.87519` | `0.89782` | `+0.00251` | `-0.00050` | `-0.00046` | `+.00031 / -.00002` |
| Arm2 WithTan | `0.93129` | `0.78714` | `0.87537` | `0.89801` | `+0.00418` | `-0.00032` | `-0.00026` | `+.00037 / +.00016` |
| TanOnly | `0.93048` | `0.78982` | `0.87485` | `0.89831` | `+0.00686` | `-0.00084` | `+0.00003` | negative / negative |

All four are genuinely **KILL**:

- Arm1: fails C2, C3, C4, C5, C10, and seed agreement.
- Arm2 NoTan: fails C2, C3, C4, C5, C10; report also fails C9.
- Arm2 WithTan: fails C2, C3, C4, C5, C10.
- TanOnly: fails C2, C3, C4, C5, C6, and the shuffled-spectrum null.

Even the best oracle lambda never clears the required NP1500 or tof2k headroom. This is not a calibration miss.

## 3. The hard-panel truth-centroid artifact is real

“Centroid” means each candidate’s mean similarity to all other candidates, excluding itself.

| Panel | TanCentroid MRR / Top-1 | PredCosCentroid MRR / Top-1 |
|---|---:|---:|
| hard | `0.68520 / 0.536` | `0.32855 / 0.138` |
| np1500 | `0.22460 / 0.095` | `0.19853 / 0.081` |
| tof2k | `0.16590 / 0.052` | `0.15246 / 0.046` |

On hard, the truth’s mean Tanimoto centrality is `0.33327`, versus `0.25628` for decoys; on tof2k it is statistically identical, `0.16557` versus `0.16610`. The free spectrum-free TanOnly model scores `0.60792` on hard, with per-slate Spearman correlation to TanCentroid averaging `0.642` and median `0.763`.

Its hard fused gain is independently reproduced: `C1 0.78296 → 0.78982`, `+0.006864`, folds `[+.00698, -.00039, +.01265, +.01175, +.00333]`, 4/5 positive, scaffold-clustered 95% CI approximately `[+0.00310, +0.01090]`.

This is a benchmark construction artifact: train slates use 70% hardest Tanimoto regioisomers, and the hard panel similarly places the truth near the candidate-set structural center. **No future relational/candidate-set model may use hard alone as evidence of spectral capability or Gold potential.** It also contains the previously documented oracle query-mass defect.

### S=1 versus S=4

Values are mean paired RR delta versus C1:

| Arm | hard S=1 / S=4 | NP1500 S=1 / S=4 | tof2k S=1 / S=4 |
|---|---:|---:|---:|
| Arm1 | `+.00857 / +.00321` | `-.00239 / -.00050` | `-.00019 / +.00038` |
| Arm2 NoTan | `-.00182 / +.00305` | `-.00252 / -.00054` | `-.00181 / +.00041` |
| Arm2 WithTan | `-.00182 / +.00518` | `-.00219 / -.00011` | `-.00138 / +.00040` |
| TanOnly | `+.00500 / +.00821` | `+.00080 / -.00139` | `-.00001 / +.00003` |

Hard has only five S=1 slates, so that slice is not decision-grade. The spectrum-free TanOnly arm gains on both S=1 and especially S=4, proving that the hard “signal” is not confined to sparse spectra or explained only by spectral evidence.

## 4. Q3a: run one debiased S26 refinement?

**NO. HARD KILL S26 FROZEN-RESIDUAL RERANKING NOW.**

The proposed changes address known failure modes but do not create evidence:

- Removing Tanimoto and `pred_cos` removes the demonstrated centrality shortcut, but it also removes most of the pairwise signal that produced the apparent hard gain.
- Uniform non-centroid slates improve validity; they do not raise the measured NP or tof ceiling.
- Training already spans S=1..4; changing to uniform S counts is reweighting, not a new capability.
- The scalar skip cannot rescue the result: C1 plus Scalar S20 or 4BB is approximately flat or negative on NP1500 and tof2k.
- No arm, even at oracle lambda, exceeded `+0.00037` on NP1500 or `+0.00033` on tof2k.
- The pre-registered gate already terminated the hypothesis.

A debiased rerun would answer a different research question about leakage removal, not a Gold-critical question. Spending 30–40 minutes on it is not mathematically justified.

## 5. Q3b: remaining Gold path

The error budget says the main hidden-test bottleneck is not another tail transform. NP246 has 230 reachable truths, with only 197 in FPNet Top-25, 205 after D2, and 211 after D2+0.5DNX. Nineteen truths remain in ranks 26–100 after the blend. Hard/NP1500/tof2k already have Recall@25 `100%`; S26 could only reorder existing candidates there.

Gold requires about `+0.013`, roughly **5.2 rank-1-equivalent units across 400 molecules**. On the public subset this is only a few rank events and therefore noisy; private LB should drive selection.

| Rank | Lever | Realistic Public / Private EV | Feasibility | Decision |
|---:|---|---|---|---|
| 1 | **Recall-first Top-100/source union + protected-R1 listwise reranker** using existing FPNet, D2/DNX, jnliang and PubChem traces | Public `+0.004..+0.009`; Private `+0.006..+0.010`; upper tail `+0.012..+0.015` | Moderate; existing inference, compatible with T4/8.5h and Zero-NIST | **Only credible Gold path. GO as a 48–72h experiment.** Do not replace D2/DNX; union and rerank. |
| 2 | **`StrictMonoCont_PinR1` plus small OOF meta-calibration** | Public/Private `+0.001..+0.003` | High; deterministic, inexpensive, no new model | **Ship as the clean floor**, not as a Gold solution |
| 3 | **Narrow fragile Rank-1 unlock** on genuinely low-library, high-confidence candidates | Public `-0.002..+0.004`; Private `-0.002..+0.005`; central `~+0.001` | Compute-feasible but statistically fragile; one bad flip is large | **Conditional challenger only**, after retrieval and with independent families, zero C1 harm, and ≥20 events |
| — | From-scratch new forward/de-novo/retrieval backbone | No defensible positive central EV | Infeasible as a seven-day five-fold T4 bet; many failure stages | **Do not start from scratch.** Only adapt an already working pretrained checkpoint |

Execution order should be strict:

1. Freeze the `0.527` baseline.
2. Build a truth-blind Top-100/source union and measure Recall@25 and Recall@100 before training anything.
3. Advance only if `Recall@100 - Recall@25 >= 5 pp` and end-to-end clean MRR rises at least `+0.005`, with cb/no-R1 harm.
4. Add the continuous-base `PinR1` change.
5. Only then consider a calibrated meta-ranker or narrow R1 challenger.
6. Keep a conservative private-LB hedge; do not tune on the roughly 124-molecule public split.

**Final honest forecast:** central final score remains `0.530–0.533`. A successful candidate-recall expansion is the only route with enough measured headroom to reach `0.535–0.545`; Gold is an upper-tail outcome, not the modal forecast. More S26 training, additional Tanimoto balancing, another D2/DNX seed, mass-window tweaking, or global Rank-1 unlocking should not consume the remaining days.