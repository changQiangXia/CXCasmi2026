I ran no shell commands, Python, network lookups, or sub-agents. This audit therefore treats every license, count, hash, and NIST-free claim below as **reported metadata that still requires artifact-level verification**.

# Part A — `S20a v1 = 0.501` autopsy

## The central forensic point

`S20a` was not a clean model experiment. It bundled at least three interventions:

1. Replaced half of Cell 10’s `v1` signal with `Spectrum-Long + S19-H1P`.
2. Changed Cell 33 from `N8 / timeout 3600` to `N12 / timeout 900`.
3. Added substantial new preprocessing cost, then subjected several late cells to session-time guards.

The endpoint score alone cannot prove which intervention caused `-0.025`, but the artifact design makes the following causal ordering much more likely than the alternative “S20-XPhys is intrinsically bad.”

## Most likely causes, ranked

### 1. P0: late-stage omission or deadline-induced fallback

This is currently the strongest explanation.

The run took `7h13m`, versus S12b’s approximately `4–5h`. Cell 33 was scheduled around `NB_T0 + 7.25h`; Cell 34 around `8.75h - 900s`; Cells 36–37 came later. If `NB_T0` corresponds to the run start, the notebook reached finalisation at almost exactly the point where Cell 33 was supposed to begin.

The single-threaded tautomer canonicalisation of every unique candidate in both evidence parquet files can plausibly consume the extra 1–2 hours. The result is not merely a slower run: it can mean that analogs, VT, frozen S2-v2, or Wave-7 either did not run, ran with reduced inputs, or were replaced by guards/fallbacks.

This must be checked before blaming S19-H1P’s model quality. Build a stage timeline from logs and verify:

- Cell 33 entered, exited, timed out, or was skipped.
- `analog_fpnet.py` return code and runtime.
- Number of analog rows produced versus S12b.
- Cell 34, 36, and 37 output existence and row counts.
- Any final submission assembled before a scheduled stage completed.

If late-stage outputs are missing, the most likely root cause is **runtime truncation caused by Cell 10 preprocessing, amplified by Cell 33 work**.

### 2. P0: Cell 10 violated the downstream feature contract

There are three separate contract violations here:

- H1P’s `comb_q = cos/0.07 + 2*fp` has a materially larger `neural_std` than v1/v80. Cell 10 aligned cosine and fingerprint components but not the total score scale. Consequently, nominal weights such as `0.50 * z(S19-H1P)` do not correspond to the intended effective contribution.
- `neural_ok = a & b & c` gives H1P power to veto every model. With H1P using `min_peaks=3`, a single H1P failure kills the complete neural route. That is not an abstention mechanism; it is a global gate controlled by the least compatible expert.
- The frozen `S2-v2` model was trained on the original `v1/v80` score distribution. Replacing that distribution upstream invalidates its training assumption, exactly the failure pattern previously associated with S16a/S16b/S16c2.

H1P’s uniform molecule sampling and heavy synthetic `enveda-180` share are an additional generalization risk. They are not necessary to explain the regression, but they make it more plausible that H1P contributed a systematically shifted score distribution.

### 3. P1: Cell 33’s `N12 / 900s` bundle caused loss of analog coverage

`TOP_NEIGHBOURS=12` by itself is not strongly implicated: kozykappa’s public `0.527` result used N12. The dangerous part is changing N12 and reducing timeout from 3600 to 900 simultaneously.

N12 increases graph construction work. If the subprocess exceeded 900 seconds, then:

- A caught timeout may silently produce fewer or no analog candidates.
- An uncaught timeout may abort the late route.
- The run may consume 15 minutes and still deliver nothing.

The correct conclusion is therefore not “N12 is bad.” It is:

> **N12 and a 900-second timeout must never be treated as equivalent to N12 with 3600 seconds. Inspect the return code, elapsed time, and output count.**

## Ironclad rule going forward

> **Freeze Cell 10 and every V66AG upstream feature contract in Pipeline A+. Never replace, reweight, rescale, or re-gate v1/v80 inside Cell 10 again. New science enters only as a post-fusion, independently scored, deadline-budgeted expert cell with its own validity mask, calibration, and rollback path.**

Operationally:

1. Cell 10’s output schema and SHA must be frozen for the incumbent route.
2. No expert can set another expert’s validity bit. Each expert emits its own `ok`, score, and confidence.
3. Scores are normalized and calibrated on training data before fusion.
4. `min_peaks`, model roster, feature order, and normalization are part of a versioned contract.
5. Altering an upstream feature distribution requires a new pipeline name and retraining every downstream consumer. It cannot be dropped into Pipeline A+.
6. Expensive transformations must be precomputed, cached, parallelized, and included in an end-to-end runtime simulation with at least 90 minutes of headroom.
7. Keep Cell 33 at `timeout=3600` unless a measured p95 proves 900 seconds is safe. Test N12 separately under the same timeout.

## How to interpret `59458787` when it lands

Define:

```text
Δ_add = LB(59458787) - 0.501
gap_to_incumbent = 0.526 - LB(59458787)
```

If execution logs show all S20a stages completed normally, `Δ_add` is the live effect of the **Cell 38 plus C1-guard bundle**. It is not quite the isolated effect of only `2xS20-XPhys-Fwd384`, because C1-Guarded Unanimous R1 can itself change final selection or prevent partial late-stage output.

Interpretation:

| S21 score | Interpretation |
|---|---|
| `≥ 0.526` | The bundle has enough live value to more than recover S20a’s loss. Next test locally must be `S12b + Cell38/C1`, not “promote S20a.” |
| `0.510–0.525` | The new cell helps on top of S20a, but S20a remains an invalid base. Determine whether the gain is genuine or deadline rescue. |
| approximately `0.501` | Cell 38/C1 is neutral on this route. |
| `< 0.501` | The bundle harms on top of S20a. Suspect guard suppression, runtime pressure, or candidate misranking. |

Even if S21 exceeds `0.526`, do not make it the new canonical baseline until the same addition is tested on the known-good S12b feature contract. Otherwise the hidden 0.501 regression remains unexplained and may reappear later.

---

# Part B — Complete public-resource triage

The important distinction is:

- A permissive license does not prove zero NIST-derived content.
- A CC0 claim does not prove an uploader had the right to relicense all source records.
- A trained checkpoint does not prove that its weights are real, trained, or clean.
- Candidate-structure overlap with hidden answers is generally intentional for retrieval; spectral-record or label overlap is not.
- `CC BY-NC-SA` should not be used in a prize-facing final artifact without explicit organizer/legal permission.
- `Unknown`, `Other`, or absent licenses are blocking issues.

## Group 1 — Catalogues and retrieval indexes

| # | Asset and audit | Gold-roadmap value and orthogonality | T4/integration cost | Verdict |
|---|---|---|---|---|
| 1 | `keithtyser/casmi26-open-pubchem-tier-v1`. Reported CC BY 4.0. Structures only, so no direct NIST-spectrum path; still verify PubChem/LOTUS/COCONUT provenance and attribution. No weights. Audit array lengths, partition offsets, FK/IK mapping, masses, duplicate rate, and fingerprint reproducibility. | Very high. Directly supplies the PubChem∪COCONUT candidate universe and replaces days of catalogue assembly/index construction. Orthogonal to all current ranking models because it changes candidate recall rather than scorer architecture. | High. `41.8 GB` compressed; fingerprints are roughly `120.6 GB` uncompressed. The 377 GB workstation can hold it, but T4 cannot scan it naively for each query. Requires mass/adduct partitions and top-K prefiltering. | `TEST-GATED — P0` |
| 2 | `prvsiyan/coconut-casmi26-candidates`. CC BY-NC-SA 4.0. Structures and fingerprints only. Internal size claim is inconsistent: a `378 MB` FP file inside a reportedly `166 MB` package should be explained. | Low incremental value because item 1 already includes COCONUT. NC/SA status creates prize and redistribution uncertainty. | Moderate memory, trivial integration, but licensing burden exceeds value. | `REJECT` for final route; research-only if legally approved |
| 3 | `abhirampanuganti/coconut-natural-products-december-2026`. Reported CC0. Structure-only CSV, so no direct spectral NIST path. Must verify that this is actually COCONUT 2.0 data and not an unattributed transform. | Moderate. Can supplement the COCONUT subset with newer records, but overlap with item 1 will likely be high. Useful chiefly for new-natural-product coverage. | Low; 577 MB CSV is manageable. Deduplicate by canonical structure and `ik14`. | `TEST-GATED — lower priority` |
| 4 | `rishavae/casmi-2026-candidate-database`. No valid license was supplied in the inventory. | Smaller and redundant relative to item 1. Its `18M + 460k` catalogue may offer different bioactivity filtering, but cannot be used safely without rights. | High relative to expected gain. | `REJECT` until an explicit license and provenance are documented |
| 5 | `christianakenyeres/pubchemlite-for-exposomics`. Reported CC BY 4.0. Structure and annotation data only. | Moderate-low orthogonality. PubChemLite could supply candidate priors or mass-window filtering, but not a new spectral representation. Useful as a reranking feature if its annotation distribution matches this challenge. | Low. | `TEST-GATED — low priority` |
| 6 | `iglovikov/casmi26-pubchem-fp` and `casmi26-vt-fp`. License reported as Unknown. | Potentially useful FPs, but there is no usable prize-safe route before licensing and exact fingerprint specification are known. Redundant with item 1 even if eventually legal. | Very high, `47–135 GB` and `24–61 GB`. | `REJECT` |

## Group 2 — External spectral libraries

| # | Asset and audit | Gold-roadmap value and orthogonality | T4/integration cost | Verdict |
|---|---|---|---|---|
| 7 | `aryanawasthiteykik/casmi26-gnps-community-cc0`. Reported CC0; `506,939` spectra and `59,039` structures, already nearly train-schema-compatible. The `GNPS-NIST14-MATCHES` exclusion is promising but is not sufficient proof of NIST-free status. Scan source-library names, comments, spectrum IDs, and exact hashes. Audit duplicate records, precursor correctness, adduct/polarity, and overlap with official train/dev and `enveda-np-examples`. | Very high. Largest immediate source for `S22-XPhys-NP` and `Peak×Frag Listwise`. The approximately 149k negative spectra directly address polarity imbalance and domain coverage. Does not overlap the molecular-prior role of our XPhys model but complements it. | Low-to-medium for T4: 425 MB data, but training must use library- and scaffold-grouped splits. Direct library matching should be calibrated as a separate high-precision expert, not blindly inserted. | `ADOPT NOW` into training/quarantine, with NIST and leakage gates controlling inference usage |
| 8 | `develuse/casmi26-own-extclean-primary`. Reported CC BY-SA 4.0; MassBank `2026.11` plus GNPS2 MULTIPLEX 1–6, SHA-verified. Independently verify each source’s rights and NIST status. | High quality but smaller than item 7. Excellent for clean training or an external validation panel. May overlap item 7 heavily. | Low. | `TRAIN-DATA ONLY` |
| 9 | `aryanawasthiteykik/casmi26-e180-not-in-train`. Reported CC BY 4.0; 14,471 spectra/3,719 structures, with the electron-mass correction. “Not in `train.parquet`” does not establish independence from benchmark or `enveda-np-examples`. Check full spectrum hashes, precursor masses, full `ik14`/InChIKey, Murcko scaffolds, and high-cosine near-duplicates. | High domain relevance for `S22-XPhys-NP`, especially Enveda-specific fragmentation. Could substantially improve tail performance if leakage-free. | Low. | `TRAIN-DATA ONLY` |
| 10 | `giamyy/massbank-msnlib-v2`. Apache 2.0 is reported, but an Apache software license does not automatically relicense MassBank/MSnLib records. Audit source-level rights and NIST provenance. Do not use its prebuilt folds as our CV-v4 folds. | Medium. Useful external spectra and candidate-ranking benchmark, but the 50-candidate folds may embed construction choices or source overlap. | Low-to-medium. | `TRAIN-DATA ONLY` |

## Group 3 — Pretrained models and ranker bundles

| # | Asset and audit | Gold-roadmap value and orthogonality | T4/integration cost | Verdict |
|---|---|---|---|---|
| 11 | `sid0sid/casmi26-v15-assets`. Reported CC0, MIT-derived DreaMS, 5-fold Murcko-disjoint OOF claims. Require training-corpus manifest, NIST-free attestation, fold-ID proof, and full random-weight test. Treat the bundled 213-feature ranker as opaque until its features and fold construction are reproduced. | Very high if genuine. DreaMS/spec2fp provide a genuinely different spectral-to-structure representation and candidate FP prediction. `dreams_np_best.pt` and spec2fp can feed XPhys, candidate reranking, or a residual expert. There is overlap risk with our own spectral encoders, so measure correlation and ablation. | High. 486 MB DreaMS plus multiple tensors/rankers; T4 compatibility, FP16 fallback, and batch latency must be measured. | `TEST-GATED — P0` |
| 12 | `develuse/casmi26-ultrams-head-20261206`. Reported Apache 2.0 and SHA-verified; official-train-only head with a published FRESHDEV improvement of `+0.02244` and a sensible swapped-label control. Verify the upstream UltraMS license and pretraining-data NIST status. | High. A frozen alternative spectral encoder plus 6,323-dimensional molecule tower supplies a complementary expert for CV-v4 and Pipeline B. Lower evidence risk than the other opaque model bundles. | Medium. 102 MB and a frozen head; still must test GPU memory, input normalization, and 400-query T4 latency. | `TEST-GATED — P0` |
| 13 | `aideesis/casmi26-dn-model-v1`. Reported CC0, but no independent training-corpus or NIST proof. A de novo model can generate plausible but wrong structures; its `merge_lib.py` must not become a direct answer source without confidence calibration. | Medium. Useful as a tail candidate generator for molecules absent from retrieval, and as augmentation for `S22-XPhys-NP`. It is not a replacement for a calibrated ranker. Twenty samples per query adds substantial error and latency. | High on T4 if run broadly. Start with top-3/top-5 samples only for weak-retrieval routes. | `TEST-GATED — tail only` |
| 14a | `andreastoescher/casmi26-msp-iceberg-t4-v1`. License reported as `Other`; terms, source spectra, and NIST status are unknown. | Cannot establish prize or redistribution eligibility. | Unassessed. | `REJECT` until explicit terms |
| 14b | `lugal39995/enveda-casmi26-sota-models`. Reported CC0, but name and contents are too vague without a model card and provenance. | Potentially useful if a real trained scorer, but must pass the same random-checkpoint and leakage battery. | Unknown; likely medium. | `TEST-GATED — low priority` |
| 14c | `ryotakaki/casmi26-own-scorer-v1/v80`. Reported Apache 2.0. Verify training data, official-split handling, and whether v80 is merely a renamed/overlapping public model. | Medium. Could provide an additional spectrum-scoring expert, but it may be substantially collinear with XPhys or S19. Only useful if leave-one-expert-out CV shows residual value. | Medium; scorer inference and candidate feature integration. | `TEST-GATED` |

## Group 4 — Kernels and techniques

| # | Asset and audit | Gold-roadmap value and orthogonality | T4/integration cost | Verdict |
|---|---|---|---|---|
| 15a | `kozykappa/casmi26-lb-0-527-6-scorer-fusion-analog-n12`. No explicit code license was supplied in the inventory. Reimplement the small N12 delta rather than copying code until cleared. Public LB gain is only `0.001` over `0.526`, so avoid treating N12 as a broad improvement without local evidence. | Medium-low. Useful primarily as confirmation that N12 was not catastrophically wrong under the public author’s route; not proof that it helps our Pipeline A+. | Low. | `TEST-GATED` |
| 15b | `dennis6886/casmi26-candidate-rank-stability`. Technique-focused. Audit whether it uses hidden labels, unstable folds, or candidate leakage. | Medium. Rank-stability or seed-variance gating could improve Listwise fusion and reduce brittle top-1 swaps. | Low. | `TEST-GATED` |
| 16 | `rishabhbafnaiiitd/casmi26-skip-weak-sims-guard-the-leader` v11 / Cell 48 `MergedLib`. Kernel and merged-library licenses were not established. The `250`-molecule self-validation may be tuning data, not a clean final test. Require source-by-source NIST audit, collision-energy normalization, and a new structure-disjoint validation set. | High targeted value. Collision-energy-matched rescue is one of the best mechanisms for weak spectra and Class-2 recall. The leader margin of `0.10` is sensible conservatism. | Low-to-medium inference cost, but high provenance/engineering burden. | `TEST-GATED`; reject any version without a source manifest |
| 17 | `cherie01/casmi26-rlite-generation-code`. MIT code, no apparent downloaded weights needed. Verify whether calibration/gating files assume a particular score distribution. | Medium-low. Could stabilize expert fusion by scaling and rejection thresholds, but calibration can suppress correct tail candidates. Use nested CV and report coverage loss. | Low. | `TEST-GATED — optional` |

## Portfolio conclusion from Part B

The safe legal/research core is:

1. `keithtyser` retrieval index.
2. GNPS community CC0 spectra.
3. `develuse` external-clean and Enveda-not-in-train spectra for training.
4. DreaMS/v15 components and the UltraMS head after weight validation.
5. MergeLib and de novo only as bounded tail experiments after provenance and leakage checks.

Reject all unknown-license catalogues and “Other” model bundles from the prize route.

---

# Part C — Top four public assets to combine with our models

## 1. `keithtyser` 94.3M candidate index

Use it as the candidate-universe and fingerprint-retrieval layer beneath our existing XPhys/listwise stack.

It accelerates the work because we avoid:

- Scraping and normalizing PubChem and LOTUS.
- Rebuilding millions of fingerprints.
- Creating our own stable row mapping and mass arrays.
- Auditing multiple incompatible catalogue versions.

It directly fits CV-v4 and `PubChem ∪ COCONUT` retrieval. The implementation should be mass/adduct-partitioned, with a cheap prefilter before fingerprint scoring.

### Mandatory verification

- Verify all file lengths, row counts, and partition offsets against the manifest.
- Reconstruct fingerprints for a stratified sample of at least 10,000 SMILES using the pinned RDKit version and fingerprint settings. Require exact agreement or a documented, reproducible conversion rule.
- Verify canonical SMILES, tautomer policy, `ik14`, full InChIKey, charge, and mass units on matched samples.
- Check duplicate structures and mapping collisions.
- Benchmark candidate recall at the planned K on frozen internal queries, not just random structures.
- Simulate 400 queries with the T4 memory/runtime model. The full 120 GB FP matrix cannot be scanned per query. Build a compact mass-partitioned retrieval artifact.
- Confirm no spectral fields or NIST-derived labels are present.
- Verify attribution requirements for CC BY 4.0 in generated manifests/documentation.

## 2. GNPS community CC0 spectra

Use it to train and validate `S22-XPhys-NP` and `Peak×Frag Listwise`, especially with negative-mode data.

It replaces days of spectrum collection, schema conversion, and polarity balancing. The large negative partition makes it particularly relevant to our Enveda-domain route.

### Mandatory verification

- Verify the reported total count, structure count, and per-library counts.
- Scan every metadata field, library name, comment, spectrum ID, and source field for `NIST`, `NIST14`, `NIST17`, `NIST20`, and known NIST library aliases.
- Require a source-library provenance table, not merely a corpus-level CC0 statement.
- Deduplicate by normalized peak hash, precursor/adduct/polarity key, and structure.
- Remove spectra whose structure identity is ambiguous or whose precursor mass is incompatible with the declared charge/adduct.
- Compute spectrum hash and high-cosine nearest-neighbor overlap against official train/dev and `enveda-np-examples`.
- Use library/scaffold-grouped CV. Random spectrum splits can leak the same molecule into train and validation.
- Train with shuffled labels as a control. A valid model must collapse to near chance under label shuffling.
- Calibrate any direct library-matching route separately. Do not merge it into consensus without coverage and precision estimates.

## 3. `sid0sid` DreaMS/spec2fp/v15 bundle

Use only the components that survive independent testing: DreaMS or spec2fp as a frozen molecular-prior expert, and selected ranker features in a new nested-CV Listwise model.

This can save 1–2 days of foundation-model training. It is especially useful for candidate FP reconstruction and for molecules with incomplete fragment evidence.

### Mandatory verification and random-demo-weight test

- Verify SHA-256 and license manifests for every checkpoint.
- Confirm the architecture, parameter names, and dimensions match the supplied code.
- Run 128 fixed probe spectra through loaded and fresh-random checkpoints. A real checkpoint must show substantially better structure/spectrum matching than random initialization.
- Measure embedding variance, effective rank, pairwise cosine diversity, and output entropy. Reject collapsed or near-constant representations.
- Test spectrum-shuffle and structure-label-shuffle controls. Genuine models must lose performance under both.
- Reproduce the supplied OOF score or at least stratified fold predictions. Require agreement with the reported fold design and a documented discrepancy.
- Verify that every OOF fold is disjoint by full InChIKey, `ik14`, canonical SMILES, and scaffold. Treat only scaffold-disjoint results as credible.
- Inspect the 213-feature ranker for target leakage, row IDs, query IDs, and features that are functions of the label.
- Correlate DreaMS embeddings and predicted FPs with our XPhys-derived features. Only add an expert if the residual correlation is low and leave-one-expert-out CV improves.
- Test FP16/FP32 on a T4-profile; a 4080 result using BF16 does not automatically transfer to T4.

## 4. `develuse` UltraMS head

Use the frozen UltraMS spectral embedding and 6,323-dimensional molecule tower as an independent expert in CV-v4 and Clean Pipeline B. It is the lowest-evidence-risk neural asset after the checks because its provided validation includes a FRESHDEV estimate, confidence interval, and swapped-label control.

It saves the cost of training an entirely separate foundation encoder and gives us an immediate orthogonality measurement.

### Mandatory verification

- Verify the archive and checkpoint SHA-256.
- Verify the upstream UltraMS model license and the unsupervised pretraining corpus’s NIST status.
- Load the head strictly and check for NaNs, zeroed layers, and unexpected missing/unused parameters.
- Reproduce the `297`-query FRESHDEV improvement and its confidence interval within reasonable numerical tolerance.
- Run the same fixed-spectrum, random-weight, shuffled-spectrum, and shuffled-label tests used for DreaMS.
- Verify that the molecule tower’s feature ordering, Morgan radii, MACCS version, and descriptor normalization match the implementation.
- Search checkpoint, config, and feature metadata for test IDs, query labels, or forbidden dataset names.
- Benchmark batch-one and batched latency on a T4-like configuration.
- Require a positive nested-CV residual after conditioning on XPhys and existing listwise features.

## Why this compresses the seven-day blueprint

The four assets change the critical path:

- **Retrieval work becomes ingestion and verification**, not scraping and index construction.
- **S22 and Peak×Frag get a large clean spectral corpus on day one**, including much-needed negative data.
- **Two independent pretrained spectral representations are available for residual testing**, instead of spending days training from scratch.
- **The remaining engineering effort moves directly into CV-v4 fusion and runtime constraints**, which is where the score is actually won.

A realistic saving is approximately three days: roughly two days from catalogue/index plus GNPS curation, and one day from pretrained representation work. The fourth day is preserved for legal/NIST checks, leakage tests, T4 simulation, and safe integration.

`aideesis` de novo and `MergedLib` should remain the fifth and sixth assets: use de novo only on weak retrieval coverage, and use MergedLib only after a complete source/NIST audit and an independently generated 250-molecule-like validation set.

---

# Part D — Six-hour action plan for December 7

No submissions are needed or permitted for this phase.

## 0:00–0:25 — Freeze the S20a forensic state

1. Hash the S20a notebook, all imported source files, package lockfile, final submission file, and available logs.
2. Build a cell timeline: start, end, exit code, timeout, and output row count for every cell.
3. Record explicitly whether Cell 33, Cell 34, Cell 36, and Cell 37 ran to completion.
4. Extract Cell 10 diagnostics:
   - `neural_ok` rate by model
   - H1P/v1/v80/spectrum-long score means and standard deviations
   - candidate overlap and missingness
   - distribution of final fused scores
5. Extract Cell 33 diagnostics:
   - subprocess return code
   - elapsed time
   - neighbor counts
   - number of analogs produced
6. Compare S12b and S20a final inference masks and identify whether the 0.501 file contains output from the late stages.
7. Save the result as `audit/s20a_forensics.json` and stop trying to infer causality from the aggregate LB score alone.

## 0:25–0:45 — Start legal/data quarantine

1. Start resumable downloads for:
   - the 94.3M index,
   - GNPS CC0 spectra,
   - DreaMS/v15 assets,
   - UltraMS head.
2. Do not begin with the unknown-license assets.
3. Store each asset in a separate quarantine directory with:
   - source URL
   - reported license
   - archive SHA-256
   - extracted manifest
   - file count
   - exact count of candidate, spectrum, and model files
4. Verify free disk before extraction. The index alone needs substantial workspace beyond the 41.8 GB archive.
5. Check S21 status once during this stage. Record its score when it appears; do not launch another submission.

## 0:45–1:45 — Audit the 94.3M retrieval index

Run the checks from Part C:

- Dimensions and partition offsets.
- Stratified fingerprint reconstruction.
- SMILES/InChIKey/mass consistency.
- Duplicate and collision rates.
- Provenance and license files.
- Candidate recall on internal query sets.
- Mass/adduct partitioning and top-K prefilter design.
- Simulated 400-query runtime and memory.

Output `audit/retrieval_qc.json`. The index does not enter production if any partition or fingerprint mapping is unreproducible.

## 1:45–2:45 — Audit and ingest GNPS

1. Verify archive hash, schemas, polarity fields, collision energies, precursor masses, and source labels.
2. Run the NIST denylist scan.
3. Run spectrum and structure overlap scans against official train/dev, Enveda examples, and candidate evidence.
4. Deduplicate records and report the count dropped by each rule.
5. Build a small frozen-spectrum baseline using both positive and negative data.
6. Use library-grouped or scaffold-grouped CV only.
7. Output `audit/gnps_qc.json` and a clean training-table manifest.

Do not run a large training job yet. The objective is to establish whether the corpus is safe, clean, and genuinely useful.

## 2:45–3:35 — Run the model checks

On the RTX 4080:

1. Verify DreaMS/spec2fp and UltraMS checkpoint loads and hashes.
2. Run fixed probes, random-weight controls, shuffled-spectrum controls, and shuffled-label controls.
3. Measure embedding variance and effective rank.
4. Reproduce the smallest available published validation result.
5. Inspect configurations and metadata for query IDs, hidden-set labels, and forbidden data references.
6. Test FP16/FP32 compatibility and record memory usage.

Output `audit/weights_qc.json`. Any checkpoint that cannot beat random initialization, collapses to near-constant outputs, or fails fold-disjointness is discarded.

## 3:35–4:35 — Build CV-v4 expert deltas

1. Extract frozen features from the two surviving pretrained models.
2. Add them as separate experts to a nested CV-v4 split.
3. Compare:
   - XPhys + current Listwise
   - XPhys + DreaMS
   - XPhys + UltraMS
   - XPhys + both
   - retrieval-only candidate changes
4. Report paired bootstrap intervals, leave-one-expert-out deltas, and correlation with existing features.
5. Do not tune thresholds on the same fold used for the final comparison.

Output `audit/cv4_expert_delta.parquet`.

## 4:35–5:25 — Test retrieval plus Listwise integration

1. Run the new candidate index against a frozen internal evaluation set.
2. Measure recall@K before and after the index replacement.
3. Feed the improved candidate pool into the existing XPhys/Listwise route.
4. Run a small paired experiment on weak and non-weak precursor groups.
5. Test `MergedLib` only conceptually at this point; do not merge unknown-source libraries.

Output a candidate-level report separating retrieval gains from ranking gains.

## 5:25–5:50 — Simulate the actual T4 route

1. Run the 400-query end-to-end shape, with no hidden labels.
2. Measure startup, data loading, canonicalisation, feature extraction, inference, and final assembly separately.
3. Verify that no stage is scheduled beyond the hard deadline.
4. Require at least 90 minutes of headroom.
5. Disable BF16-only assumptions and confirm an FP16/FP32 T4 path.
6. Compare total runtime against S12b’s 4–5 hours. The new route must not recreate S20a’s 7h13m failure mode.

## 5:50–6:00 — Lock decisions

Record:

- S20a’s verified failure mode.
- S21 score and whether it measures the cell-plus-guard bundle.
- The surviving public assets and their exact licenses.
- Which asset passed zero-NIST and leakage checks.
- Which expert produced a positive nested-CV residual.
- The next local experiment, preferably `S12b + one post-fusion expert`, not another Cell 10 mutation.
- No new live submission until the runtime simulation and local gate pass.