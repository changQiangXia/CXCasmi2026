**Verdict: `APPROVED_CONTINGENT_ON_T4_GREEN` for Submission #2 (`2/2`).**

No supplied evidence reveals a blocking defect. If the T4 run finishes green and passes every receipt below, fire the second submission without waiting for `59456704`. A green kernel alone is insufficient: the commit smoke must prove runtime, provenance, fail-closed behavior, and local/T4 decision parity.

**Adversarial findings**

1. **The hidden `cb`/bio-prior risk is reduced, not eliminated.**  
   The networks use no explicit bio-fingerprint or retrieval, but training on `train.parquet` still learns an implicit structural and fragmentation prior. Both seeds share the architecture, objective, and training corpus, so “unanimous” seeds suppress seed-specific variance, not common systematic bias. The 120-molecule `cb` subset is encouraging, particularly `0/120` Rank-1 swaps, but is not a proof of zero hidden bio-isomer regressions. Exact-formula restriction, low-`library_max` eligibility, dual `1.50σ` thresholds, `raw_gain >= 0.06`, and `raw_similarity >= 0.40` make the residual risk acceptable for an aggressive second slot.

2. **The library guard is airtight for high-confidence Rank-1 promotion, but not for all Top-25 movement.**  
   With missing evidence defaulted to `libmax=1.0`, Step 2 cannot promote over an unknown/high-confidence Rank-1. This is the correct fail-closed direction. However, Step 1 remains active on ranks 2–25 and can reorder high-confidence candidates within their formula slots. The local `cb` incremental score of `-0.00002` despite `0/120` Rank-1 swaps confirms that the guard is not a global no-regression guarantee.  
   The safety claim therefore must be: “no Class-1 Rank-1 promotion,” not “no possible regression of any Class-1 candidate.” Also require explicit finite-value handling: absent file, absent row, duplicate key, NaN, malformed formula, or invalid SMILES must block that molecule’s promotion rather than being coerced into an active case through `fillna(0)`.

3. **One evidence gap remains: `S19_k1` versus the actual `S20a v1` predecessor.**  
   The displayed CV results are for `S12b -> S19_k1 -> Cell 38`, while the deployed artifact is `S20a v1 -> Cell 38`. Unless `S19_k1` is provably the exact Rank-1 order and evidence state produced by `S20a v1`, the CV is not strictly end-to-end for the submitted predecessor. Before firing, require matching hashes for pre-Cell-38 `submission.csv`, candidate evidence, formulas, and rank order, or an exact local `S20a v1 -> Cell 38` replay. If this cannot be established, downgrade to `CONDITIONAL_WITH_FIXES`.

4. **Runtime and Zero-NIST risk are low but still require receipts.**  
   Two 26.5M-parameter FP32 models are modest for a 16 GB T4, and the projected `~3.2 min` Cell-38 cost is far below the `8.5h` limit. The risk is not the models themselves but silent fallback, wrong dataset version, checkpoint drift, unexpected memory growth, or upstream nondeterminism. The smoke must prove material execution in the exact offline T4 configuration.

5. **Identical inputs do not automatically guarantee identical decisions.**  
   Formula and rank-order inputs are deterministic, but PyTorch FP32 CPU/CUDA and different batch layouts can produce small score differences near decision thresholds. The T4 smoke must establish discrete decision parity, not merely that both environments use FP32. Any threshold flip relative to the local replay blocks submission.

**Mandatory T4 receipt gate**

1. **Exact run identity:** Notebook `intoxicatinglips/casmi26-s21-s19-top12-xphys` version `v2`; private dataset `intoxicatinglips/casmi26-s20-xphys` version `v2`; T4 x1; `enable_internet: false`; exactly `23/50` sources; immutable Kaggle commit ID recorded. Submit from this commit, not a newer or stale run.

2. **Exact source diff:** Cells 0–37 and the final proof validator hash-identical to `S20a v1`; only Cell 38 added; `TOP_NEIGHBOURS=12` and all expected seeds/settings confirmed. No runtime monkey-patching or exception fallback changes the verified code.

3. **Predecessor parity:** Pre-Cell-38 `submission.csv`, rank order, `frozen_candidate_evidence.parquet`, formula mapping, and `library_max` mapping match the expected local `S20a v1` state—or the stated exact `S19_k1` state. Also verify that `library_max` corresponds to that state’s Rank-1 candidate rather than stale evidence from an earlier pipeline stage.

4. **Checkpoint integrity:** Both files are present under the exact names. T4 logs must show the **full 64-character** SHA-256 values match the training manifest; the supplied prefixes `dd2c3bec...` and `406ac711...` are not sufficient. Record file sizes and parameter counts, and confirm `model.eval()`, `torch.no_grad()`, FP32 weights, and no autocast.

5. **Zero-NIST and leakage proof:** All 23 sources match the approved manifest; source/static scan finds no NIST file, import, path, or read; no network fallback occurs. Full training manifest uses only `input/train.parquet`; checkpoint provenance and MIT dataset license are recorded; molecule-ID and canonical-SMILES/InChIKey overlap with all 4,120 CV-v3 blind molecules is zero.

6. **Fail-closed integration test:** With `ARM=0`, the final submission must be byte-identical to the pre-Cell-38 `S20a v1` submission. Separately test missing evidence, missing molecule row, NaN/invalid `library_max`, and invalid formula; every affected Rank-1 must remain unchanged. Corrupted checkpoint SHA must fail hard, not silently produce an unguarded submission.

7. **No silent no-op on the active run:** Evidence coverage equals the exact test-group count; no unexpected missing rows or defaults; `library_max` values are finite; both `s2` and `s3` executed with the expected candidate-pair count. Report fallback count, eligible count, rerank count, promotion count, and guard reasons. A green run that silently processed zero active molecules due to exception/defaulting must not be submitted.

8. **Real algorithm invariants:** Exact output group count; 25 unique ranks per group; all SMILES valid; original candidate multiset preserved; every rerank and Rank-1 promotion is within the exact same formula; promotions come only from original ranks 2–10; `libmax < 0.825`; both `dz` thresholds, raw gain, and absolute similarity all pass; all guarded Rank-1s remain in place.

9. **Local/T4 decision parity:** Dump per-molecule pre-rank, final rank, formula, `library_max`, `s2/s3` scores, `dz` values, raw gain, and decision code. On the same test inputs, the T4 final rank/promotion set and formula mapping must exactly match a local replay. Score differences are acceptable only if every discrete decision, threshold comparison, and output row is identical. Report decisions lying near `z=1.50`, `gain=0.06`, or `similarity=0.40`; any local/T4 flip blocks.

10. **Resource and final-artifact receipts:** Record T4 start/end times, total wall clock `<= 8.5h`, Cell-38 elapsed time, peak allocated/reserved VRAM and RAM, and no OOM/restart. The final validator must pass; the submitted `submission.csv` must have the expected row count and schema and must be byte-for-byte the output of this successful commit.

The commit smoke proves execution and artifact parity, not hidden-test MRR. The local evidence supports a positive expected value; it cannot prove the absence of local-vs-LB divergence. Any mismatch in items 2, 3, 4, 6, or 9 should block use of the final submission slot.