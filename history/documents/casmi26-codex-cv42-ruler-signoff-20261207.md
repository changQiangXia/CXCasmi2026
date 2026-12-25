**Verdict: REJECTED for official CV4.2 certification.** The repaired numerical ruler is substantially sound, but mandatory repair item 5 remains incomplete: the manifest does not hash the scientific dependency closure or a reproducible environment, and it does not retain both repeat-pass hashes. This is a provenance blocker, not a metric-parity failure.

No files were modified and no submission was made.

## Repair audit

| Mandatory repair | Result | Evidence |
|---|---|---|
| 1. Live sliced `0.527` KEEP1 | **PASS** | Directly intercepted `live_gl_fuse.rerank_multi`; it receives `smis[1:]`, `fms[1:]`, base scores `1/(i+2)`, `top_n=n-1`, and `min_covered=2`, exactly matching [cell36_decoded.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/jnliang_0526_deep_study/cell36/cell36_decoded.py:818). `gl_fuse` uses `ddof=1`. Independent rerun reproduced NP246 base `0.42716`, and Panel 4 bases `0.93169 / 0.77617 / 0.87313`. |
| 2. Real V66AG replay | **PASS** | Independent rerun reproduced the official files to five decimals: premerge `0.98000 / 0.98831 / 0.36053`, fixed slots `0.97960 / 0.98824 / 0.51912`, guarded promotion `0.68079`, early-S5 promotion `0.71849`, and PC-alone `0.95133`. The two promoted-rule reconstructions made `200/200` valid promotion calls, corresponding to `100/100` per rule. |
| 3. Query-derived sealed20 | **PASS** | All finite `spec_meta.nm` values recomputed exactly from measured `precursor_mz` and adduct, maximum difference `0.0`; all 15,156 selected spectra also matched exactly. Independent reconstruction produced exactly `377` groups, `240` scorer-key clusters, `355/377` truth coverage, identical `q_nm`, window sizes, truth flags, and cluster assignments. No truth mass is used to form the candidate window; `pmass[pid]` is consulted only afterward to score whether the truth is present. |
| 4. Generated candidates | **PASS** | Independently verified exactly `709` Class-3a Top-12 `pool_row=-1` rows. `main_candidates.parquet` contains no retained SMILES for them. The report explicitly makes no post-injection 6P claim at [cv42_eval_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_eval_ruler.py:514). |
| 5. Determinism and provenance | **PARTIAL — BLOCKING** | Strict deterministic mode is real: `warn_only=False`, deterministic algorithms enabled, TF32 disabled, cuDNN deterministic, and benchmark disabled at [cv42_build_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_build_ruler.py:96). Full-panel repeat assertions are present and pass. Provenance completeness fails as described below. |

All `31/31` explicit SHA-256 entries currently match disk: 12 checkpoints, 3 listed scripts, all 14 parquet outputs, and both report artifacts. Every parquet in `experiments/cv42_ruler` is covered.

## Blocking Item 5 defect

The manifest lists only three scripts at [cv42_manifest.json](/root/autodl-tmp/enveda-casmi-2026/experiments/cv42_ruler/cv42_manifest.json:29), despite the build/evaluator directly importing materially relevant local scientific code:

- `scripts/bench_dreams_np_and_dnx_vs_8p.py`
- `scripts/bench_jnliang6p_plus_xphys2x384.py`
- `scripts/eval_cv_v3.py`
- `src/wave10_pubchem_d2_dnx.py`
- all seven `magma_v2_kit`, `v6_phys_kit`, `v7_crossphys_kit`, `v7_xinst_kit`, `v9_fwdfrag_kit`, `v10_fwdfrag_kit`, and `v11_isomer_crossphys_kit` files
- the V4 `chem.py`, `dreams_model.py`, `fpnet6.py`, and `spectra.py` implementations

These imports are visible at [cv42_build_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_build_ruler.py:85), [cv42_build_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_build_ruler.py:585), and [cv42_eval_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_eval_ruler.py:45). Their transitive imports are also unlocked. A changed kit or model implementation could alter every reported score while leaving every currently listed hash valid.

The environment records versions only, with no environment/package-lock digest. Also, each repeat test hashes pass 1, records a Boolean that the temporary pass-2 hash matched, then deletes pass 2. Only one digest survives. That proves the code intended to compare them, but does not leave two independently auditable repeat hash receipts.

Required to clear this blocker: hash the complete local import closure, store an environment export/lock digest, and persist both pass-1 and pass-2 digests for every repeated artifact.

## G1 is a nominal pass, not strong evidence of unique DNX value

The stated G1 criterion passes mechanically at [cv42_eval_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_eval_ruler.py:907):

- `Fusion − Prod+1.0D2`: `+0.01329 [+0.00022,+0.02689]`, equal-structure bootstrap.
- `Fusion − Ctrl_Base(Prod)`: `+0.01846 [+0.00617,+0.03178]`.
- `Fusion − Ctrl_D2(D2)`: `+0.01193 [-0.00212,+0.02667]`.

The first lower bound is only `0.00022` above zero. There are `32` winning, `17` losing, and `191` tied structure clusters. A 500,000-resample check moved the reported lower bound only to `0.00020`; across 2,000 alternative 10,000-resample RNG seeds, the lower bound crossed zero in about `12.9%` of runs. This is a borderline measurement pass.

The measured-`nm` rebuild explains the apparent CV4.1-to-CV4.2 flip:

- `136/377` windows changed size, but only `30` groups changed any deterministic arm result.
- `22/377` groups no longer contain the truth within ±10 ppm and therefore receive zero.
- In the other `347` groups, CV4.1 and CV4.2 arm values are identical.
- The clustered Fusion−D2 point moved from `+0.01244` to `+0.01329`; its lower bound moved from approximately `-0.00152` to `+0.00022`, primarily because the measured windows removed negative boundary cases and reduced variance.

Therefore G1 supports a marginal Fusion-over-`Prod+1D2` effect, but **does not establish an incremental DNX advantage over substituting D2**. The `Fusion − Ctrl_D2` interval still crosses zero, with a two-sided cluster sign-test p-value of approximately `0.193`.

## Exact numerical baseline to freeze

Once the provenance blocker is repaired, these are the exact class-stratified benchmark anchors. They must not be converted into an invented single “official score.”

| Layer | Frozen metric |
|---|---|
| Sealed20 coverage | `355/377` truth within query-measured ±10 ppm, `240` clusters |
| Sealed20 reference | `Prod+1.0D2 = 0.75330`; Fusion equal-structure `0.76659`, group-weighted `0.74117` |
| NP246 exact live KEEP1 6P | `0.42716`, `R@25=197/246` |
| Best NP246 F7a candidate-set measurement | `0.43927`, `R@25=214/246`; not an end-to-end live-pipeline result |
| Exact live 6P parity panels | `cb=0.93169`, `hard=0.77617`, `np1500=0.87313` |
| V66AG Class-1 | `0.97960`, `R@25=250/250` |
| V66AG Class-2 | `0.98824`, `R@25=250/250` |
| V66AG Class-3a premerge | `0.36053`, `R@25=99/250` |
| V66AG fixed five-slot merge | `0.51912`, `R@25=241/250` |
| V66AG guarded promotion | `0.68079`, `R@25=241/250` |
| V66AG guarded promotion with early S>5 slots | `0.71849`, `R@25=241/250` |
| PubChem-alone control | `0.95133`, `R@25=244/250`; development upper bound, never a transferable baseline |

The post-merge D2/DNX/F7a tail results do not survive this ruler: all weighted end-to-end deltas are between `-0.00013` and `-0.00009`, far below either gate.

## Exact submission/Gold gate

For an Admit-then-Rank, new candidate-source, or new-paradigm experiment, `+0.002` is only a feasibility screen. Replacing the frozen baseline for a Gold-seeking submission requires the stronger pre-registered bar at [cv42_eval_ruler.py](/root/autodl-tmp/enveda-casmi-2026/scripts/cv42_eval_ruler.py:944):

- Full-pipeline weighted `MRR@25` gain: **at least `+0.005`** over the declared frozen live baseline.
- Class-1: **zero Rank-1 changes** and MRR change **at least `-0.001`**.
- Class-2: **at most one displaced truth** and MRR change **at least `-0.0005`**.
- Class-3a: **at least five net new R@25 truths**, paired clustered 95% CI lower bound **above zero**, and MRR strictly better than the shuffled/control arm.
- G1 must pass, and G6 determinism/live-parity must pass under the fully complete manifest.

The new candidate source must be truth-blind, use measured spectrum/adduct-derived mass admission, add genuinely out-of-window candidates, and be ranked end-to-end with the stock 6P anchor. Beating the fixed-slot `0.51912` alone is insufficient if it does not beat the guarded live promotion baseline.