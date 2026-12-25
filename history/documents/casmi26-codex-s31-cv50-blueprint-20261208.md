# CASMI26 · `S31-NativeSlateRerank-256` + `CV5.0` Unified Ruler — Verified Engineering Blueprint

Date: 2026-12-08 · Author: Codex (/root, integrated dual-track blueprint) · Status: implementation-ready; every number, path, tensor shape and timing below was recomputed against disk this session

## 0. Compliance contract (binding)

1. This session was READ-ONLY on the repo except this file. No code, data, notebook, cache or `experiments/cv42_ruler/` artifact was modified (all probes ran from `/tmp`, `PYTHONDONTWRITEBYTECODE=1`).
2. `/root/.kaggle/access_token` was never read.
3. `experiments/cv42_ruler/cv42_manifest.json` SHA-256 = `7e2c71d1d53bd7b9ea5041d84bfd0d2b60c3b97f0ad27c26da3fddf21d08fa4a` (matches the frozen value asserted at `scripts/s26_train_and_eval.py:53`).
4. The parallel Mainline-3 track is already building `experiments/cv50_ruler/` (first slice landed 05:38 CST: `cv50_manifest.json`, `cv50_molecules.parquet`, `cv50_top25_slates.parquet`). This blueprint only specs and reads those outputs; it never writes them.

Verified environment: RTX 4080 32 GB (32,760 MiB), 503 GB RAM, 65 GB free disk, `.mamba-repro312/bin/python` = Python 3.12.13, torch 2.10.0+cu128, CUDA 12.8, rdkit 2026.03.3, numpy 2.0.2, pandas 2.3.3.

Verification ledger: two read-only audit lanes (CV5.0 track, S31 track) produced independent fact packs, and `/root` independently recomputed every headline number (population, blacklist waterfall, split anatomy, param counts, checkpoint shape). Disagreements between lanes were re-verified by `/root`; the values below are the re-verified ones. All writes this turn were confined to this file.

# Part 1 — Verified dataset counts & zero-leakage blacklist

## 1.1 Authoritative artifacts (paths verified on disk)

| Artifact | Path | Verified |
|---|---|---|
| Holdout split | `experiments/public-intel/d2/cache/split.parquet` | 275,810 rows; folds `train 270,304 / nplib 3,000 / syn 1,500 / plusk 600 / np 250 / twin 156`; holdout = 5,506 rows = **5,347 unique keys / 5,506 unique `inchikey14`**; 250 rows have `key != inchikey14` (83 of them in twin); twin = 156 rows / 140 unique keys; key∪inchikey14 union = **5,597** |
| Fold-Safe FPNet ckpt | `notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-fold-safe-fpnet/fpnet_fold0.pt` | SHA `ddf6eaaa8e541a16e3f0357ed30f0346e529054f75d5619aedb6024dcb1bd7f0` (matches `MODEL_INPUTS.json`); 49,686,780 params; `nbits=10226, d=512, layers=8, heads=8`; loads in 0.88 s |
| Fold-Safe FPNet split | `…/dmitriigluzdov-casmi26-fold-safe-fpnet/split.parquet` | 55,367 rows: `hold 55,102 + np 265` |
| FPNet scoring code | `…/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/fpnet6.py` | `prep_peaks`, `collate`, `load_model`, `unpack_gpu` |
| v2 candidate pool | `…/casmi26-v2-pool/pool_meta.parquet` | 710,701 keys, 116,191 formulas; cols `key, smiles, formula, mass, n_heavy, src, train_sid, np_likeness, pid` |
| Pool fingerprints | `…/casmi26-v2-pool/pool_fp.npy` | `(710701, 1279)` uint8 = packed 10,226-bit FP; `fp_bits.npy (10226,)` |
| Pool fragment masses | `…/casmi26-v2-pool/pool_frag_mass.npy` + `pool_frag_off.npy` | `(89,279,145,)` float32 masses (mean 125.6 frag/mol) + `(710,702,)` int64 offsets; masses only, no atom/retention masks |
| S19 real-spectrum cache | `data/s19_h1p_cache/` | 274,195 mols; 2,420,932 spectra; `molecules.parquet` cols `mol_idx, key, smiles, formula, mass, split` (train 269,090 / blind_holdout 4,105 / val1000 1,000); `spec_idx.npz` keys `mol_idx, lengths, adduct_id, lib_id, is_tims`; `meta.bin (N,18)` float32; `peaks_mz.bin (N,96)` f64; `peaks_it.bin (N,96)` f32 |
| S20 graph/cleavage cache | `data/s20_xphys_cache/` | 274,195 mols; `index.npz` keys `atom_off, edge_off, frag_off, n_rings, tot_mass, mol_spec_off, mol_spec_ids, train_mols, val_mols, train_iso_off, train_iso_mols, val_iso_queries, val_iso_decoy_off, val_iso_decoys`; built in 92.17 s (`audit.json`) |
| FPNet traindata spec cache | `remote_outputs/s9_v6_v2/work/` | `spec_off/spec_mz/spec_it` (2,539,608 rows) + `spec_meta.parquet` with `sid, mode, adduct_ix, ce_mean, ce_n, nm` |

`meta.bin` 18-dim layout (from `src/s19_h1p_model.py:388`): `[0]=prec/1000, [1]=ce_min, [2]=ce_mean, [3]=ce_max, [4]=ce_span, [5]=is_stepped, [6]=ce_known, [7]=polarity, [8]=log10_bpi, [9]=bpi_valid, [10]=log1p(n_peaks)/8, [11..15]=M1/M2 isotope flags, [16]=prec_mass_defect, [17]=prec_kendrick_defect`. Query-spectrum selection (verbatim from `scripts/s26_prepare_clean_slates.py:_select_query_specs`) uses `meta[:,2]` CE, `meta[:,7]` polarity, `meta[:,8]` BPI, `meta[:,9]` BPI-valid.

## 1.2 Holdout anatomy (exact, measured)

* All 5,506 rows resolve into `data/s19_h1p_cache/molecules.parquet`; 5,332 unique keys have ≥1 spectrum (118,160 spectra). Per-library spectra: gnps 21,920; riken 35,584; pluskal_ms2 20,555; massbank 11,129; mona 10,203; enveda-180 9,755; msdial 3,927; spectraverse 3,501; enveda-np-examples 1,184; drug_plus 284; masaryk 118.
* Molecule class (unique-key level): `real_only` 3,514, `e180_only` 1,500 (all 1,500 in the `syn` fold), `mixed` 318, `no_spec` 15. Polarity (unique-key): `pos_only` 2,984, `dual` 1,892, `neg_only` 456. (Row-level variants: 3,658 / 1,500 / 333.)
* Exposure layers (measured): 4P = 100% (all 5,506 holdout `inchikey14` exist in `input/train.parquet`); S20/S22 saw 5,248/5,347 unique keys as `split=='train'` in the S19 cache (only 80 `blind_holdout` + 19 `val1000` are clean); FPNet-fold0 clean for 1,233 keys (`hold` 983 + `np` 250), exposed for 4,114; D2/DNX constructively zero-leak (trained on `fold=='train'` only).
* v2-pool coverage of holdout keys: 5,347/5,347 = 100%. Pool ±10 ppm window per holdout molecule: median 55, mean 92.0, max 1,430 candidates; 78.4% have ≥16, 69.6% ≥25. Same-formula pool availability per holdout molecule: median 20, mean 53.9, max 1,430.
* Panel same-formula fractions (the slate-construction target): `cb` 0.728, `hard` 0.875, `np1500` 0.724 — target band 0.72–0.88 confirmed.

## 1.3 S31 pure-real population + three blacklist tiers (exact, measured)

Pure-real = spectra with `spec_idx.npz["lib_id"]` not in {1,2}; vocab order `[drug_plus(0), enveda-180(1), enveda-np-examples(2), gnps(3), masaryk(4), massbank(5), mona(6), msdial(7), pluskal_ms2(8), riken(9), spectraverse(10)]`. Raw real population: 93,126 mols / 1,265,965 spectra (enveda-180 = 1,153,783 spectra; np-examples = 1,184).

| Tier | Blacklist definition | Union keys | Cache mols removed | Surviving mols | Real spectra | Real-neg spectra | Mols w/ neg |
|---|---|---:|---:|---:|---:|---:|---:|
| T (contract literal) | 5,506 holdout + blind/val + cb/hard/np1500/tof2k/np246/sealed20/enp250 truth keys + canon-ik14 | 10,722 | 10,354 | 87,446 | 1,137,627 | 315,708 | 35,237 |
| H (hybrid) | all-candidate keys for cb/hard/np1500/tof2k + truth-only np246 | 83,598 | 60,600 | 78,252 | 1,046,814 | 286,632 | 31,584 |
| S (S26-identical) | all-candidate everywhere, incl. 683,213 np246 PubChem keys | 764,546 | 65,708 | 76,125 | 994,121 | 272,858 | 30,586 |

Notes: (a) the user's "~85k / ~1.2M" ballpark is superseded by the exact measurement (closest tier = T); (b) Tier H is what the in-flight Mainline-3 draft used; (c) Tier S is the only tier that makes "100.0% ZERO-LEAKAGE on np246" literally true under the S26 audit standard — np246's PubChem decoy pool contains 683,213 candidate keys of which 6,624 live in the S19 cache and remain in training under Tiers T/H (structural-exposure leak, no label leak). Tier T (truth-only) is the literal contract; Tier S is the conservative recommendation for the final launch (76k mols / 994k spectra is still far more than 40k steps can consume). Implement all three behind one flag, default **T**, launch with **S** unless the user overrides.

## 1.4 Exact blacklist construction (code-level; `scripts/build_s31_blacklist.py --tier {T,H,S}`)

```python
split2 = pd.read_parquet("experiments/public-intel/d2/cache/split.parquet")
ho = split2[split2["fold"] != "train"]                      # 5,506 rows
bl  = set(ho["key"]) | set(ho["inchikey14"])                # key AND inchikey14
bl |= set(s19_mols.key[s19_mols.split == "blind_holdout"]) # 4,105
bl |= set(s19_mols.key[s19_mols.split == "val1000"])       # 1,000
# canonical ik14: RemoveStereochemistry -> TautomerEnumerator.Canonicalize -> MolToInchiKey[:14]
# (verbatim from scripts/build_s19_h1p_cache.py:_canon_and_fp_chunk)
def canon14(smi): ...
# cb/hard/np1500/tof2k: scripts/eval_cv_v3.py:load_base_panels
#   truth-only  -> label==1 rows of {metric_key,true_scorer_key,true_key}
#   all-cand    -> metric_key | true_scorer_key | true_key  (S26 style)
# np246: panel.parquet 'molecule' (250); all-cand adds pubchem_candidates{molecule,scorer_key}
#        + main_candidates{molecule,candidate_key} (683,213 keys)
# sealed20: {k in (d2-holdout keys ∩ fold-safe-fpnet keys) if is_sealed_key(k)} = 240
# enp250:   bet1-np250-top100/np250_pubchem_top100_scores.parquet, is_truth==1 -> molecule_id|scorer_key
# Key normalization: verbatim S26 rule (scripts/s26_prepare_clean_slates.py), NOT a blind [:14] slice —
# strip the "holdout_" prefix, then accept a 14-char uppercase-alpha chunk; otherwise keep the raw key.
def norm_key(v):
    v2 = str(v).replace("holdout_", "")[:14]
    return v2 if (len(v2) == 14 and v2.isalpha() and v2.isupper()) else str(v)
bl = {norm_key(x) for x in bl} | {canon14(s) for s in truth_smiles}
```

Hard asserts the slate builder must run at build time (all on disk, SHA-256 of the sorted blacklist frozen into the manifest):

```python
assert not (set(train_slate_keys) & bl), "BLACKLIST LEAK (key or ik14)"
assert not (set(train_query_keys) & set(ho["key"])), "HOLDOUT LEAK"
assert len(set(train_slate_keys) & set(blind_val_keys)) == 0
# and: no holdout truth key may ever appear as a decoy of another slate (checked against
# experiments/cv50_ruler/cv50_top25_slates.parquet itself once Mainline-3 lands it)
```

## 1.5 Why S26 died (frozen evidence; S31 is designed against every item)

From `experiments/s26_fwdresid_slatediff/s26_pilot_report.json` (all four arms KILL):

1. Frozen S20 encoder was e180-polluted (S20 gradient ≈69% through `enveda-180`; tims→e180 99.90%).
2. Dev slates were 100% same-formula synthetic-isomer groups, median K=13 — not mixed-formula K=16–25 like the real panels.
3. 1.1M-param frozen-residual model was ≈ monotonic linear — zero increment over the base.
4. fp32 permutation equivariance failed: `perm_equiv_fp32_z_err` = 1.45e-4 (Arm1), 9.2e-5 (Arm2), 2.2e-4 (Arm2+Tan) — all > 1e-5.
5. `Control_TanOnly` failed the real shuffled-spectrum null (`C8_shuffled_null_pass=false`: null top1 0.4639 vs expected 0.04) and the Tanimoto null (`mrr_excess +0.4555`) while posting the largest hard gain — the family's hard reading is untrustworthy.

Therefore S31: (a) trains from scratch, non-frozen, on pure-real non-e180 spectra only; (b) mixed-formula K=16–25 slates at the 0.72–0.88 same-formula ratio; (c) ≈8.7M native params; (d) fp32 permutation equivariance < 1e-6 via fp64 K-axis reductions (prototype measured 0.0 — §4.5); (e) shuffled-spectrum null as a hard gate; (f) no candidate-candidate Tanimoto / pred-cos / structure-centrality feature may reach the model — all candidate interactions flow through spectrum-conditioned observed-peak attribution and LOO diagnostic contrast.

# Part 2 — `CV5.0` build spec (`scripts/build_cv50_ruler.py`, writes ONLY `experiments/cv50_ruler/`)

## 2.1 Inputs

`split.parquet` (D2 holdout) · `data/s19_h1p_cache/*` (query spectra, `meta.bin`) · `pool_meta.parquet` + `pool_fp.npy` (candidates) · `fpnet_fold0.pt` + v4b `casmi/fpnet6.py` (parent scorer) · `input/train.parquet` (exposure + enp250) · `scripts/cv42_build_ruler.py` (`is_sealed_key`, `_isolated_v4_casmi`) · `scripts/cv42_eval_ruler.py` (`live_gl_fuse.rerank_multi`, `paired_boot`, `structure_clustered_boot`) · `scripts/cv42_calibrated_ruler_v2.py` (VETO primitives `r1_flips_hilib / d_hilib / r1_harm_icecov`).

## 2.2 Exact subset selection

1. `holdout = split2[fold != 'train']` → 5,506 rows; record both row-level and unique-key (5,347) counts in the manifest.
2. Preserve every `np` (250), every `twin` (156 rows / 140 keys), every `nplib` (3,000), every `plusk` (600).
3. e180 cap on `syn` (1,500): all 1,500 `syn` molecules are `e180_only` (verified). Keep `cap_syn` such that the final panel's `e180_only` share is ≤ 20.0% at the **unique-key** level: non-syn unique keys = 3,000 + 600 + 250 + 140 = 3,990, so `0.20·(3990 + cap_syn) ≥ cap_syn` ⇒ **`cap_syn = 997`** (the row-level variant using twin=156 rows gives 1,001; use 997 so both levels hold). Sample the 997 syn molecules by polarity strata, moving the final molecule-level polarity toward `input/test.parquet` weights (pos 69% / dual 24.25% / neg 6.75%, measured on 400 test molecules) as closely as feasible; hard constraints that always bind: `e180_only ≤ 20%`, `neg_only ≥ 100`, all `np` (250) and `twin` (156 rows / 140 keys) preserved. Assert spectrum-level e180 share ≤ 20% and report the achieved polarity strata in the manifest (test-parity is a target, not a hard gate — with all non-syn folds preserved it may be unreachable).
4. Per-molecule flags: `key, inchikey14, fold, sid, formula, mass, polarity_class, lib_class, s19_split, in_fpnet_fold_safe_split, ik14_in_input_train`.
5. Zero-leakage assertions into `cv50_manifest.json` (recomputed + asserted): D2/DNX overlap 0 (constructive); S20/S22 exposed layer = 5,248 keys (honest clean layer = 99); 4P exposure = 100% (degenerate — report, do not pretend); FPNet-fold0 clean = 1,233; S31/PoE = 0 by construction (§1.4).
6. Candidate retrieval: ±10 ppm exact-mass window over `pool_meta.mass` (measured median 55 / mean 92 / max 1,430); dedupe by `key`; mark `is_truth` by key. **Do NOT blacklist decoys here** — CV5.0 is a measurement device and its windows must mirror the production pool exactly (same-formula first, then nearest ±10 ppm; `build_cohort_timstof2000.py` window pattern). The "no holdout truth key as a decoy" rule applies only to S31 *training* slates (§1.4), never to the CV5.0 ruler itself.
7. FPNet parent scoring (verified this session): `fpnet6.load_model("…/fold-safe-fpnet/fpnet_fold0.pt")` → 49.69M-param model, 0.88 s load, fp32. Protocol per molecule: take its S19-cache spectra (cap 16, prefer real libs), `prep_peaks(mz, it, prec, 160)` single-spectrum + merged ± polarity (same as `compute_d2_pure_fp32` at `scripts/cv42_build_ruler.py:385`); average logits → `z (10226)`; candidate score = `z · fp_bits` over the ±10 ppm window (`fpnet6.unpack_gpu(pool_fp[lo:hi])`). Measured throughput 0.18–0.21 ms/eval at bs 64–256 (bf16 autocast, ≈17M evals/h); window scoring 1.37 ms per 2,000-candidate window → 5,506 windows ≈ 8 s. All protocol evals for 5,506 mols ≈ 1–3 min. Top-25 by `(fpnet_f0_ll desc)` with deterministic tie-break.
8. Outputs (schema verified against the on-disk Mainline-3 slice this session): `cv50_manifest.json` (SHA-frozen), `cv50_molecules.parquet` `[molecule_id, fold, polarity, e180_only, n_spectra, q_nm, truth_smiles, murcko_scaf, libs]`, `cv50_top25_slates.parquet` `[molecule_id, fold, polarity, e180_only, fpnet_rank, cand_key, smiles, formula, exact_mass, label, fpnet_f0_ll, d2_ll_fp32, dnx_2seed_fp32]`, plus `cv50_leak_audit.json`, `cv50_ruler_report.json`. Each expert layer (D2/DNX/4P/S20/S22/PoE/S31) re-ranks through `live_gl_fuse.rerank_multi` with the exact cv42 weight sets.
9. Observed smoke baseline (the in-flight 1,101-molecule slice, superseded by the full 5,506-row build): standalone MRR25 = fpnet_f0_ll 0.58384 / d2_ll_fp32 0.63586 / dnx_2seed_fp32 0.63891; mean same-formula ratio 0.6299; e180_only 200/1,101 = 17.56%. Directional only; the full build is the binding ruler.
10. Runtime budget (4080): FPNet 1–3 min (measured), candidate retrieval ~1 min, D2/DNX + 4P + S20/S22 scoring ~1.5–2.5 h (scaled from cv42's 678 s for 496 mols), eval/bootstrap ~10 min → ~2–3 h total.
11. CV5.0 is the only surface where G1/G2/G3 and the PoE are fit; `cb/hard/np1500/tof2k/np246` remain pure test panels forever.

# Part 3 — Ultra-Lean 4–6 param PoE safety-net (after CV5.0; 0 GPU)

Fit only on CV5.0 (5-fold Murcko-scaffold GroupKFold, L-BFGS-B analytic gradients, ListNet softmax-CE one-hot objective):

```text
score(c) = α·log(rank_parent(c)+2) + Δ_R1·1[rank_parent(c)==1]
         + β_1·z_D2(c) + β_2·z_DNX(c)
         + [β_3·z_dreamsNP(c) + β_4·z_spec2fp(c)]      # optional free orthogonal experts
```

Ridge anchors to the e160 incumbent: `λ_α=0.1, λ_Δ=2.0, λ_β=1.0`. Deployment brakes (`scripts/cv42_calibrated_ruler_v2.py`, applied on `cb`): `VETO_HILIB = r1_flips_hilib>0 OR d_hilib<−0.0010`; `VETO_ICECV = Δcb<−0.0015 OR r1_harm_icecov>0`; covered-R1 lock on ICE-covered lists; `lib_max ≥ 0.825` never moves R1. Expect LB +0.001…+0.003, near-zero risk; discard if CV5.0 CI lower ≤ 0 or any VETO fires. S31 competes against this output in G1.

# Part 4 — `S31-NativeSlateRerank-256` architecture (every layer, exact dims)

File: `src/s31_native_slate_model.py`. Config: `d=256, n_heads=8, dropout=0.10, A=128, F=192, P_max=192 (4 specs × 48 peaks), S≤4, K≤25, N_ION_CH=20, N_ADDUCTS=30`. Target params ≈8.7M (assert `8M ≤ n_params ≤ 12M` at init); measured sibling anchor `S20XPhysNet` = 11,845,066 params.

## 4.1 Reused, non-frozen modules (train from scratch, zero weight transfer)

| From | Reused verbatim |
|---|---|
| `src/s20_xphys_physics.py` | `smiles_to_graph_and_cleavage` (A=128, F=192, uint64 lo/hi atom masks, cleavage depths 1–3, mean 178 frags/mol), `unpack_frag_masks`, `compute_frag_channel_gate_torch_20` (20-channel atom-gated masks), `get_ion_channel_offsets_20` / `build_adduct_channel_tables_20` / `adduct_to_id`, `score_forward_20ch` (numpy 3-mDa Stein–Scott cosine + entropy-JS aux reference) |
| `src/s20_xphys_model.py` | `compute_peak_physics_features_f64` (57-d: float64 3.9 mDa Fourier k∈{1,2,4,8,16,32,64,128,256} + 6 Kendrick bases + N-parity), `pack_multi_spec_batch_item`, `select_diverse_spec_indices`, `HybridGPSGraphEncoder` (d=256, 6×[DenseGINE + GlobalAtomAttn every 2nd layer], 8 heads, 3,213,275 params), `MultiSpecFloat64PeakEncoder` (d=256, 4 EvoPeakTransformer layers + 24-NL pair bias, GRL off, 2,208,710 params), `AllPolarity20ChForwardHead` (d=256, aux only, 2,063,060 params), `compute_xphys_maps_gpu_20` (`chunk_size=32, ppm_sigma=8`) |

NOT reused: any S20/S22/S26 checkpoint, any candidate-candidate Tanimoto / pred-cos feature, any positional encoding.

## 4.2 Forward pass (exact tensor flow)

Inputs per slate (batch of B slates):

```text
query: pk_feat(B,P,57), pk_mz/it/prec/aid/pol/spec_id/valid (B,P), S ≤ 4 diverse real spectra
cands: atom_cat(B,K,A,8) long, atom_num(B,K,A,2), edge_src/dst(B,K,E), edge_cat(B,K,E,3),
       edge_cost(B,K,E), a_valid(B,K,A), m_ret(B,K,F,A) fp32, f_mass(B,K,F) fp64,
       f_cost(B,K,F), f_depth(B,K,F), f_valid(B,K,F), cand_valid(B,K)
```

1. Graph encode (flatten N=B·K candidates, fp32): `HybridGPSGraphEncoder` → `h_atom (N,A,256)`, `g_mol (N,256)`, `adj (N,A,A)`.
2. Spectrum encode (per slate, fp32): `MultiSpecFloat64PeakEncoder` → `h_pk (B,P,256)` (GRL heads disabled).
3. Non-frozen peak↔candidate attribution (flatten `N=B·K`): `compute_xphys_maps_gpu_20` over all 20 channels → `pair_feat (N,P,A,8)`, `peak_phys (N,P,6)`, `cand_phys (N,8)`. The 8 pair channels are soft-ppm-Gaussian `exp(−Δppm²/2σ²)` matches of observed `m/z_p` and neutral loss `prec − m/z_p` against the candidate's retained/lost cleavage fragments, routed through the non-frozen graph embeddings — the observed-peak attribution leg. Zero candidate-candidate structure features.
4. Attribution vector `A_cp ∈ R^256` per (candidate, peak) — exactly the required formula:

```text
score(c,p,a) = pair_proj(pair_feat[c,p,a])          # Linear(8→1), zero-init
α(c,p,a)     = softmax_a score(c,p,a)                # over valid atoms a
A_cp         = Σ_a α(c,p,a)·h_atom[c,a]             # non-frozen graph-embedding match
A_cp         = A_cp + peak_proj(peak_phys[c,p])      # Linear(6→256)
```

5. Exact leave-one-out diagnostic contrast, fp64 (the permutation-critical block):

```text
ΔA_cp    = A_cp − mean_{c'≠c} A_c'p      # LOO mean:  fp64 sum (s − x)/(n−1), shape-fixed tree
ΔmaxA_cp = A_cp − max_{c'≠c} A_c'p       # LOO max:   fp64 masked top-2 — exactly symmetric
Ĩ_p      = √(I_p / max I)                 # observed-peak intensity weight
```

Shared-core peaks cancel inside the contrast; candidate-exclusive diagnostic peaks light up; a shuffled spectrum destroys both `A` and `ΔA` (the Gaussian kernel is keyed to actual observed m/z and neutral loss). LOO-mean is computed in fp64, LOO-max via `torch.topk` (exact), so this block is permutation-invariant to fp64 rounding.

6. Peak-pool per candidate (deterministic, fp32):

```text
w_p = softmax_p(p_pool(ΔA_cp ‖ ΔmaxA_cp ‖ A_cp))      # Linear(3·256→1)
h_c = Σ_p Ĩ_p·w_p·concat(ΔA_cp, ΔmaxA_cp) / Σ_p Ĩ_p·w_p   # (512,) fp64 numerator + denominator sums
h_c = cand_proj(concat(h_c, cand_phys[c]))             # Linear(520→256)
```

7. Strictly permutation-equivariant Set Transformer over `{h_c}`: 2 layers, 8 heads, pre-LN, no positional encoding; fp32 Q/K/V but fp64 softmax denominator and fp64 value aggregation (K≤25, negligible cost):

```text
att  = Q Kᵀ / √32                                  # fp32, per-pair deterministic
w    = softmax_fp64(att − mask)                    # denominator summed in fp64
ctx  = w @ V  (fp64)                                # value aggregation in fp64
Δs_c = set_head(ctx_c)                              # Linear(256→1)
s_c  = indep_head(h_c) + set_gate·Δs_c              # set_gate init 0.25 (residual)
```

Output `s ∈ R^K` fp32. `s` only ranks the slate; it never receives Tanimoto, pred-cos, or any candidate-candidate structural centrality. Dropout=0 in eval (LayerNorm is elementwise, order-independent).

## 4.3 Exact loss (0.5·ListNet + 0.5·LambdaRank + aux)

```text
L_list = −(1/B) Σ_b Σ_k t_bk·log softmax(s)_bk      # one-hot truth, valid-only label smoothing 0.03
         (identical to S26 l_ce — src/s26_slatediff_model.py:slatediff_loss)
L_λ    = (1/B) Σ_b Σ_{i: y_i>y_j} w_ij·softplus(margin − (s_i − s_j)),
         w_ij = (|rr_i − rr_j| + 0.5·rr_i) normalized over negatives, rr from detached ranks,
         margin = 1.0                               # exact RR-weighted pairwise LambdaRank (S26 l_pair)
L_aux  = (1/S) Σ_spec [1 − 0.55·cos75 − 0.45·s_ent] # non-frozen AllPolarity20ChForwardHead predictions
         vs the query's real observed spectra (Stein–Scott mz^0.75 cosine + entropy-JS; numpy
         reference score_forward_20ch at src/s20_xphys_physics.py:576)
L      = 0.5·L_list + 0.5·L_λ + 0.10·L_aux
```

## 4.4 Parameter budget (measured sibling anchor → S31 ≈ 8.7M)

| Block | Params |
|---|---:|
| `HybridGPSGraphEncoder` (d=256, 6 layers) | 3,213,275 |
| `MultiSpecFloat64PeakEncoder` (d=256, 4 layers) | 2,208,710 |
| `AllPolarity20ChForwardHead` (aux, full) | 2,063,060 |
| Attribution (`pair_proj`, `peak_proj`, `p_pool`, `cand_proj`) | ≈ 0.45M |
| 2-layer Set Transformer + `indep_head`/`set_head` | ≈ 0.79M |
| Total | ≈ 8.72M (assert 8–12M at init) |

## 4.5 Equivariance proof + hard unit test (verified by prototype this session)

Theorem sketch: `f = e ∘ σ ∘ g` where `g` is per-candidate (graph enc, spectrum enc, attribution, peak-pool — each a function of candidate c's own tensors plus the slate-shared query only), `σ` is the cross-candidate block, `e` the per-candidate output head. In `σ`, every cross-candidate operation is an exactly-symmetric multiset reduction: LOO-mean uses a shape-fixed fp64 reduction tree; LOO-max is exactly associative-commutative; softmax denominators and attention value aggregation run in fp64. Hence `σ(πX) = πσ(X)` to fp64 rounding (~1e-12), and after the deterministic cast to fp32 each per-candidate output differs at most at the ~1e-12 level — i.e. the < 1e-6 gate is met with ~6 orders of magnitude margin, not as a "usually under" property. (Empirically the prototype is 0.0; "bitwise" is not asserted as a mathematical guarantee across every shape/seed — the hard gate is < 1e-6, which the fp64-reduction design meets robustly.)

Measured this session on a faithful prototype (LOO-mean + LOO-max + fp64-denominator 2-layer set transformer, K=25, d=256):

* fp32 `max |f(πX) − πf(X)|` over 200 random permutations = 0.0 (exact).
* fp64 over 25 permutations = 7.8e-16.
* Control (measured): pure-fp32 LOO without the fp64 reductions gives 3.6e-7 for this seed/shape — near the 1e-6 tolerance with no guarantee across seeds/shapes. The fp64 K-axis reductions make it deterministically 0.0, which is why they are mandatory rather than "usually under 1e-6".

Mandatory unit test (`tests/test_s31_equivariance.py`, run at init, at every checkpoint, and in the 30-min pilot):

```python
err_fp32 = max over 25 real dev slates × 3 random perms of |f(πX) − πf(X)|   # must be < 1e-6 (expect 0.0)
err_fp64 = same on a .double() cast, 5 slates                                # must be < 1e-10
repeat   = max |run1 − run2| on 200 slates (same seed, strict fp32)          # must be < 1e-6
```

# Part 5 — `train_s31_native_slate.py` recipe + verified runtime

## 5.1 Data pipeline

1. One-time pool graph cache `experiments/s31_native/cache/pool_graph.bin`: run `smiles_to_graph_and_cleavage` over the 710,701 `pool_meta` keys in the S20 cache layout (reuse `scripts/build_s20_xphys_cache.py` machinery, 10 workers). Anchor: S20 built 274,195 mols in 92.17 s → full pool ≈ 4–5 min, ~4.2 GB disk. Training then does zero RDKit in the loop (pure mmap slicing).
2. Training slates (mixed formula, K=16–25) under the selected tier's blacklist (`--tier {T,H,S}`, default T, recommended S for the final launch — §1.3):
   * Query molecules = the selected tier's surviving pure-real molecules (T=87,446 / H=78,252 / S=76,125); query spectra = ≤4 diverse real spectra via `select_diverse_spec_indices` (prefer timsTOF, both polarities, low/mid/high CE).
   * Per query: `K ~ U[16,25]`; `K_same = round(U[0.75,0.85]·K)` same-formula pool entries (hard 10,226-bit Tanimoto regioisomers from `pool_fp.npy` + random same-formula isomers), `K_cross = K − K_same` cross-formula ±10 ppm decoys prioritizing isobaric/adduct traps (equal nominal mass → minimal mass-defect difference → FPNet-ranked hard negatives). Same-formula availability median 20 / mean 53.9 (verified); backfill cross-formula if `K_same` exceeds availability, enforce batch-mean same-formula ∈ [0.72, 0.88].
   * Strict per-slate uniqueness by `key` and `inchikey14`; assert zero blacklist keys as decoys.
3. Scaffold-disjoint 5-fold split of the selected tier's molecules (Bemis–Murcko primary-scaffold clustering, same algorithm as `scripts/s26_prepare_clean_slates.py`): train 60% / dev 20% / reserved 20%; dev gets 5 nested folds. Dev drives G1/G2/G3 + early stopping; CV5.0/cb/hard/np1500/tof2k/np246 are never fit.
4. Batcher: `B=16` slates, pad to `K_max=25, P_max=192, A=128, F=192`; collate in 8 worker threads from the mmap caches (mirrors S26 `CachedSplit.collate_indices` but with native graph tensors).
5. Curriculum: first 35% of steps `K∈[16,20]` with 85% same-formula; remaining 65% full `K∈[16,25]` at the 0.75–0.85 ratio; ≥50% of steps at K≥20; random slate-internal candidate permutation every step (zero position bias).
6. Strict fp32 (verbatim `set_strict_fp32` at `scripts/s26_train_and_eval.py:59`): `CUBLAS_WORKSPACE_CONFIG=:4096:8`, `allow_tf32=False`, cudnn deterministic, no autocast. AdamW `lr=2.5e-4`, `wd=2e-2`, OneCycle cosine `pct_start=0.12`, grad clip 1.0.
7. Checkpointing: best-dev-MRR after the curriculum phase, 2 seeds (`42`, `1337`), atomic save with cfg + history (S26 pattern).

## 5.2 Verified runtime (measured this session on the RTX 4080, fp32, no autocast)

| Quantity | Measured |
|---|---:|
| Graph encoder | 0.110 ms/mol @ N=512 (A=128, 2E=280) |
| Peak encoder | 0.45 ms / spectrum-set (P=192) |
| `compute_xphys_maps_gpu_20` | 0.24 ms/molecule (P=192, F=192, A=64) |
| Full iso head (physics map + 3 cross-attn + set attn) | 9.71 ms/slate @ B=4, K=25 |
| Full train step (B=16, K=25, P=192, F=192, A=128, backward+AdamW) | 491 ms → 7,325 steps/h → 30k steps ≈ 4.1 h, 40k steps ≈ 5.5 h |
| Peak VRAM at that config | 19.29 GiB (≤ 32 GiB; B=8 fallback ≈ 12 GiB) |
| `smiles_to_graph_and_cleavage` | 3.2 ms/mol avg (0.63 s / 200 mols); 17 ms/mol for MW ≥ 900 |
| FPNet parent scorer | 0.18–0.21 ms/eval (≈17M evals/h, bf16); 49.69M params, 0.88 s load |

With collation + periodic eval overhead: plan 30k steps ≈ 4.5–5.5 h, 40k steps ≈ 6–7 h — comfortably inside the requested 6–12 h window, after the 30-min pilot kill-check.

## 5.3 Kaggle T4 test-time answer (the explicitly requested verification)

Yes — 400 test molecules in ≤45–90 s on T4 is feasible, with two safe paths.

* `pool_frag_mass.npy` is float32 fragment masses only (89,279,145 entries, mean 125.6/mol) — it speeds the mass-matching legs but cannot supply atom/retention-mask tensors, so the non-frozen graph path needs either a precomputed graph cache or runtime RDKit.
* Recommended (no RDKit on Kaggle): ship the S31 graph cache for the candidate union (CV5.0 slates + panel slates ≈ 60–90k deduped keys, ≈5.85 KB/mol → ≤0.8 GB raw) as a Kaggle dataset next to `pool_frag_mass/pool_frag_off`. On T4: measured 4080 forward ≈ 11–13 ms/slate (graph 2.75 + peak 0.45 + iso head 9.71) → T4 fp32 4–8× slower (48.7 vs 8.1 TFLOPS) → 400 slates ≈ 20–40 s batched + graph lookup/collate 5–10 s. Matches the on-disk anchor in `src/s20_xphys_model.py:8` ("<90s Kaggle T4 inference for 400 mols x 25 cands").
* Fallback: runtime `smiles_to_graph_and_cleavage` on ~10k candidate mols at 3.2 ms/mol (2–4 workers → ~10–30 s; MW≥900 tail is 17 ms/mol).

Either way: strict fp32, no autocast, deterministic collate, ≤25-candidate slates from the CV5.0 parent file. Inference VRAM is trivial (<2 GiB for B=1).

# Part 6 — 30-minute Pilot Kill-Check (before the full launch) + the 4 binding gates

## 6.1 Pilot (≈30 min, then GO/NO-GO for the 6–7 h run)

1. Build a 500-slate smoke split (real queries, mixed K=16–25). T+0–8 min.
2. Train 300 steps at B=16 (2 seeds). T+8–20 min.
3. G3-equivariance: `err_fp32 < 1e-6` (expect 0.0) + `err_fp64 < 1e-10` + deterministic-repeat `< 1e-6` on 25 real slates. Hard kill if violated (S26's C10 was the historical failure).
4. G3-shuffle direction: on 200 slates, MRR(real) − MRR(shuffled) ≥ +0.01 already at 300 steps AND shuffled MRR ≈ random-1/K band (no shortcut; S26 TanOnly failed the equivalent C8).
5. G2 sanity: tensor-audit hook asserts no Tanimoto/pred-cos/structure-centrality tensor reaches `forward`; fit the parameter-free Tanimoto-centrality control on the smoke dev; record S31@300 vs control (direction only at pilot; ≥+0.003 is a final-gate threshold).
6. Zero-leak: recompute slate ∩ selected-tier blacklist == 0 on disk; run S31 over np246 slates and a 500-molecule CV5.0 subset → finite logits; print the loss trend (decreasing).
7. Timing probe: measure steps/h at B=16, K=25 → must support 40k steps ≤ 8 h (verified 7,325 steps/h); print the T4 projection.
8. NO-GO conditions: equivariance ≥1e-6, shuffled-null excess > 0.002, any blacklist overlap, or steps/h < ~5,000 → fix or kill; never launch the overnight run blind.

## 6.2 The four binding gates (from `documents/casmi26-codex-mainline1234-audit-20261208.md:195`; all must pass to deploy)

```text
G1  beat the monotonic logistic fusion of member scores (V10,V9,V7CP,V11,ICE,GL,S20,D2 — or the
    Ultra-Lean PoE when it exists) by >= +0.003 on the CV5.0 dev folds, structure-clustered
    bootstrap CI lower > 0 (10k draws, seed 20261206, Murcko-scaffold clustering).
G2  beat the Tanimoto-centrality control by >= +0.003 on CV5.0 dev (same bootstrap). The control is
    parameter-free slate centrality (mean/max Morgan-2 Tanimoto to peers, monotonic-z) fused onto
    the FPNet parent exactly like a candidate reranker.
G3  shuffled-spectrum null: Δ_null := MRR(shuffled) − MRR(real) must be <= −0.003 (the real
    spectrum beats the shuffled one by >= 0.003 — shuffling destroys the signal), AND the shuffled
    MRR must be indistinguishable from the random-1/K band,
    AND fp32 permutation equivariance < 1e-6 (fp64 < 1e-10), AND deterministic repeat < 1e-6.
G4  zero-leak: S31 training molecules ∩ (CV5.0 holdout keys+ik14 ∪ cb/hard/np1500/tof2k/np246/
    sealed20/enp250 truth keys+ik14 ∪ blind_holdout ∪ val1000) == 0 (asserted on disk for the
    selected tier; Tier S additionally removes all panel decoy keys),
    AND cb VETO clean: r1_flips_hilib == 0, d_hilib >= −0.001, r1_harm_icecov == 0,
    Δcb >= −0.0015, AND np246 real-NP direction Δ >= 0.
```

MDE discipline: n=5,506 detects Δ≈+0.004 at α=0.05/power=0.8 — CV5.0 is the prerequisite for any +0.003-level claim; np246 (n=246) resolves only ~±0.04 and is direction-only. Two consecutive dev rounds without gain → return to diagnosis, no tuning.

# Part 7 — Sequencing, decision tree, risks

| Day | Action | Decision |
|---|---|---|
| D1 (today) | Mainline-3 already builds CV5.0 (2–3 h). This track: build S31 pool-graph cache + slate builder + 30-min pilot; if GO → launch 30–40k-step run (6–7 h). S29a/S29b Kaggle commits proceed untouched | GO/NO-GO |
| D2 | CV5.0 full scoring + PoE fit; S31 training completes; first G1–G4 evaluation | PoE fit; S31 v1 gates |
| D3 | S31 2nd seed + gate re-run; freeze decision | S31 in/out |
| D4–D6 | Selection/hedging/format protection only; no new methods within 48 h of deadline | final combo |

Risks (each with its gate): e180/domain water (pure-real training + exposure layering), Tanimoto-centrality shortcut (G2 + no-tanimoto-input audit), fp32 equivariance regression (fp64-reduction design + hard unit test, prototype-verified at 0.0), K=16–25 vs production slate mismatch (mixed-formula builder at the measured 0.72–0.88 ratio), T4 OOM (≤2 GiB inference), training VRAM (19.3 GiB measured ≤ 32 GiB, B=8 fallback), CV5.0 build bugs (SHA-frozen manifest + independent recompute), MDE limits on np246/cb (direction-only reporting).

Bottom line: CV5.0 (≈2–3 h) restores a 5,347-molecule measurement floor; the 4–6-param PoE is the near-zero-risk safety net; S31 is the ≈13–15% probability high-ceiling bet whose only path to the podium is passing G1–G4. Expected floor stays `B1+A1+D6` (0.536–0.540); S31 passing all four gates is the only identified lever toward 0.542–0.545.
