**FINAL VERDICT: FIX-THEN-GO.** The current staged kernel is a **NO-GO for submission** until the T4 precision defect is fixed and a Kaggle T4 smoke run passes. The scientific direction is credible, but the claim that every Codex Round-6 hard gate passed is not supportable.

## Must-fix blockers

### 1. DreamsFP-D2 bypasses the required T4 FP16 attention recipe

The production loader directly calls `dm.load_dreams_fp()` at [wave10_pubchem_d2_dnx.py](/root/autodl-tmp/enveda-casmi-2026/src/wave10_pubchem_d2_dnx.py:231), then enters FP16 autocast on T4 at [wave10_pubchem_d2_dnx.py](/root/autodl-tmp/enveda-casmi-2026/src/wave10_pubchem_d2_dnx.py:279).

The D2 checkpoint stores `attn_fp32=false`, inherited from BF16 training. Under FP16, DreamsFP must override Attention to FP32. The repository’s own generic loader specifies this:

- [fpnet6.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/fpnet6.py:220) maps FP16 to `attn_fp32=True`.
- [fpnet6.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/fpnet6.py:258) applies that recipe in `ModelBank`.
- Production bypasses `ModelBank`.
- [dreams_model.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v4b-models/code/casmi/dreams_model.py:207) executes FP16 attention when `fp32=False`.

I forced FP16 locally on the RTX 4080. The wrong and corrected paths stayed finite, but logits differed by up to `0.0625`, with cosine `0.9999967`. This is silent score drift, not an immediate NaN on this sample. T4 has FP16 tensor cores but a much narrower exponent range than the BF16 path used to produce the verification reports, so it remains an unverified production risk.

Required fix: after loading D2, determine the actual autocast dtype and call `fpnet.apply_dreams_recipe(model, amp_dtype)` before inference, then record the returned recipe. Add a forced-FP16 test; the current test only checks finiteness on the local BF16-capable GPU at [test_wave10_pubchem_d2_dnx.py](/root/autodl-tmp/enveda-casmi-2026/tests/test_wave10_pubchem_d2_dnx.py:104).

### 2. S17-v10 did not pass all literal Round-6 hard kill gates

The required thresholds are in [casmi26-codex-round6-audit-20261206.md](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-round6-audit-20261206.md:258). The tested global DreamsNX arm does not clear them:

| Gate | Required | Observed | Result |
|---|---:|---:|---|
| DEV_80 strict weighted MRR | ≥ 0.7590 | 0.75622 | Fail |
| DEV_80 strict macro MRR | ≥ 0.7590 | 0.75245 | Fail |
| DEV_80 per-domain minima | All five | Only `np` passes | Fail |
| SEALED_20 bootstrap vs C0 | P ≥ 0.95 | P = 0.6970 | Fail |
| SEALED_20 positive polarity | ≥ −0.005 | −0.00757 | Fail |
| NP250 TruthPop0 | ≥ 0.2380 | 0.22263 | Fail |
| Exact S16c2 lib | ≥ 0.9343 | 0.93027 | Fail |
| Exact S16c2 nospec | ≥ 0.9282 | 0.92424 | Fail |
| v10 dbdrop | ≥ 0.6925 | 0.68770 | Fail |
| TruthPop0 dbdrop | ≥ 0.3680 | 0.36583 | Fail |

The DEV_80 domain result is visible at [s1_15k_ens2_dev80_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/s1_15k_ens2_dev80_report.json:276). The sealed polarity and weak bootstrap result are at [s1_15k_ens2_LOCKBOX_sealed20_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/s1_15k_ens2_LOCKBOX_sealed20_report.json:282).

`PureMS2 = 0.57978` clears `0.5740`, and `v10_prior = 0.96658` clears the no-regression requirement. Those are the only two absolute NP250 gates that clearly pass.

This does not prove the final Socket-1 integration is bad because Round-6 gates targeted a different global fusion. It does mean the final sign-off must either re-baseline the gates explicitly for Socket 1 or stop claiming all Round-6 gates passed.

### 3. Upgrade #1’s 0.65/0.35 evidence is not traceable

The staging code hardcodes the blend at [stage_wave10_champion.py](/root/autodl-tmp/enveda-casmi-2026/scripts/stage_wave10_champion.py:100) and stages the full-data `final_model.pt` at [stage_wave10_champion.py](/root/autodl-tmp/enveda-casmi-2026/scripts/stage_wave10_champion.py:106).

The supplied reports establish only standalone diagnostics:

- Long best validation MRR: `0.7180427` at [training_result.json](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/training_result.json:3).
- V80 best validation MRR: `0.6602795` at [training_result.json](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/spec_models/v80/casmi_spectrum_model_ours_v80/training_result.json:3).
- These use the same 1,000 diagnostic identities. The paired standalone difference is `+0.05776`, P≈1.0—not a candidate-level measurement of the `0.65/0.35` ensemble.
- No listed artifact contains either `+0.0757` or `+0.0837` for the long/v80 ensemble.
- The diagnostic WON `0.718` comes from `best_validation_model`; production stages the full-data refit. The file explicitly warns against re-evaluating that refit on the former holdout at [training_result.json](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/training_result.json:12).

A traceable same-key, candidate-level A/B report is required before treating the blend weight and claimed P-values as validated.

### 4. The “bit-exact alpha=0 no-op” claim is overstated

The scoring math is an exact identity, but the full `pc_map` is not. At alpha zero, the function strips `ext_pc` fields at [wave10_pubchem_d2_dnx.py](/root/autodl-tmp/enveda-casmi-2026/src/wave10_pubchem_d2_dnx.py:541). The returned hash excludes those fields at [wave10_pubchem_d2_dnx.py](/root/autodl-tmp/enveda-casmi-2026/src/wave10_pubchem_d2_dnx.py:187).

The test explicitly expects the fields to disappear at [test_wave10_pubchem_d2_dnx.py](/root/autodl-tmp/enveda-casmi-2026/tests/test_wave10_pubchem_d2_dnx.py:171). Therefore this is “bit-exact ranking state,” not “100.000% identical `pc_map`.” Production uses `alpha=0.35`, so this is not the main submission blocker, but the invariant and test need correction.

## Code and staging findings

| Check | Result |
|---|---|
| Notebook SHA and staging receipt | Pass: both are `f3c579…31a9d`. |
| Dataset SHA manifest | Pass: all three files validate. |
| Outer Cell 10 excludes long from `_seed_folders` | Pass at [stage_wave10_champion.py](/root/autodl-tmp/enveda-casmi-2026/scripts/stage_wave10_champion.py:94). |
| Long bundle preserves `model.py`, `features.py`, `config.json` | Pass. The staged long files are byte-identical to the public v1 bundle. |
| Commit smoke versus hidden branch | Commit uses `lib_tau=1e9`; hidden uses `0.90`, as configured at [stage_wave10_champion.py](/root/autodl-tmp/enveda-casmi-2026/scripts/stage_wave10_champion.py:429). The commit therefore does not exercise the Class-1 skip path; the synthetic test does. |
| `molecule_id` type | Pass for the actual schema. Train/test/sample IDs are strings such as `m_005e53`; JSON round-trip and Cell 43 lookup remain string-compatible. |
| `promotion_evidence['zf']` | Pass. It is recorded in Cell 34 and consumed before Cell 41. Cell 43 ignores `zf`, so the extra field cannot break Frozen Cell 43. |
| `keep_rel150_r1` | Pass. It protects the original top key only when `raw_fz-best_pool_fz>150` and `pop<5`. |
| `S/top_pop/fz_top/best_pool_fz` | Correctly retained as original channel calibration state. Cell 43 uses candidate-specific `S/pop/raw_fz` from promotion evidence. |
| Multiprocessing fork after CUDA | Residual risk, but not a new blocker. S12b already used this pattern successfully on Python 3.13/Kaggle; workers touch only CPU/RDKit. |
| Outer Cell 37 S12b KEEP1 | Bit-exact unchanged. Recursive decompression found zero `S15c`, `wave8_fiora_flare`, or `fiora_flare` strings. |
| S16a/S16b exclusion | Pass: no Wave-9, Dual-FIORA, or cold-decoy code was found recursively. |

## Statistical assessment

The reported Upgrade #2 totals are arithmetic-consistent with the JSON, but they combine the D2 backbone gain and the DreamsNX marginal gain:

| Regime | S12b | + D2 | + DreamsNX | DreamsNX marginal |
|---|---:|---:|---:|---:|
| ALL `fp_only` | 0.51453 | 0.55985 | 0.57978 | **+0.01993** |
| ALL TruthPop0 | 0.19435 | 0.21876 | 0.22263 | **+0.00386** |
| ALL v10 prior | 0.96480 | 0.96090 | 0.96658 | **+0.00568** |
| SEALED `fp_only` | 0.45324 | 0.52575 | 0.52271 | **−0.00304** |

The totals are visible in [w10_s1_ens2_ALL_all_wave10_sockets_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/w10_s1_ens2_ALL_all_wave10_sockets_report.json:140) and [w10_s1_ens2_LOCKBOX_sealed20_wave10_sockets_report.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/w10_s1_ens2_LOCKBOX_sealed20_wave10_sockets_report.json:140).

Thus:

- `+0.0653 ALL fp_only` is the full S12b→D2→DNX chain, not a DreamsNX-only gain.
- `+0.0223 v10 dbdrop` similarly contains almost all of its benefit from D2; DreamsNX adds only `+0.00037`.
- `+0.0210 TruthPop0 dbdrop` is mostly D2; DreamsNX adds `+0.00048`.
- BASE_CTRL is exactly `0.00000` across all three splits and every checked regime. This invariant passes.
- Sealed point estimates are positive versus S12b, but the v10 dbdrop CI is `[0.00000, 0.06944]`, P=0.8688, and TruthPop0 dbdrop CI crosses zero. “Positive on every regime” is true as point estimates, not as statistically established gains.

The DEV/SEALED split itself is clean: all 250 NP panel identities are absent from both the D2 and Fold-0 training partitions; 60 are hash-sealed. However, “one-shot” is not cryptographically auditable here because there is no Git ledger or immutable run log, and two sealed reports were produced one minute apart before the ALL report.

Rejections are sound:

- D2 outside VT remains correctly rejected following the corrected VT0 regression.
- Socket 3 remains correctly OFF: published pool residuals are neutral/negative.
- S15c is correctly discarded and absent.
- S16a/S16b are correctly decoupled pending LB attribution.

## Compliance

Strict Zero-NIST is supported by the available evidence:

- Long: competition `train.parquet` only, with `external_paths: []` at [config_long.json](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/config_long.json:31).
- D2: competition data plus host-permitted DreaMS, documented in the [D2 dataset](https://www.kaggle.com/datasets/ahmedberatozer/casmi26-dreamsfp-d2).
- DreamsNX: D2 plus competition training data only.
- DreaMS is explicitly permitted and NIST is explicitly prohibited in [competition_brief.md](/root/autodl-tmp/enveda-casmi-2026/docs/competition_brief.md:75).

Attribution is present in the D2 README and [LICENSE-NOTICE-DREAMS.txt](/root/autodl-tmp/enveda-casmi-2026/kaggle_datasets/casmi26-wave10-dreamsnx/LICENSE-NOTICE-DREAMS.txt:1). One metadata caveat remains: the private dataset declares only `MIT` at [dataset-metadata.json](/root/autodl-tmp/enveda-casmi-2026/kaggle_datasets/casmi26-wave10-dreamsnx/dataset-metadata.json:4), while its weights derive from DreaMS and competition CC-BY-NC data. The public long and D2 datasets correctly use “Other, specified in description.” Clarifying the private dataset description would be preferable.

Dataset count is **23/50**, pass at [kernel-metadata.json](/root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s17-v10-s12b-long-d2-dnx/kernel-metadata.json:15).

## Expected LB

Conditional on the T4 recipe fix and a clean Kaggle smoke run:

- Central estimate versus S12b `0.526`: **0.534–0.539**.
- Plausible range: **0.529–0.543**.
- A move above 0.543 would require better-than-expected transfer of the large local D2 signal. The local `+0.065` should not be interpreted as an LB forecast.

## Commands after approval only

No Kaggle action was run. The local shell currently has no `kaggle` executable. After the precision and evidence blockers are fixed, a T4 smoke passes, and you explicitly approve submission, the sequence is:

```bash
kaggle datasets list -s casmi26-wave10-dreamsnx
kaggle kernels push -p /root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s17-v10-s12b-long-d2-dnx
kaggle kernels status intoxicatinglips/casmi26-s17-v10-s12b-long-d2-dnx
kaggle kernels output intoxicatinglips/casmi26-s17-v10-s12b-long-d2-dnx \
  -p /root/autodl-tmp/enveda-casmi-2026/remote_outputs/s17_v10_smoke -o
kaggle competitions submit enveda-CASMI26-molecule-id-mass-spectra \
  -k intoxicatinglips/casmi26-s17-v10-s12b-long-d2-dnx \
  -v <KERNEL_VERSION> -m "S17-v10 S12b+long+D2+DreamsNX audited"
kaggle competitions submissions enveda-CASMI26-molecule-id-mass-spectra -v
```

The audit itself remained read-only: no files were edited, created, or deleted, and nothing was pushed or submitted.