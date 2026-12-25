## Round-2 verdict

Your conclusion is directionally right, but two Round-8 assumptions need correction:

- **H5 should be killed.** The 6.64% figure is a raw-InChIKey versus metric-InChIKey comparison, not corrupt shipped keys.
- **The H1 adduct bug is real and larger than just formate.** It is not a reason to fix `casmi/chem.py`; it is a reason to rebuild the H1 feature vocabulary before training MultiFP.

The best route to Gold is now:

1. **H1-MultiFP with corrected adduct conditioning**
2. **H2/S2-v3 retrained on genuinely larger, multi-domain OOF**
3. **H4s only as a calibrated Rank-1 gate using new upstream features**
4. **H6 only if S16b/S16c2 produce measured positive evidence**
5. No dependence on the current public late-stage rerank family

I estimate **H4s alone at +0.002–0.005 marginal LB**, not +0.006–0.012. A measured H1-MultiFP plus H4 could plausibly move `0.536 → 0.540–0.548`; `0.550+` remains an upper-tail outcome requiring at least two independent upstream gains.

No repo files were edited, and nothing was submitted or written to Kaggle.

---

## 1. H5: kill the identity diagnosis

Round 8 cites [scout README](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/scout/c3/README.md:24), which claims 47,193 shipped keys do not match their structures. The Round-8 document itself repeats this at [line 148](/root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-round8-gold-plan-20261206.md:148).

The source of the mistake is [foldsafe_c3.py](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/scout/c3/foldsafe_c3.py:313), which treats `pool_keys_rdkit.parquet.key_rdkit` as the corrected identity. That field is plain raw InChIKey14, not the official score key.

A concrete counterexample:

```text
SMILES: N#CO
pool_meta.key:              OWIKHYCFFJSOEH
chem.score_key('N#CO'):    OWIKHYCFFJSOEH
chem.raw_key('N#CO'):      XLJMAIOERFSOGZ
pool_keys_rdkit.key_rdkit: XLJMAIOERFSOGZ
```

The full consequences of the audit are:

- `pool_meta.key`: **710,701 unique values**, zero missing.
- `key_rdkit`: **710,405 unique values**, 296 excess duplicate rows.
- `key` versus `key_rdkit`: **47,193 mismatches = 6.6403%**.
- Your fresh random 5,000-row `key` versus `chem.score_key(smiles)` probe: **0 mismatches, 0 Nones**.

That last result is exactly what the official metric predicts. [chem.py](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/input/datasets/dmitriigluzdov-casmi26-attributed-v4g-reproduction-assets/casmi26-v3-models/code/casmi/chem.py:203) applies tautomer canonicalization before making the key.

The live S17 PubChem path computes fresh `chem.score_key` for each candidate and compares it to the shipped pool key set at [frozen_0465_code.py:610](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:610). S12b/S17 therefore use the correct official identity semantics.

Also, the PubChem base/delta/growth union is already implemented: the worker appends `delta_pc` and `growth_pc` stores at [line 608](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:608). The current manifest counts are:

- base: 105,875,489
- delta: 36,303
- growth: 11,177

**Ruling for H5 identity repair: KILL.**
There is no shipped-key fix to perform in S12b/S17. The only surviving H5 fragment is family-survival accounting, which is already covered by H6.

---

## 2. Lever D: the H1 adduct defect is real

The defect is exactly where you found it. [features.py:4](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/features.py:4) contains `[M+FA-H]-`; [features.py:28](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/features.py:28) assigns:

```python
ADDUCTS.index(adduct) + 1 if adduct in ADDUCTS else 0
```

[prepare.py:43](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/prepare.py:43) passes the original train adduct unchanged into that function.

The answer to your explicit question is: **`long/prepare.py` does not drop formate rows. It zero-maps them.**

Verified counts:

| Data | Actual formate spelling | Rows | Mapping |
|---|---|---:|---|
| train | `[M+CH2O2-H]-` | 83,188 | unknown index `0` |
| train | `[2M+CH2O2-H]-` | 665 | unknown index `0` |
| test | `[M+CH2O2-H]-` | 31 | unknown index `0` |
| train/test | `[M+FA-H]-` | 0 | never observed |

More broadly, **469,608/2,539,608 = 18.49% of training spectra** map to unknown. The largest avoidable groups include:

- `[2M+Na]+`: 190,033
- `[2M+H]+`: 92,041
- `[M+CH2O2-H]-`: 83,188
- `[2M-H]-`: 56,172
- `[M-H2O+H]+`: 21,682, which should alias to the existing `[M+H-H2O]+`

This matters because the model embeds adduct identity directly in [model.py:10](/root/autodl-tmp/enveda-casmi-2026/experiments/public-intel/long/model.py:10).

Important implementation point: **do not patch only inference time.** The index reserved for `[M+FA-H]-` was never trained. A new checkpoint must be trained after canonicalizing aliases and expanding the common standard-adduct vocabulary. Fix formate first, then the common dimers and water-loss aliases.

**Ruling for D: MODIFY.**
Keep the exact-mass assertion, but stop treating this as a pool-adduct bug. Rebuild H1/H1-MultiFP preprocessing with a canonical alias table. Expected direct gain is uncertain but real; the test-side impact alone is 31/1,213 spectra, about 17/400 molecules.

---

## 3. U2: Engine 1 and Engine 2 do not currently use D2

The actual frozen code confirms both engine paths:

- **Engine 1** uses `casmi26-fpnet-full1/fpnet_full1.pt`, not D1 and not D2, at [frozen_0465_code.py:851](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:851).
- **Engine 2** loads `fp_single_s2.pt` and `fp_merged_m1.pt` from `casmi26-fp-models-v2`, as shown in the embedded runner at [line 582](/root/autodl-tmp/enveda-casmi-2026/notebooks/repro/strongest-0.517/frozen_0465_code.py:582).
- D2 was added only to the separate PubChem channel, with the V3/V4 `casmi` collision repair at [wave10_pubchem_d2_dnx.py:207](/root/autodl-tmp/enveda-casmi-2026/src/wave10_pubchem_d2_dnx.py:207).

D2 is not a safe drop-in replacement for either engine:

| Set | AB | D2 | Interpretation |
|---|---:|---:|---|
| panel NP, unseen | 0.6312 | 0.6766 | Strong D2 gain |
| hold-300 | 0.9381 | 0.9088 | D2 loses |
| train-300 | 0.9470 | 0.9133 | D2 loses |
| production AB+0.5×F0 | 0.9405 | — | Better than D2 on hold |

These figures are in [d2_nx_long_poolwindow_audit.json](/root/autodl-tmp/enveda-casmi-2026/experiments/verify-dreamsfp/d2_nx_long_poolwindow_audit.json:1). Median `Prod` versus D2 correlation is 0.94–0.96, so this is also not a highly orthogonal universal channel.

The existing ranker was trained against full1/fp-model statistics. Averaging D2 into the model bank without rebuilding the ranker changes feature distributions while preserving old coefficients.

**Ruling for U2: MODIFY.**
Keep D2 in the PubChem path where it was measured. Do not patch or replace Engine 1/Engine 2 with D2. If D2 is used elsewhere, make it a continuous residual inside a retrained S2-v3 ranker and gate it by domain/feature availability.

---

## 4. Neural leverage is substantial, but not a recall mechanism

### S2-v2

S2-v2 is not feature-starved. It has 108 features, including DreaMS cos/fp/comb plus 20 transformed variants. The LGBM fold models show `dreams_v2_cos`, `qr_dreams_v2_cos_*`, and `qr_dreams_plus_fr_z` among their most-used features. Its final fusion is `LGBM 0.55 + SetMLP 0.25 + Linear 0.20`, at [train_s1_s2_v2.py:320](/root/autodl-tmp/enveda-casmi-2026/src/train_s1_s2_v2.py:320).

On the 120-molecule Cohort-B audit, S2-v2 reached:

- MRR@25 `0.93341`
- disjoint `0.93467`
- versus 0.517 base: `+0.01711`, 95% CI `[+0.00298,+0.03582]`, `5W/0L`
- Class-2: `+0.02013`, `5W/0L`

That is real local evidence, but it was measured on a small, already high-recall cohort. It does not imply another +0.02 LB.

### S17 outer neural cell

S17 uses fixed leader-safe RRF:

- Rank 1: neural weight `0.25`
- Ranks 2–25: neural weight `0.75`
- `CUSTOM.rescue = 0`

The configuration is visible in the S17 notebook around [line 19](/root/autodl-tmp/enveda-casmi-2026/notebooks/submission/candidate-s17-v10-s12b-long-d2-dnx/casmi26-s17-v10-s12b-long-d2-dnx.ipynb:19). Thus H1 can strongly influence ranks 2–25, but outsider neural scores do not automatically recover missing candidates in the current variant.

The independent catalogue combiner gives a warning: adding all neural features improved test MRR by only `+0.0167` on 30 queries, one win and zero losses, with a 95% CI touching zero. That is an exploratory signal, not validation for another model addition.

**Consequence:** H1-MultiFP is worth doing because it upgrades the feature generating the 0.75 tail weight and can provide new H4s evidence. It is not a recall upgrade by itself.

---

## 5. Can H4s deliver +0.006 to +0.012?

### With the current feature set: probably not

Your four-arm probe is the strongest reason to reject the optimistic Round-8 forecast:

| Arm | NP250 Top-25 MRR | Delta | Evidence |
|---|---:|---:|---|
| Continuous base | 0.56752 | — | control |
| Global rank-only fusion | 0.53014 | -0.03738 | `P=0.0010`, `32W/53L` |
| Continuous base + residual | 0.56593 | -0.00159 | neutral |
| Conditional logit | 0.56550 | -0.00202 | worse |
| Conditional logit + gate, τ=.10 | 0.56911 | +0.00159 | `P=0.807`, `17W/12L`, Rank-1 `1W/2L` |

That does not support a +0.006–0.012 expectation.

The state distribution also explains the cap:

- Rank 1: 102/231 = 44.2%
- Ranks 2–10: 81/231 = 35.1%
- Ranks 11–25: 13/231 = 5.6%
- Ranks 26–100: 20/231 = 8.7%
- Beyond 100: about 6.5%

A **tail-only rescue** of all 20 surviving-but-outside-Top-25 truths to rank 25 adds at most:

```text
(20/231) × (1/25) = 0.00346
```

before displacing existing candidates. So pure survival cannot bridge the remaining gap.

There is no mathematical cap on Rank-2→Rank-1 gains. Across 400 hidden molecules, moving `0.536 → 0.550` requires 5.6 reciprocal-rank units, equivalent to about **11.2 net Rank-2→Rank-1 corrections**. That is possible in principle. It is not supported by the current gate, which lost two leader swaps and won one.

### Therefore

- **H4s with all existing long/D2/NX/ICE/GL/FLARE features:** expected `+0.002–0.005`; upper tail `+0.008`.
- **H4s with genuinely new H1-MultiFP signal:** can plausibly reach `+0.004–0.008`, but only after a clean 2k+ OOF run.
- **H4s alone as the main 0.550 bet:** reject.
- **Pure late-stage reranking using the current public signals:** effectively capped near `+0.003–0.005`.
- **A +0.015–0.030 jump:** overwhelmingly requires better upstream candidate/model quality, especially Class-2/Class-3a recall and rank quality.

---

## 6. Public Dec-6 drops

The captured notebooks contain source but essentially no completed scoring outputs. Titles and pending version logs are not validation.

- **STRAT / weak-vs-nonweak:** source-only or pending. It restores an earlier snapshot wholesale. Applied to S17, that can undo Long/D2 changes that intentionally moved Rank 1.
- **R1R / R1N:** source-only. They restore the old leader only where late stages moved it. This directly conflicts with the objective of H1/H4 improving leaders.
- **AN2W:** weak-only analog insertion. It overlaps the existing MS2-verified T5 analog rescue and the earlier public global insertion, which fell from 0.524 to 0.522.
- **FCLC:** rank-1-only simulator correction. It is the only late-stage public idea worth a fixed replay because S17 already computes ICE/GL scores.
- **SDR:** neural disagreement tail reordering. It overlaps S17’s existing continuous long/v80/D2 fusion and rank-only fusion has already failed.
- **Spectral Parallax:** already invoked in S17 at the outer cell containing `parallax_physical.apply`; adding it again would duplicate a stage.
- **kz529 DreamFuse:** another DreaMS embedding + pool-vector RRF, but S17 already has D2 and DreamsNX. Its global RRF on ranks 2–25 is structurally similar to the lethal rank-only arm. KILL.
- **dn_insert:** one generated candidate per molecule with no stored OOF hit rate or scoring receipt. Fold-safe Class-3 work found 4.5% generation recall and median sibling rank 25, with zero Rank-1 hits in 11 generations. A single unverified insertion has negative expected value. KILL.

The real late-stage budget should be one fixed FCLC replay, not a portfolio of public cells.

---

## 7. PubChem claim needs correction

The two large Dec-5 datasets are not equivalent to “expanded recall.”

The [Iglovikov fingerprint dataset](https://www.kaggle.com/datasets/iglovikov/casmi26-pubchem-fp) manifest reports exactly:

- base: 105,875,489 rows
- delta: 36,303
- growth: 11,177

Those are the **same store counts already used by S17**. `pc_fp_sel.npy` is 135.4 GB uncompressed, matching fingerprints for that existing tier. It is a precomputed fingerprint companion/runtime option, not evidence of new candidate structures.

The [open PubChem tier](https://www.kaggle.com/datasets/keithtyser/casmi26-open-pubchem-tier-v1) contains a 94,275,722-row fingerprint index and expects an external `casmi26-pubchem-tier` candidate view. It is not yet demonstrated to add unique metric identities or truth recoveries over S17’s 105.9M base+delta+growth union.

**Ruling:** label Iglovikov as a fingerprint/runtime asset, not recall. Do not spend a submission on Keith’s tier until an identity-level union probe shows net new truth identities.

---

## 8. Explicit KEEP / MODIFY / KILL rulings

| Item | Ruling | Required condition or reason |
|---|---|---|
| **A: MAGMa** | **KILL** | Existing full-ensemble result is `+0.000595`; no credible marginal path. |
| **B: MS2Analyzer/SMARTS** | **KILL** | Failed standalone and ensemble gates; Top-25 has almost no sulfate/phosphate ambiguity. |
| **C: pH 7.4** | **KILL** | `--ph` unused, hard-coded chemistry, and formate/chloride false-penalty risk. |
| **D: adduct audit** | **MODIFY** | Keep mass assertions; expand/canonicalize H1 training vocabulary and retrain. |
| **E.1: ArcFace K=3** | **KILL** | Large classification prior; H1 is retrieval, and the current budget has better uses. |
| **E.2: global rank matching** | **KILL** | Confirmed lethal: `−0.03738`, `P=0.0010`. |
| **E.3: Expected-MRR@25** | **KEEP** | Use as the exact promotion/harm decision rule inside H4s, not as a new ranker. |
| **E.4: S16a postmortem rule** | **KEEP** | No correlated channel changes Rank 1 without posterior calibration and cross-fitting. |
| **H1-MultiFP** | **KEEP** | Highest upstream EV. Correct adduct vocab; one seed; fixed candidate benchmark; then outer replay. |
| **U2: D2 into Engine 1/2** | **MODIFY** | D2 remains PubChem-only unless a retrained engine ranker proves cross-domain gain. |
| **H4s** | **MODIFY** | Build only on new/decorrelated features; require ≥2,000-molecule OOF, 4/5 folds, two panels, `Δ≥+0.004`. |
| **H5** | **KILL** | 6.64% is raw-key versus score-key; no live identity defect. |
| **H2 / S2-v3 retrain** | **MODIFY** | Use 2k+ multi-domain OOF; must beat S2-v2 and preserve Rank-1; expected `+0.001–0.004`. |
| **H3: FCLC** | **MODIFY** | One predeclared replay using existing ICE/GL scores; kill below `+0.003` or Rank-1 harm `>0.005`. |
| **H3: STRAT** | **KILL** | Source-only evidence and conflicts with S17’s distributed improvements. |
| **SDR / AN2W / R1R / R1N** | **KILL** | Redundant with T5 and H1, or explicitly roll back desired neural leader changes. |
| **H6: PubChem recall** | **MODIFY** | Treat Iglovikov as compute-only; require identity-level new-truth survival before Keith union work. |
| **H6: FIORA graft** | **MODIFY / HOLD** | S16a confirmed negative; wait for S16b/S16c2 and apply only the positive socket inside the PC MS2 component. |
| **kz529 DreamFuse** | **KILL** | Strong overlap with D2/NX and global tail RRF risk; no scored evidence. |
| **dn_insert** | **KILL** | No OOF precision, weak de-novo recall, single-candidate insertion can only displace a better candidate. |
| **Guarded overlay family** | **KILL** | Pending/source-only and largely reverses changes S17 is deliberately making. |

---

## 9. Recommended wave order

1. **Score S17-v5 once** after confirming the fresh smoke receipt shows D2 and DreamsNX actually applied, `emb=True`, no missing-asset fallback, and unchanged zero-weight behavior.
2. **Train one H1-MultiFP seed** with corrected adduct aliases. Use the 10,226-bit pool target for direct integration, with MultiFP as an auxiliary structural head if needed. Require candidate MRR above the current `0.82125` blend and correlation below roughly `0.90` with Long.
3. **Replay H1-MultiFP through S17’s outer Cell 10**, not merely through its standalone candidate test. Compare the full `0.65 long + 0.35 v80` path.
4. **Retrain S2-v3 on 2k+ identity-disjoint OOF** only if the larger cohort has real channel diversity rather than repeated panel molecules.
5. **Run H4s using H1-MultiFP as new input**, with the Expected-RR gate and no unconditional Rank-1 changes.
6. **Use one FCLC-only cheap test** if a submission slot remains.
7. **Do not start kz529, dn_insert, STRAT, or R1R/R1N work.**

Hard kill for H4s: OOF gain below `+0.002`, less than 4/5 fold agreement, only one panel positive, or Rank-1 harm above `0.005`.

---

## 10. Round-3 disagreements to settle

1. **Which H1 target actually integrates?** I recommend the 10,226-bit pool space because it preserves direct Outer-Cell-10 scoring. A separate 4,263-bit MultiFP tower needs an explicit two-tower scoring design.
2. **Does H4s have new information?** If H1-MultiFP fails or is highly correlated, H4s should be killed rather than trained on the same already-used channels.
3. **What unique identities do the Dec-5 PubChem datasets add?** Iglovikov currently looks like the existing 105.9M tier plus fingerprints, not expanded recall.
4. **What are S16b/S16c2 scores?** No FIORA graft can be justified before those readouts.
5. **Where is the clean v5 receipt?** The retained local v3 output still records the old collision and `emb=False`; v5 must provide the new receipt.
6. **16 GB or 32 GB local GPU?** The current container reports 32,760 MiB total, while the task assumptions say 16 GB. Train initial batches for the 16 GB case regardless.

The strongest Round-2 conclusion is therefore: **kill H5, fix the H1 adduct vocabulary, bet on a new upstream representation, and treat every late-stage-only improvement above roughly +0.005 as unsupported until a larger paired OOF run proves it.**