# Deep Forensic Excavation of the `0.531` Ceiling & `0.531 → 0.56+` Breakthrough Blueprint

**Date**: 2026-12-11 | **Joint Analysis**: Antigravity + `cdx(max)` (`deepseek-v4-pro`, `reasoning_effort=max`)
**Primary Sources**:
- All 43 unpacked cells of `sanpier 0.531` + decoded `FROZEN_0465` (`experiments/forensics_0531_deep/sanpier_unpacked/`, `frozen_0465_cells/`)
- Live `S37a` Kaggle commit logs & 22 JSON audits (`experiments/forensics_0531_deep/s37a_live_outputs/`)
- 11 host-approved zero-NIST public dataset manifests (`experiments/forensics_0531_deep/open_libs_manifests/`)
- Local Fold-0 P0 (`1,321` mols) vs `E180X` & `weak`/`non-weak` rank-mass diagnostics
- `cdx(max)` adversarial war-room reply ([cdx_deep_0531_excavation_reply.md](file:///root/autodl-tmp/enveda-casmi-2026/experiments/forensics_0531_deep/cdx_deep_0531_excavation_reply.md))

---

## 1. The Root Cause of Our 4× `0.531` Freeze (Why Our Local P0 Ruler Fooled Us)

Unpacking `cell_38.py` (`_weak_group`) and `cell_39.py` (`STRAT`) in `sanpier 0.531` surfaced `ishankarnick`'s live hidden-LB probe findings:
- **`weak` (`pos_only`, `lib_max < 0.825`, no external-library Rank-1 hit)**:
  - **Hidden LB reality**: Ranks 2–25 hold **ONLY `~0.001`** of total LB MRR! The true answer is either **already at Rank 1** or **completely missing from the Top-25 list**.
  - **Local P0 (`1,321` mols) illusion**: Ranks 2–25 in `weak` hold **`29.77%` recall (`MRR_mass = 0.0975`)** — nearly **100× denser** than the hidden LB!
- **`non-weak` (`neg_only` + `dual` + `lib_hit`)**:
  - **Hidden LB reality**: **Rank 2 alone holds ~10% (`~0.050`) of the LB score!**
  - **Local P0**: Ranks 2–25 hold `21.34%` (`MRR_mass = 0.0742`), and `S38a/b` delivered **`neg +0.024` to `+0.040`**.

**Consequence (Joint Policy Rule T2)**:
- **HOLD raw `S38a`/`S38b`!** More than half of staged `S38a`'s P0 gain (`weak: 0.5191 → 0.5641`) came from swapping Top-25 ranks inside `weak`, which on hidden LB has `~0.001` upside and `-1/N` downside per false swap.
- **Policy Rule**: Reject any candidate whose P0 gain is >30% driven by `weak` Rank 2–25 swaps.

---

## 2. Six Newly Excavated Structural Ceilings & Bugs Inside `sanpier 0.531`

1. **Missing `500,000+` Host-Approved Zero-NIST Experimental MS/MS Spectra (`cell_18` Source C Disabled!)**:
   - `sanpier 0.531` mounts ONLY `taeyangg4/casmi26-extlib-gnps-full` (198k rows, ~99% synthetic `MULTIPLEX`, **0 MSnLib**, **0 GNPS-IMS**, **0 NIH-NP**) + `samartalwar` MassBank (124k rows, where `cell_18` L311 **hardcodes `adduct = '[M+H]+' if mode == 1 else '[M-H]-'`**!).
   - `cell_18` L329–374 **already has `Source C (extlib2)` coded**, but `ENABLE_EXTLIB2 = False` and zero `MSnLib` is mounted!
   - Host-approved (`#745228`, `#745148`), CC0/CC-BY, strictly NIST-free public datasets ready to mount:
     - `aryanawasthiteykik/casmi26-gnps-community-cc0` (`425 MB`): **506,939 spectra / 59,039 structs** (`357,199 MSnLib` + `20,714 GNPS-IMS timsTOF` + `24,349 Berkeley` + `20,684 MCE-Drug` + `6,940 NIH-NP` + `7,219 ReFRAME-CCS` + `4,820 BileLib19`, all 10 adducts).
     - `sergiomalv/casmi-open-msms-spectra` (`217 MB`): **421,671 spectra / 60,517 structs** (adds `18,544 MultiMS2:NEXUS` + `58,948` clean MassBank).
     - `develuse/casmi26-own-extclean-primary` (`88 MB`): clean `MassBank 2026.11` + `MULTIPLEX 1–6`.
     - `aryanawasthiteykik/casmi26-e180-not-in-train` (`51 MB`): **14,471 Enveda-180 Zenodo timsTOF spectra / 3,719 novel structs**.
     - `yehudaitkin/casmi-zenodo-top128-novel-spectra` (`5.5 MB`): **11,561 novel GNPS+MassSpecGym spectra / 3,782 structs**.
   - **Critical Rule (T9)**: Do **NOT** NP-filter direct experimental matches (`E180-not-in-train` / `Zenodo`); put them in an ultra-strict tier (`cos >= 0.95, |Δm| <= 3 ppm, K >= 6`).
   - **Critical Order-of-Operations (T1)**: Run extended `extlib2` inside `cell_18` **BEFORE** `submission_pre_uniq.csv` / `_weak_group` so newly matched `weak` molecules are **automatically reclassified out of `weak`** and escape the `STRAT` (Cell 39) wipe!

2. **`E180X` Tier-A Resurrection & `UNIQ 1.1` Collision Bug (T3 & T4)**:
   - On visible test commit, `E180X` (Cell 25) demoted `10/12` synthetic `enveda-180` Rank-1 structures (`182,895` Tier-A keys).
   - Cell 41 (`S37a` & raw `S38a/b`) runs **after** Cell 25 and scores all 25 rows — risking resurrecting sunken synthetics back to Rank 1 and creating global Rank-1 collisions.
   - **Fix**: Apply an explicit `E180X Tier-A` veto map BEFORE Cell 41 promotion, and verify adduct-aware `UNIQ` after promotion.

3. **Weak Candidate-Recall Ceiling (`476k COCONUT 2.0` + `98k ChEBI/LMSD` via `S38-SpecBiEnc-NP4` Whole-DB Retrieval)**:
   - Because `weak` Ranks 2–25 hold only `~0.001` LB mass, we can keep `weak` Rank-1 locked and use our **already-trained `S38-SpecBiEnc-NP4` (`fold=-1`, NP 4×, 10 adducts)** to retrieve exact-mass (`±10 ppm`) candidates from `coltondowning/natural-product-structure-library-full` (`476,956` COCONUT 2.0) + `sergiomalv/casmi-chebi-lmsd-structures` (`98,433` new ChEBI/LMSD) — replacing dead sunken Tier-A slots (T6) and rescuing `weak` misses (**Gate G3**: require local Fold-0 miss `rescue@1 >= 8%`, `rescue@5 >= 15%`, DB coverage `>= 10%`).

4. **Negative-Mode Forward-Model Blindness (`ISDB-NP` CFM-ID 4)**:
   - `ICEBERG` and `GLACIER` are strictly positive-mode; `neg_only` has zero physical forward spectrum matcher.
   - `hemantkumarbk/isdb-np-insilico-msms-library` (`298,084` CFM-ID 4 `[M+H]+` + `[M-H]-` spectra for `148,935` LOTUS NPs) provides the first physical neg-mode forward signal as a Z-fusion vote (**Gate G4**: neg_only rank-swap accuracy gain on Fold-0).

5. **Order-of-Operations & Adduct/Mass Hygiene (T5–T8)**:
   - Compute library neutral masses strictly from structure/InChI, never raw metadata adduct strings; enable formula-consistent multi-hypothesis adduct matching (`<3 ppm` strong, `3–10 ppm` weak).
   - Verify `E180X` InChIKey14 normalization consistency across `enveda-180` vs `natural_products` (T7).
   - Pre-index all 500k/575k libraries into neutral-mass bins + float16 tensors so smoke stays `<= 60 min` and hidden rerun stays safely `< 8.5h` (T8).

---

## 3. Quantitative `0.531 → 0.591` Decomposition & Staged 60-Hour Battle Plan

| Lever | Central LB Gain | Tail | Confidence | Local Gate |
|---|---:|---:|---|---|
| **L1**: `500k+` Zero-NIST Open-Library Overlay + Adduct Fix + `STRAT` Reclassification | **+0.012 – +0.028** | +0.050 | **High** | **G1**: Fold-0 true-R1 demotion `<= 0.2%` |
| **L2**: `S38a-v2` Multi-Paradigm Fusion (**`non-weak` ONLY**, `weak` R1 locked, `E180X` veto + `UNIQ` guard) | **+0.008 – +0.015** | +0.020 | **Med-High** | **G2**: Fold-0 `non-weak` neg MRR up, `0` weak changes, `<=1%` `lib_hit` R1 demotion |
| **L3**: Whole-DB `S38` Retrieval (`476k COCONUT 2.0 + 98k ChEBI/LMSD`) into `weak` misses / dead slots | **+0.004 – +0.018** | +0.025 | **Med** | **G3**: Fold-0 miss `rescue@1 >= 8%`, `rescue@5 >= 15%`, coverage `>= 10%` |
| **L4**: `ISDB-NP` CFM-ID 4 Forward Matcher (**`neg_only` prioritized**) | **+0.003 – +0.010** | +0.012 | **Med** | **G4**: Fold-0 `neg_only` rank-swap lift |
| **L5**: `S38-v2` Retrain on `train + 60–80k clean non-synthetic MSnLib/GNPS-CC0/MassBank` | **+0.003 – +0.012** | +0.015 | **Low-Med** | **G5**: Beats `S38-NP4` on Fold-0 bridge, `neg` MRR & `NP+COCONUT` |
| **Stacked Central** | **+0.030 – +0.055** | — | — | **Target: `0.561 – 0.586`** |

### Strictly Staged A/B Execution Plan (1 Lever per Submission)
- **Wave 1 (Today, Dec 11 — 2 of 4 daily slots)**:
  1. **`C1-OVERLAY` (Lever 1 ONLY + `STRAT` T1 fix + `E180X`/`UNIQ` hygiene)**: Extended zero-NIST open-library overlay inside `cell_18` (`MSnLib` 357k + `GNPS-CC0/IMS/NIH-NP` 150k + `MultiMS2` 18.5k + `MassBank 2026.11` + ultra-strict `E180-not-in-train`/`Zenodo-Top128`), fixing hardcoded MassBank adducts and verifying `STRAT` reclassification. *No S38 fusion yet.* Target: **`0.541 – 0.551`**.
  2. **`C2-FUSION` (`C1-OVERLAY` + Lever 2)**: Adds our already-trained `S38-SpecBiEnc-NP4` (`155.7 MB`) **strictly on `non-weak` (`neg_only + dual + lib_hit`)**, `weak` Rank-1 100% LOCKED, `E180X Tier-A` veto + adduct-aware `UNIQ` guard, upgrading `S5_LOCKED` to `S38`-fused `non-weak` R1/R2 adjudication. Target: **`0.547 – 0.558`**.
- **Wave 2 (Tonight → Dec 12)**:
  - Run local Gate G3 benchmark (`S38` whole-DB retrieval over `476k COCONUT 2.0 + 98k ChEBI/LMSD` on Fold-0 `V66AG` misses) & Gate G4 (`ISDB-NP` neg-mode) while retraining `S38-v2` (+60–80k clean non-synthetic open spectra) in the background on our RTX 4080.
  - Ship **L3**, **L4**, **L5** one-by-one ONLY if each passes its strict local gate. Target: **`0.555 – 0.575`**.
- **Wave 3 (Dec 13–14)**:
  - Cross-polarity adduct reconciliation, dead-slot replacement, tautomer dedupe, optional `DreaMS` probe only if `S38-v2` disappoints and `>= 24h` remain, freeze at T-12h.
