# Deep Forensic War-Room: Excavating the `0.531` Ceiling & Planning a `0.531 → 0.56+` Breakthrough

**CRITICAL INSTRUCTION**: DO NOT CALL ANY SHELL/FILE TOOLS. All verified evidence, unpacked code excerpts, dataset manifests, live Kaggle commit logs, and local Fold-0 P0 audit numbers are embedded below. Give a ruthless, quantitative, adversarial senior-Grandmaster critique and ranked execution blueprint.

---

## 0. Current Situation & Constraints
- **Competition**: `enveda-CASMI26-molecule-id-mass-spectra` (metric: **MRR@25** on hidden Enveda natural-product-heavy test set; deadline **2026-12-14 23:59 UTC**, ~65 hours left; daily submission quota: 4/5 remaining today).
- **Our Stuck Score**: **4 consecutive `0.531` submissions** (`S34b`, `S35a`, `S35b`, `S37a`) on top of `sanpier 0.531`, while live LB is **`#1 = 0.591`, `#2/#3 = 0.578`, `#4 = 0.575`, `#10 = 0.558`, `#20 = 0.549`**.
- **Hardware & Budgets**:
  - Local: 1× RTX 4080 (32 GB, IDLE), 503 GB RAM, ~50 GB free disk.
  - Kaggle inference rerun: 1× T4 / P100, **hard 9h wall-clock limit** (`sanpier 0.531` takes ~47 min on visible 12-mol commit smoke; we must keep hidden-rerun runtime safely under ~8.5h).
- **Strict Compliance (Verified from `discussions.db` `#750330, #748882, #756893, #748270, #743774, #745148, #745228, #745841`)**:
  - **ZERO NIST** (no NIST14/17/20/23 or NIST-derived weights; no METLIN/mzCloud/Wiley/DrugBank/HMDB).
  - **Explicitly Host-Approved Public Sources**: newer `GNPS / MassBank / MoNA / MSnLib` (`#745228`), `Enveda-180` Zenodo (`#745148`), `ChEBI / LIPID MAPS` (`#745841`), `ISDB-NP / CFM-ID 4` (`#743774`), `DreaMS ssl_model.ckpt`, `ICEBERG/GLACIER` (MassSpecGym MIT), `jnliang` CC0-1.0 scorers.
  - **Zero unverified private weights** (`heliosli`, `abhishek6545` forbidden).

---

## 1. The 6 Deep Forensic Bombshells We Just Unpacked from `sanpier 0.531` (ALL 43 Cells + `FROZEN_0465` + Live `S37a` Logs + Open Datasets)

### Bombshell #1: `ishankarnick`'s Live Hidden-LB Probe Explains BOTH Our 4× `0.531` Freeze AND Why Our Local P0 Ruler Lied About `weak`!
Unpacking `cell_38.py` (`_weak_group`) and `cell_39.py` (`STRAT`) in `sanpier 0.531` revealed this exact comment from live hidden-LB probes:
> *"The virtual tier's `restpos` stratum (`weak`): no `train.parquet` library match >= 0.825, the external library left Rank-1 alone, and **positive spectra only (`pos_only`)**. `ishankarnick`'s board probes: **in `weak` lists, the answer is at Rank 1 or missing (Ranks 2–25 hold ONLY `~0.001` of the score)**, while **everywhere else (`non-weak` = `neg_only` + `dual` + `lib_hit`), Rank 2 holds about a tenth (`~0.050`) of the score!**"*

Compare that to our **local Fold-0 P0 ruler (`1,321` mols)**:
| Stratum | Local P0 `n` | Local P0 `R1` | Local P0 `R2..25` frac (`MRR_mass`) | Local P0 `MISS(>25)` | **Real Hidden LB (`ishankarnick` live probe)** |
|---|---:|---:|---:|---:|---|
| `weak` (`pos_only`, `lib_max<0.825`, no extlib R1) | 487 | 0.3963 | **0.2977 (`MRR_mass=0.0975`!!)** | 0.3060 | **Ranks 2–25 hold ONLY `~0.001`! True answer is R1 or COMPLETELY MISSING from Top-25!** |
| `non-weak` (`neg_only` + `dual` + `lib_hit`) | 834 | 0.6235 | 0.2134 (`MRR_mass=0.0742`) | 0.1631 | **Rank 2 ALONE holds ~10% (`~0.050`!) of LB score!** |

**Implication A (Why `S34b/S35a/S35b/S37a` ALL scored `0.531`)**:
- `STRAT` (Cell 39) wipes `weak` back to `submission_pre_overlay.csv` (pre-Cell 37 `e160`), erasing all of `V12/V14/ICE/GL/FC/AN2` on `weak`.
- On `non-weak`, `S37a` (`S5_LOCKED`) ONLY fired on `ICE-blind` lists with ALL 6 correlated Paradigm-1 GNNs (`v1, v10, v9, v11, v12, v14`, Spearman `0.78–0.92`) agreeing unanimously — firing on only `2/400` (`0.5%`) visible test molecules!

**Implication B (URGENT DANGER WE JUST CAUGHT IN OUR STAGED `S38a`/`S38b`!)**:
- Our staged `S38a` (`wb=0.85/0.70, cap=25/400`) got `+0.0335` on P0 (`0.6242 → 0.6578`), BUT **more than half of its P0 gain came from `weak` (`0.5191 → 0.5641`, `+0.045`!)** where P0 has `0.0975` R2..25 mass, whereas the **real hidden LB `weak` has ONLY `~0.001` R2..25 mass**!!
- If `S38a` swaps Rank-1 inside `weak` on the hidden LB using ONLY the existing Top-25 list, its upside in `weak` is capped at `~0.001` while EVERY false swap of a true Rank-1 costs `-1/N`!
- Conversely, on **`non-weak`** (`neg_only` + `dual` + `lib_hit`), `S38a` gave **`neg: 0.6159 → 0.6399` (`+0.024`)**, `S38b` gave **`neg: 0.6159 → 0.6559` (`+0.040`)**, and `non-weak` DOES have massive Rank-2 answer density (`~0.050` LB mass)!

---

### Bombshell #2: `sanpier 0.531` Is Missing **`500,000+` Host-Approved, Zero-NIST, CC0/CC-BY Experimental MS/MS Spectra** — AND `cell_18` ALREADY Has `Source C (extlib2)` Coded In, Disabled!
We inspected `kernel-metadata.json` (all 24 mounted datasets) and `cell_18_decoded.py` (`_apex_extlib_overlay`):
- **What `sanpier 0.531` ACTUALLY mounts**:
  1. `taeyangg4/casmi26-extlib-gnps-full` (`198,464` rows after 117 NIST drops) — **~99% synthetic `MULTIPLEX-SYNTHESIS-LIBRARY`! ZERO `MSnLib`, ZERO `GNPS-ION-MOBILITY-LIBRARY`, ZERO `GNPS-NIH-NATURALPRODUCTSLIBRARY`!**
  2. `samartalwar/casmi-2026-spectral-library-massbankharmonized` (`124,160` rows) — **AND `cell_18` L311 hardcodes `adduct = '[M+H]+' if mode == 1 else '[M-H]-'`**, throwing away all non-`[M+H]+`/`[M-H]-` adducts, while `EXTLIB_CROSS_ADDUCT = False`!
  3. `cell_18` L329–374 ALREADY HAS `# Source C: nakhun casmi26-extlib2 (GNPS2 + MassBank + MSnLib)`, **BUT `ENABLE_EXTLIB2 = False` AND NO `MSnLib` dataset is mounted!**
- **What is 100% PUBLIC ON KAGGLE TODAY (Zero-NIST, CC0/CC-BY, Host-Approved `#745228/#745148`), COMPLETELY ABSENT from `sanpier 0.531`**:
  1. **`aryanawasthiteykik/casmi26-gnps-community-cc0`** (`425 MB`, CC0, NIST14 explicitly dropped): **`506,939` spectra / `59,039` unique structures**, containing:
     - **`MSNLIB-POSITIVE` (`208,346`) + `MSNLIB-NEGATIVE` (`148,853`) = `357,199` MSnLib spectra** (massive modern natural-product / bioactive Orbitrap/Q-TOF library, including NIH-NP & TargetMol NP!)
     - **`GNPS-ION-MOBILITY-LIBRARY` (`20,714` timsTOF/IMS spectra — same instrument family as Enveda!)**
     - **`BERKELEY-LAB` (`24,349`), `MCE-DRUG` (`20,684`), `GNPS-REFRAME-DRUG-CCS-LIBRARY` (`7,219`), `GNPS-NIH-NATURALPRODUCTSLIBRARY_ROUND2_POSITIVE` (`6,940`), `BILELIB19` (`4,820`)**
     - Full 10-adduct coverage: `[M+H]+` (282k), `[M-H]-` (112k), `[M+CH2O2-H]-` (37k), `[M+Na]+` (22k), `[M+Cl]-` (16k), `[M-H2O+H]+` (13k), etc.!
  2. **`sergiomalv/casmi-open-msms-spectra`** (`217 MB`, `421,671` spectra / `60,517` structs, verified zero-NIST per-licence audit): adds **`18,544` `multims2:NEXUS` (CC0-1.0)** + `58,948` clean MassBank + `344,179` GNPS/MSnLib!
  3. **`develuse/casmi26-own-extclean-primary`** (`88.4 MB`, strictly NIST-free `MassBank 2026.11` + `MULTIPLEX 1–6`).
  4. **`aryanawasthiteykik/casmi26-e180-not-in-train`** (`50.8 MB`, host-approved `#745148`): **`14,471` Enveda-180 Zenodo timsTOF spectra / `3,719` structures NOT in `train.parquet`**!
  5. **`yehudaitkin/casmi-zenodo-top128-novel-spectra`** (`5.5 MB`, CC BY 4.0): **`11,561` novel GNPS + MassSpecGym spectra / `3,782` structures NOT in `train.parquet`**!
  6. **`arsen123/casmi26-fraghub-novel-refs`** (`48.1 MB`, FragHub novel refs — needs zero-NIST provenance check before any use).
- **Double Impact**:
  - **Direct Class-2 → Class-1 Promotion (especially inside `weak`!)**: Every experimental hit (`cos >= 0.80, matched_peaks >= 4, |Δm| <= 10 ppm`) rescues a molecule whose true structure was MISSING from Top-25 straight to **Rank 1 (`MRR = 1.000`)** — zero ML overfitting risk!
  - **Upstream Analog Expansion**: `cell_32` (`analog_core.py`) currently searches ONLY `train.parquet` (minus `enveda-180`), completely ignoring all `500k+` external experimental spectra as mass-shifted analog parents!
  - **Training Data for `S38-SpecBiEnc-v2`**: `S38-SpecBiEnc-NP4` was trained ONLY on `train.parquet` (`274k` keys, `12k` NPs); adding `~60k` clean `MSnLib + GNPS-CC0 + MassBank + MultiMS2` spectra (many of them NPs & bioactives!) could massively boost `S38`'s generalization to unseen NPs!

---

### Bombshell #3: `E180X` Tier-A Synthetic Resurrection & `UNIQ 1.1` Collision Bug in Cell 41!
- In `sanpier 0.531`:
  - **Cell 22 (`UNIQ 1.1`)** prevents duplicate Rank-1 structures across different test molecules.
  - **Cell 25 (`E180X`)** builds `tier_a = enveda180_ik14 - natural_products_ik14` (`182,895` synthetic non-NP structures!) and **sinks every Tier-A structure to the bottom of Ranks 1–25** (on the 12 active visible test molecules, `E180X` changed Rank-1 on **10 of 12** molecules!!).
  - **CRITICAL BUG**: Cell 41 (`S37a` AND our staged `S38a`/`S38b`!) runs **AFTER Cell 25 (`E180X`) and Cell 22 (`UNIQ`)**, scoring ALL 25 rows in `submission.csv` — including the sunken Tier-A synthetics sitting at Ranks 15–25! Without an explicit `E180X Tier-A` veto + `UNIQ` collision check, Cell 41 can **resurrect a sunken synthetic `enveda-180` molecule back to Rank-1** (and remember, `S38-SpecBiEnc` WAS trained on `enveda-180` spectra too, so synthetics can score high!!)!

---

### Bombshell #4: Missing Biological Candidate Pools & `S38-SpecBiEnc-NP4` Whole-Database Retrieval for `weak` Recall Ceiling!
- Why are the missed `weak` (`pos_only`) answers NOT in Ranks 2–25 at all?!
  - Inside `FROZEN_0465` (`Engine 1` + `Engine 2` + `PubChem`), Top-25 candidates are retrieved primarily by **old `fpnet_full1` / `v4b` LightGBM** (trained predominantly on synthetic `enveda-180` with 4-adduct `UNK=0` bugs) over `COCONUT` + `PubChem`.
  - Meanwhile, **WE ALREADY HAVE ON DISK**:
    1. Full-train `S38-SpecBiEnc-NP4` (`w384/6L + w512/8L`, `fold=-1`, NP 4× oversampled, all 10 test adducts, 0 UNK, verified `0.916` bridge Spearman vs Fold-0, **`0.4264` MRR@1 on NPs against `436,511` COCONUT decoys — and `0.4745` on `enveda-np-examples` — purely from whole-DB dot product!!**).
    2. Public CC0/host-approved structure databases we can mount/index:
       - **`coltondowning/natural-product-structure-library-full`** (`168 MB`, CC0): **`476,956` desalted COCONUT 2.0 NP structures** with precomputed `morgan_2048_r2.npy`!
       - **`sergiomalv/casmi-chebi-lmsd-structures`** (`106 MB`, host-approved `#745841`): **`98,433` NEW biological structures (`77,997` ChEBI + `20,436` LIPID MAPS LMSD) NOT IN COCONUT**!
       - **`hemantkumarbk/isdb-np-insilico-msms-library`** (CC BY 4.0, host-approved `#743774`): **`298,084` CFM-ID 4 predicted MS/MS spectra (`[M+H]+` AND `[M-H]-`!!) for `148,935` LOTUS NPs**!
  - **Key Question**:
    * If `weak` Ranks 2–25 hold only `~0.001` of the LB score, then **replacing weak Ranks 2–25 (or Ranks 2–10) with whole-DB `S38-SpecBiEnc-NP4` retrieval over `476k COCONUT 2.0 + 98k ChEBI/LMSD` (exact-mass `±10 ppm` matched, filtered for non-Tier-A & non-duplicate)** has **NEAR-ZERO DOWNSIDE** (because old Ranks 2–25 were worth `~0.001`!) and **HIGH ASYMMETRIC UPSIDE** (injecting the missing true NP at Rank 2–5, or even Rank 1 when verified by `V12/V14/ICE/GL/ISDB-NP`!!)!

---

### Bombshell #5: Negative Mode (`[M-H]-` / `[M+CH2O2-H]-` / `[M+Cl]-`) Has ZERO Physical Forward Model in `sanpier 0.531`!
- In `sanpier 0.531`, **`ICEBERG` and `GLACIER` are strictly positive-mode** (and `GLACIER` is `[M+H]+`-only!).
- That means ALL `neg_only` molecules (~30% of test!) have ZERO forward-spectrum physical matcher — ONLY Paradigm-1 GNNs (`v1/v9/v10/v11/v12/v14`)!
- We now have **TWO completely independent, non-GNN negative-mode signals** ready or public:
  1. **`S38-SpecBiEnc-NP4` (Paradigm-2 Inverse Bi-Encoder)**: ALREADY trained & staged (`155.7 MB`); on Fold-0 `neg_all`, achieves `0.589–0.603` MRR@1 and on P0 `neg`, boosts **`0.6159 → 0.6399` (`+0.024`)** (`S38b`: `0.6559`, `+0.040`)!
  2. **`ISDB-NP` (`hemantkumarbk/isdb-np-insilico-msms-library`, CFM-ID 4 `[M-H]-` spectra for `148,935` LOTUS NPs)**: True physics/fragmentation forward-model spectra in **Negative Mode** (`[M-H]-`)! (Also covers `[M+H]+`!)

---

### Bombshell #6: `VT` (Cell 34) Uses Broken `v2 + x1full + v80` (4-Adduct `UNK=0` Bug) & `STRAT` (Cell 39) Throws Away `V12/V14/ICE/GL` on `weak`
- On visible test commit (`kernel.log`), Cell 34 `VT` changed Rank-1 on `5/12` molecules using `v2 + x1full + v80` (all broken on 6/10 adducts).
- And notice: `sanpier 0.531` mounts `sanpier/casmi-spectrum-model-v1`, `v2`, `x1full`, `v7`, `v9`, `v10`, `v11`, `v12`, `v14`, `ICE`, `GL` — **ALL of them** except `v12/v14` were already in `0.531`, and our `S38-SpecBiEnc-NP4` is the **FIRST genuinely orthogonal Paradigm-2 neural scorer** (`Spearman = 0.37–0.41` vs all GNNs).

---

## 2. Specific Questions for `cdx(max)` — Please Be Brutally Honest & Quantitative

1. **Decompose the `0.531 → 0.591` (`+0.060`) Gap**:
   Given ALL 6 bombshells above, estimate where the `#1 = 0.591` and `#10 = 0.558` teams are getting their `+0.027` to `+0.060` over `sanpier 0.531`! Specifically quantify expected LB gain ranges for each lever:
   - **Lever 1: Multi-Source Zero-NIST Experimental Spectral Library Overlay** (`MSnLib` 357k + `GNPS-CC0/IMS/NIH-NP` 150k + `MultiMS2:NEXUS` 18.5k + `MassBank 2026.11` + `E180-not-in-train` 14.5k + `Zenodo-Top128` 11.5k) — both **direct Rank-1/2 promotion** AND **fixing `cell_18`'s hardcoded MassBank adduct bug + enabling neutral-mass/adduct-aware matching + expanding `cell_32` analog parents**!
     * *Adversarial check*: What is the FALSE-POSITIVE risk of direct spectral matching (`cos >= 0.80, K >= 4, |Δm| <= 10 ppm`) on Enveda timsTOF NPs (e.g., stereoisomers, positional isomers, in-source fragments, `E180-not-in-train` synthetic false hits!)? Should `E180-not-in-train` be INCLUDED or EXCLUDED (or NP-filtered via `natural_products.parquet`!) given `E180X`?
   - **Lever 2: Fixing & Upgrading `S38` (`S38a-v2`) with `weak` vs `non-weak` Asymmetry + `E180X` Tier-A Veto + `UNIQ 1.1` Collision Guard**:
     * Should `S38a-v2` **COMPLETELY AVOID Rank-1 swaps inside `weak`** (protecting `weak` Rank-1 per `ishankarnick`'s `~0.001` probe!) and focus **100% of Rank-1 Z-Fusion (`P0 + P1 + IG + P2[S38]`) on `non-weak` (`neg_only` + `dual` + `lib_hit` where Rank-2 holds `~0.050` mass!)**?
     * OR should `S38` inside `weak` ONLY inject **WHOLE-DB RETRIEVED NEW CANDIDATES** (Lever 3) into Ranks 2–10 (and Rank-1 only if verified by `S38 + V12 + V14 + ICE/GL`)?
   - **Lever 3: Whole-DB `S38-SpecBiEnc-NP4` Retrieval (`476k COCONUT 2.0 + 98k ChEBI/LMSD`) into `weak` Ranks 2–25 (and/or `outsiders` rescue)**:
     * Remember `weak` Ranks 2–25 currently hold ONLY `~0.001` LB mass! If we keep `weak` Rank-1 LOCKED and backfill Ranks 2–15 with `S38-SpecBiEnc-NP4` whole-DB top retrieved NPs (exact mass `±10 ppm`, NOT in `E180X Tier-A`, NOT already in Top-25, optionally rescored by `V12/V14/ICE/GL`), what is the **expected LB gain AND risk**?
     * Even more important: can we **locally validate** Lever 3 on Fold-0 `enveda-np-examples` + Fold-0 `NP` queries where `V66AG` misses Top-25?
   - **Lever 4: `ISDB-NP` CFM-ID 4 In-Silico Spectra (`298k` `[M+H]+` + `[M-H]-` for `148,935` LOTUS NPs)**:
     * How much value does CFM-ID 4 spectral cosine add in **Negative Mode (`[M-H]-`)** (where `ICEBERG/GLACIER` are blind!) vs Positive Mode? Is it worth wiring into `S38` or is it noisy/slow?
   - **Lever 5: Retraining `S38-SpecBiEnc-v2` on `train.parquet + 500k MSnLib/GNPS-CC0/MassBank/MultiMS2` + `NP4×`** (plus `DreaMS` non-Morgan backbone `S39`?):
     * With ~65 hours left until deadline, is training `S38-v2` on `+500k` extra open spectra worth 3–5 hours on our RTX 4080, OR is `DreaMS` backbone / `Lever 1 + Lever 2 + Lever 3` much higher ROI?

2. **Did We Miss ANY Other Structural Ceiling Inside `sanpier 0.531`?**
   Think like a top-3 Grandmaster:
   - What about **Formula / Precursor-Mass Error / Adduct Misassignment** (e.g., `[M+H]+` vs `[M-H2O+H]+` vs `[M+Na]+` in-source fragmentation or dual-polarity cross-adduct reconciliation)?
   - What about **De-duplicating / Tautomer / Stereoisomer / Metric-Identity Waste in Ranks 2–25** (wasting slots on equivalent or near-duplicate structures, or `E180X Tier-A` clogging Ranks 2–25)?
   - What about **`enveda-180` vs `natural_products` in `E180X`** — wait: `natural_products.parquet` only has `153,964` LOTUS/NPAtlas keys (`cell_25` uses `pool_meta + natural_products = 483,364`), is `E180X` already optimal or leaking?
   - What about **`STRAT` (Cell 39) vs `weak` definition** — does adding Lever 1 (500k extlib) AUTOMATICALLY move newly matched `weak` molecules OUT of `weak` (and protect them from `STRAT` rollback!) ONLY IF Lever 1 runs inside `cell_18` BEFORE `submission_pre_uniq.csv` / `_weak_group`?! (**YES!! CHECK ORDER OF OPERATIONS!!**)

3. **Concrete 60-Hour Battle Plan (Submission Slots & Priority Order)**:
   We have **~4 submissions today (Dec 11) + 5 tomorrow (Dec 12) + 5 (Dec 13) + 5 (Dec 14) = ~19 submission slots** left, and 1× RTX 4080 + Kaggle T4s.
   Propose a **strictly staged, falsifiable, high-ROI 3-wave plan**:
   - **Wave 1 (Today — Fastest High-Certainty LB Jump, `0.531 → 0.545–0.555+`)**: What exact combination goes into Submission #1 and #2 today? (Should we **HOLD** our raw `S38a` and upgrade it FIRST with Lever 1 + `E180X`/`UNIQ` guard + `weak`-lock before committing?)
   - **Wave 2 (Tonight / Tomorrow — Whole-DB Retrieval + `ISDB-NP` Neg-Mode + `S38-v2` trained on `+500k` open spectra, `→ 0.555–0.570+`)**: Exact local validation gates so we NEVER fly blind!
   - **Wave 3 (Dec 13–14 — Final Ensemble / `DreaMS` / Polish)**: What separates Top-10 from Top-5?

Be ruthless, specific, and point out every single hidden trap or order-of-operations bug!
