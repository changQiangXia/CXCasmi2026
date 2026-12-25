# Round-2 Cautious Red-Team Audit: Self-Correcting Our Round-1 Over-Extrapolations & Auditing Every Real Root Cause of `0.531 → 0.58+`

**CRITICAL INSTRUCTION**: DO NOT CALL ANY SHELL/FILE TOOLS. The user explicitly instructed: *"Dig one more round with `cdx`, but don't go overboard. Be cautious and rigorous about EVERY SINGLE cause."*
We just fact-checked our Round-1 claims against `train.parquet`, `discussions.db`, `cell_00.md`, `cell_01.md`, `cell_02.py`, `cell_22_decoded.py`, `cell_34_decoded.py`, and `src/s38_multiparadigm_adjudicator.py` — and **caught 4 major Round-1 over-extrapolations**!

Audit EVERY cause below with cold, skeptical rigor. Do NOT inflate LB estimates. Distinguish **verified facts**, **unmeasured unknowns that require a quick local check**, and **false leads we should kill immediately**.

---

## 1. Four Round-1 Over-Extrapolations We Just Caught & Corrected

### Correction A: `train.parquet` ALREADY Contains `MSnLib` (`pluskal_ms2`), `GNPS`, `MassBank`, `MoNA`, `RIKEN`!
Exact verified breakdown of `input/train.parquet` (`2,539,608` spectra, `275,810` unique InChIKey-14):
| `ingest_lib` | Spectra | Unique `ik14` | Notes |
|---|---:|---:|---|
| `enveda-180` | 1,153,785 | 182,941 | Synthetic library (Enveda) |
| **`pluskal_ms2`** | **527,581** | **46,821** | **THIS IS MSnLib (Pluskal lab)! ALREADY IN TRAIN!** |
| `riken` | 347,171 | 15,892 | |
| **`gnps`** | **220,849** | **45,750** | **ALREADY IN TRAIN!** |
| **`massbank`** | **101,727** | **9,180** | **ALREADY IN TRAIN!** |
| `mona` | 92,416 | 11,681 | |
| `spectraverse` | 50,933 | 9,631 | |
| `msdial` | 40,765 | 9,127 | |
| `drug_plus` | 2,545 | 2,539 | |
| `enveda-np-examples` | 1,184 | 250 | |
| `masaryk` | 652 | 416 | |

**Impact on Round-1 Lever 1 (`+0.012–+0.028` was OVERSTATED!)**:
- Engine 1 (`fcell_36`) builds its internal spectral cache directly from `train.parquet` (`build_spec_cache('train.parquet')`), so **`sanpier 0.531` ALREADY searches `pluskal_ms2` (527k MSnLib) + `gnps` (220k) + `massbank` (101k) + `mona` (92k) + `riken` (347k)**!
- Compare `yehudaitkin/casmi-zenodo-top128-novel-spectra/novel.audit.json`: out of `~440k` Zenodo GNPS+MSG spectra, **`302,409` were ALREADY in `train.parquet`**, leaving only `11,561` truly novel spectra (`3,782` keys).
- Therefore, the **truly non-train incremental coverage** of `gnps-community-cc0` (`59k` structs), `casmi-open-msms-spectra` (`MultiMS2:NEXUS` `2,521` structs + clean MassBank), `develuse` (`MassBank 2026.11` + `MULTIPLEX 1–6`), and `zenodo-top128-novel` (`3,782` keys) is **much smaller than 500k** (unmeasured until we actually subtract `train.parquet`!).
- ALSO: `cell_02.py` explicitly noted `ENABLE_EXTLIB2 = False` and `EXTLIB_CROSS_ADDUCT = False` were left as ablation gates on `taeyangg4/samartalwar` — AND note `samartalwar` MassBank STILL had the L311 hardcoded `[M+H]+`/`[M-H]-` bug, and `MultiMS2:NEXUS` + `GNPS-IMS` + `MassBank 2026.11` + `Zenodo-novel` are still genuinely new (plus `pluskal_ms2` in `train.parquet` may have missed newer 2025 MSnLib partitions or specific adducts — must be measured, not guessed!).

### Correction B: `e180-not-in-train` Is NOT a Hidden-Test Overlap Lottery!
- `aryanawasthiteykik/casmi26-e180-not-in-train/report.json` (`14,471` spectra / `3,719` structs) is dominated by **weird non-standard adducts/in-source fragments (`[M-NH3+H]+`, `[M-H4O2+H]+`, `[M-CH3OH+H]+`, `[M-H2+H]+`, `[M+O+H]+`) of the synthetic `enveda-180` library**!
- `Kydyrbek (#761171)` confirmed `enveda-180` is a synthetic library while hidden test is biological extracts. So Round-1's "+0.035 E180 lottery" theory should be **KILLED**!

### Correction C: Public LB Granularity (`N_pub ≈ 120` mols, `1 mol = ~0.0083`) + Class Shares (`~16% C1 / 45% C2 / 39% C3`)!
- `sanpier`'s `cell_00.md` explicitly states: **"`+0.004` (`0.527 → 0.531`) = about half a public molecule, net."**
  - That means **Public LB ≈ 120 molecules** (30% of ~400 total hidden molecules, Private LB ≈ 280 molecules)!
  - **1 full Rank-1 molecule on Public LB = `~0.0083`**, **1 Rank-2 → Rank-1 swap = `~0.0042`**.
  - **CRITICAL CONSEQUENCE FOR OUR 4× `0.531` SUBMISSIONS**:
    * `S34b/S35a/S35b` mostly touched Ranks 2–25 (where moving 1 molecule from Rank 3 to Rank 2 is only `+0.0014` on Public LB!).
    * `S37a` (`S5_LOCKED`, `cap=15/400`) overlapped heavily with `sanpier 0.531`'s own `cap=15/400` ICE-blind swap, changing only ~1–2 molecules across 400 (~0.3–0.6 molecules on 120 Public LB → invisible inside 3-decimal rounding!).
  - **CRITICAL CONSEQUENCE FOR PRIVATE LB OVERFIT RISK**:
    * Many public `0.500 → 0.531` micro-knobs (`STRAT`, `NB12`, `cap=15`, `VT strat='notrestpos'`) were tuned against **only ~120 public LB molecules**!
    * **Wait**: That ALSO means we must be careful NOT to over-trust a single `ishankarnick` probe on ~120 public molecules blindly without checking how `STRAT` works AND how private LB (~280 molecules) might differ!

### Correction D: `FROZEN_0465` Engine 2 Already Uses Some `ChEBI / LIPID MAPS (BIO)` + Compliance Verified
- Compliance verified from `discussions.db`:
  - `CFM-ID 4` / `ISDB-NP`: **explicitly approved by host David Healey (`#743774`, `#741912`)**!
  - `GNPS-NIST14-MATCHES`: even that is allowed (`#745832`, Marie Killian), and `gnps-community-cc0` / `develuse` drop NIST14 and CC BY-NC anyway.
- `FROZEN_0465` Engine 2 already includes a `BIO` (ChEBI/LMSD) pool inside `dmitriigluzdov/casmi26-attributed-v4g-reproduction-assets`, though **Engine 1 (`v4n`) + PubChem channel + neural scoring** still rely on old `fpnet_full1` / `v4b` models trained mostly on synthetic `enveda-180`!

---

## 2. Now Let's Cautiously Re-Audit EVERY Remaining Hypothesis for the Real `0.531 → 0.578 / 0.591` Gap (~6–7 Molecules on Public LB, ~20–25 Molecules on Full 400 Hidden Test!)

Think calmly and quantitatively! `+0.047` (`0.531 → 0.578`) is **only ~5.7 net Rank-1 molecules on the ~120-mol Public LB** (or **~19 net Rank-1 molecules out of ~400 total hidden molecules**)!
Let's carefully examine **EACH** of the 6 candidate mechanisms — with **zero hype, honest probabilities, and exact falsifiable local checks**:

### Cause 1: Rank-1 Locking & Correlated-GNN Bottleneck on `non-weak` (`ICE-blind` AND `ICE-covered`!)
Look closely at what `sanpier 0.531` ACTUALLY leaves on the table in **Top-25 Ranking (`Class 2` where the answer IS already in Top-25)**:
1. **`ICE-blind` lists (`neg_only` + non-`[M+H]+` pos + over-budget)**:
   - `sanpier 0.531` ONLY runs 4 correlated Paradigm-1 GNNs (`v10, v9, v7cp, v11`), requires **4/4 unanimous agreement**, caps at `15/400`, allows **ONLY same-formula swaps**, and has **ZERO Paradigm-2 (`S38-SpecBiEnc-NP4`)** and **ZERO negative-mode physical forward model (`ISDB-NP` CFM-ID 4 `[M-H]-`)**!
2. **`ICE-covered` `non-weak` lists (`dual` + `non-weak pos`)**:
   - `e160` sets **`FUSE_KEEP1 = True`**, meaning **Rank-1 is 100% LOCKED** on EVERY `ICE-covered` list — even when `ICEBERG + GLACIER + V10/V12/V14 + S38-SpecBiEnc-NP4` ALL strongly agree that Rank-2 (same formula!) beats the old `V66AG` Rank-1!
   - Remember: `ishankarnick` reported that outside `weak`, **Rank-2 holds ~10% (`~0.050`) of the LB score** (`~6` public molecules / `~20` full-hidden molecules!).
3. **Our staged `S38a` bug**:
   - Currently `src/s38_multiparadigm_adjudicator.py` sets `wb_wk = 0.70` (more aggressive on `weak` than `wb_nw = 0.85` on `non-weak`!), has NO `E180X Tier-A` veto, and NO `UNIQ` check!
   - **Cautious question for `cdx(max)`**:
     * On **`non-weak`** (`neg_only` + `dual` + `non-weak pos`), how much of the real gap (`+0.010` to `+0.025`?) is sitting right here in **`R2..5 → R1` using `P0 + P1(V10/V9/V7cp/V11/V12/V14) + IG(ICE/GL) + P2(S38-SpecBiEnc-NP4) + ISDB-NP(neg)`**?
     * On **`weak` (`pos_only`, `lib_max < 0.825`)**, should we lock Rank-1 **100%**, OR allow Rank-1 swap ONLY under an ultra-high multi-paradigm unanimous consensus (`ICE + GL + S38 + V12/V14`, e.g. `cap <= 3/400`), so we don't throw away real gains if Private LB `weak` isn't as empty as Public LB's ~120-mol probe? (Be careful not to overfit to `ishankarnick`'s 120-mol public probe either!!)

### Cause 2: Candidate Recall Ceiling (`Class 2` True Answer MISSING from Top-25 — Especially in `weak`!)
- `sanpier 0.531`'s upstream candidate generation (`FROZEN_0465` Engine 1 + Engine 2 + PubChem) relies on old `fpnet_full1` / `v4b` LightGBM trained heavily on synthetic `enveda-180` + 4-adduct `UNK=0` bugs, AND only pulls `20` `outsiders` per molecule!
- **Cautious question**: Before building anything heavy, what is the **15-minute local diagnostic** we should run on Fold-0 `enveda-np-examples` (250 Enveda NPs!) + Fold-0 `NP` molecules to measure:
  1. When `V66AG` Top-25 MISSES a true NP (`not in Top-25`), how often is the true structure in `COCONUT 2.0 (476k)` + `ChEBI/LMSD (98k)`?
  2. When it IS in `COCONUT 2.0 + ChEBI/LMSD`, what is our ALREADY-TRAINED `S38-SpecBiEnc-NP4`'s **`Recall@1 / Recall@5 / Recall@25`** within `±10 ppm` precursor mass?
  3. **Crucial**: If `V66AG` misses an NP in Top-25, can `S38-SpecBiEnc-NP4` whole-DB retrieval rescue it **into Ranks 2–10 (or Rank-1 if `S38 + ICE/GL + V12/V14` verify it)** WITHOUT touching Rank-1 on confident molecules?

### Cause 3: Truly Novel External Experimental Spectra (AFTER Subtracting `train.parquet`!)
- Now that we know `train.parquet` ALREADY has `pluskal_ms2` (527k), `gnps` (220k), `massbank` (101k), `mona` (92k), `riken` (347k):
  - **Cautious question**: Is Lever 1 STILL worth doing FIRST, OR should we first run a **5-minute local overlap audit** downloading `gnps-community-cc0` / `casmi-open-msms-spectra` / `develuse-extclean` / `zenodo-top128` to count the **EXACT number of novel `ik14` structures NOT in `train.parquet` AND NOT in `taeyangg4/samartalwar`** (especially Natural Products in `natural_products.parquet` / `COCONUT`)?
  - AND check: Does `cell_18` (`apex_extlib`) fixing the hardcoded MassBank adduct bug + enabling `EXTLIB_CROSS_ADDUCT` + adding truly novel `MultiMS2:NEXUS` / `GNPS-IMS` / `MassBank 2026.11` / `Zenodo-novel` / newer `MSnLib` partitions give a realistic **`+0.004–+0.015`** (instead of our inflated Round-1 `+0.028`) — or could it even be **`+0.000–+0.005`** if overlap with `train.parquet` is 90%+?!

### Cause 4: `ISDB-NP` CFM-ID 4 (`[M-H]-` + `[M+H]+` for `148,935` LOTUS NPs — Host-Approved!)
- **Cautious question**: How accurate is CFM-ID 4 cosine similarity on real Enveda timsTOF `[M-H]-` spectra? Could CFM-ID 4 be too noisy on timsTOF NPs, OR is it genuinely orthogonal to `v10/v12/v14` and `S38` in Negative Mode? What exact 10-minute local check on `enveda-np-examples` `[M-H]-` + Fold-0 `neg_only` NPs will tell us immediately whether `ISDB-NP` is signal or noise?

### Cause 5: Virtual Derivatives (`VT` Cell 34) & `Analog` (`AN2` Cell 32) — Class 3 (`~39%` of test!) & Broken Scorers!
- Look at `sanpier 0.531`:
  - **Cell 34 (`VT`)** generates single-step virtual NP derivatives (`Class 3`!), scores them with ONLY **old broken `v2 + x1full + v80`** (all 4-adduct `UNK=0` bugs!), and runs ONLY on `notrestpos`.
  - **Cell 32 (`AN2`)** searches ONLY `train.parquet` (excluding `enveda-180`) for mass-shifted analogs.
- **Cautious question**: Given `blaise yonga (#753400)`'s negative result ("rule-based biotransformation of spectral analogs recovers few Class 3 molecules"), is touching `VT` / `Class 3` a **trap / time-sink** in our final 64 hours, OR is re-scoring existing `VT` candidates with `S38 + V12/V14` a low-risk win?

### Cause 6: What ELSE Could Explain `#1 = 0.591` / `#2–#4 = 0.575–0.578` That We HAVEN'T Thought Of Yet?
Think beyond the `sanpier 0.531` template!!
Every single team stuck at `0.525–0.535` is stacking patches on top of the **same public `FROZEN_0465` (`V66AG`) backbone**!
Could the `#1–#4` teams (`0.575–0.591`) have built something **fundamentally cleaner** than patching `V66AG` — for example:
1. **A clean whole-DB retrieval + multi-model reranking pipeline** (e.g., `DreaMS` + `MIST/Formula/FPNet` + `ICEBERG/GLACIER` + `SpecBiEnc` retrieving Top-100 directly from `PubChem + COCONUT + ChEBI + LMSD` WITHOUT `FROZEN_0465`'s synthetic-biased Top-25 bottleneck!)?
2. **Precursor-formula / neutral-mass / adduct bug fixes** (remember Bryce Hedelius `#743395` "one-electron offset in positive-mode m/z", or `V66AG`'s `MASS_CENTER = -1.5 ppm` timsTOF calibration, or `[M+H]+` vs `[M-H2O+H]+` / dual-polarity reconciliation)?
3. **Training strong models on `train.parquet + ALL clean external spectra` (e.g., `develuse`'s `556k` clean external spectra + `gnps-community-cc0` + `casmi-open-msms-spectra`), OR fine-tuning `DreaMS` (`ssl_model.ckpt`) end-to-end as a retrieval/ranking backbone**?
4. **Purely on our existing `sanpier 0.531` + `S38` + `V12/V14` stack**: what is the **HONEST, CONSERVATIVE realistic ceiling** we can reach in 64 hours WITHOUT rewriting `FROZEN_0465` from scratch (`0.545`? `0.555`? `0.565`?), vs what requires a bolder architectural jump?

---

## 3. What We Need From `cdx(max)` in Round 2

1. **Skeptical Re-Calibration Table**: Re-estimate the **honest, conservative** LB gain (after correcting for `pluskal_ms2` already in `train.parquet`, `e180-not-in-train` being synthetic weird adducts, `N_pub ≈ 120`, and `FROZEN_0465` already having some ChEBI/LMSD) for **every single lever (L1–L6 + VT/Formula/DreaMS)**.
2. **What to MEASURE FIRST Locally (in the next 60–90 minutes, BEFORE touching any Kaggle submission!)**:
   Give us the **exact 3–4 fast local diagnostic scripts** (total runtime < 45 min on our machine) that will **kill false hypotheses and prove real ones with hard numbers**, specifically:
   - Diagnostic 1: Exact novel `ik14` / NP overlap count of the open libraries vs `train.parquet` + `taeyangg4/samartalwar`.
   - Diagnostic 2: Exact `S38a-v2` (`non-weak` focus + `E180X Tier-A` veto + `ICE-covered` vs `ICE-blind` R1 swap) breakdown on Fold-0 P0 **AND** `enveda-np-examples` (250 real Enveda timsTOF NPs!).
   - Diagnostic 3: Exact `S38-SpecBiEnc-NP4` whole-DB retrieval rescue rate on Fold-0 NP molecules where `V66AG` Top-25 misses!
   - Diagnostic 4: Exact `ISDB-NP` CFM-ID 4 `[M-H]-` signal check on Fold-0 `neg_only` NPs & `enveda-np-examples`!
3. **Private LB Generalization Guardrail (`N_pub ≈ 120` vs `N_priv ≈ 280`)**:
   - Explicitly warn us which moves risk **overfitting the ~120-mol Public LB** (including over-reacting to `ishankarnick`'s `weak ~0.001` probe!), and how to choose **both** our safe Private-LB anchor submission and our bold upside submission!
4. **Revised Decision Order**: After those 4 fast local diagnostics finish, what should be the **exact go/no-go decision tree** for our next 2 submissions today?
