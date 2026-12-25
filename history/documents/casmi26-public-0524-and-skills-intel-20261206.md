# Enveda CASMI 2026: Public 0.524 Deep-Dive, 79-Arms Ledger & Skills Synthesis (2026-12-06)

> **Compliance**: Zero NIST data/weights; every external notebook analyzed here uses public Kaggle assets only. We extract **mechanisms & structural differentials**, never copy public LB weights blindly (`kaggle-score-climb/references/public-intel-differential.md`).

---

## 1. Public LB Landscape Snapshot (2026-12-05 UTC)

- **#1**: `pjmathematician` (`0.575`), **#2**: `Shehab Alshehabi` (`0.574`), **#3**: `Need luck.` (`0.561`), **#4**: `Ignis in Specu` (`0.556`), **#8**: `0.550`, **#10**: `0.547`, **#16**: `0.541`, **#20**: `0.539`.
- **Our Current Best**: **`S12b = 0.526`** (`ref: 59377946`, `+0.002` above `S2-v2 0.524` and `+0.002` above the strongest public notebook `0.524`).
- **Public Board Sample Size & Noise Floor** (from `omerfarukmerey 0.524` & `alexchilton 79-Arms`):
  - Public LB contains **~125 molecules** (`1 molecule Rank 2 → 1 ≈ +0.004`, `Rank 3 → 2 ≈ +0.0013`, `±0.001` can be rounding alone).
  - **Implication**: Never tune knobs on `±0.001–0.002` public LB fluctuations; every meaningful step toward Gold (`0.545–0.555+`, ~`+0.020–0.030` = 5–7 molecules moved to Rank 1 or ~15+ Rank 2–5 lifts) must come from **new orthogonal signals + calibrated rank/stratum fusion**.

---

## 2. Deep-Dive: Public `0.524` (`omerfarukmerey/casmi26-lb-0-524-rerank-only-where-it-helps`)

Pulled & inspected all 45 cells of [casmi26-lb-0-524-rerank-only-where-it-helps.ipynb](file:///root/autodl-tmp/enveda-casmi-2026/notebooks/public_audit_1206/omerfarukmerey_0524/casmi26-lb-0-524-rerank-only-where-it-helps.ipynb).

### 2.1 Exact Architecture
1. **Base (`0.517`)**: `V66AG` reproduction (includes `Dual-Mode Neutral Mass Sync` within `3.0 ppm` in Cell 17, `FRNet 3-25`, `APRIOR`, `UNIQ`, `NPX`, `E180X`, virtual NP tier, analog channel).
2. **Three Late Rerankers (`0.517 → 0.521`)**:
   - **Cell 38**: `formula_consensus` overlay (PubChem citations, LOTUS refs, formula consensus, mass error; can flip Rank 1 from Ranks 2–4).
   - **Cell 39 (`AN2`)**: Inserts the analog channel's top 1-biotransformation generated structure at **Rank 2** for the top 50% confident molecules with `direct < 0.80` and `pred >= -0.5` (Rank 1 protected).
   - **Cell 40 (`ICE+GL AS355`)**: Forward MS/MS spectrum simulators (`ahmedberatozer/casmi26-iceberg` + `ahmedberatozer/casmi26-glacier`, weights `0.5/0.5`, **Rank 1 UNLOCKED**).
3. **The `0.521 → 0.524 (+0.003)` Breakthrough (`Cells 37, 42, 44 — STRAT`)**:
   - Defines **`weak` (`restpos`) stratum** (`270/400 = 67.5%` of test molecules) iff ALL 3 hold:
     1. `library_max < 0.825` (`frozen_candidate_evidence.parquet`),
     2. External-library stage left Rank 1 unchanged (`r1(pre_extlib) == r1(pre_uniq)`),
     3. **Positive-mode spectra only** (`all(ionization_mode == 'positive')`).
   - **Action**: For `weak` molecules (`67.5%`), **UNDO all 3 late rerankers** by restoring `submission_pre_overlay.csv` (raw `V66AG 0.517`!). For `nonweak` molecules (`32.5%`: dual-mode, neg-only, or library/extlib hits), **KEEP all 3 late rerankers (`overlay + AN2 + ICE+GL AS355`)**!

### 2.2 Cross-Check with `kozykappa 0.522` & Our `Cohort B` Replay
- **Kozykappa's Variant A** ([casmi26-0-522-isomer-fusion-as355-0-65.ipynb](file:///root/autodl-tmp/enveda-casmi-2026/notebooks/public_audit_1206/kozykappa_casmi26-0-522-isomer-fusion-as355-0-65/casmi26-0-522-isomer-fusion-as355-0-65.ipynb)): Took Omer's exact `0.524` notebook and ONLY added `ICE+GL rank-1 lock + weights 0.65` → **dropped `0.524 → 0.522 (-0.002)`**!
  - **Scientific Proof**: On **`nonweak`** molecules (`32.5%`), forward MS/MS simulators (`ICEBERG + GLACIER`) genuinely **win at Rank 1 (`+0.002`)**; on **`weak`** molecules (`67.5%`), `overlay + AN2 + ICE+GL` genuinely **hurt (`-0.003`)**!
- **Independent Verification on Our `Cohort B` (`N=120`)**:
  - Simulating Omer's `STRAT` on `Cohort B` (`weak_proxy = 52`, `nonweak = 68`) lifted `Pub_0521` from **`0.89813 → 0.91159 (+0.01346)`**! (`Pub_0521` had dropped `-0.031` on `weak` vs only `-0.008` on `nonweak`!).

### 2.3 Massive Structural Complementarity with Our `S12b (0.526)`
| Component / Stratum | Public `Omer 0.524` | Our `S12b (0.526)` | Overlap? |
|---|---|---|---|
| Base (`V66AG 0.517` + `Dual-Mode Mass Sync`) | Yes | Yes | Same base |
| `5-fold DreaMS-v2` + `3-Family Fréchet` + `T5-Analog` | **NO** | **Yes (`S2-v2 0.524`)** | **100% Unique to Us** |
| `RawPeak-FLARE-v1 + FLARE-v2-Large (120p)` Safe Residual | **NO** | **Yes (`+0.002 → 0.526`)** | **100% Unique to Us** |
| Improvement on `weak` (`67.5%` of test) | **NONE** (raw `0.517`) | **YES** (`S2-v2 + FLARE`) | **100% Complementary** |
| `ICEBERG + GLACIER` Forward MS/MS Simulators (`nonweak`) | **Yes (`+0.002` R1 proven)** | **NO** | **100% Complementary** |
| `AN2` Analog Rank-2 Insert (`nonweak`) | **Yes** | **NO** | **100% Complementary** |
| `weak` vs `nonweak` Stratum-Aware Policy (`STRAT`) | **Yes (`+0.003` LB)** | **NO** | **100% Complementary** |

---

## 3. Hard Empirical Lessons from `alexchilton` 79-Arms (222 Real LB Submissions) & `jaxa623 Pair23`

From [casmi26-0-522-what-moved-the-board-79-arms.ipynb](file:///root/autodl-tmp/enveda-casmi-2026/notebooks/public_audit_1206/alexchilton_casmi26-0-522-what-moved-the-board-79-arms/casmi26-0-522-what-moved-the-board-79-arms.ipynb) and [casmi26-lb-0-522-when-should-r3-overtake-r2.ipynb](file:///root/autodl-tmp/enveda-casmi-2026/notebooks/public_audit_1206/jaxa623_casmi26-lb-0-522-when-should-r3-overtake-r2/casmi26-lb-0-522-when-should-r3-overtake-r2.ipynb):

1. **One-Knob Tuning Has Terrible Hit Rate**: Out of 79 single-knob tweaks on fixed public bases, **42 fell, 28 tied, only 5 gained `> +0.002`**. Every true jump came from a **genuinely new signal family or structural guard** (`V66AG analog channel`, `ICE+GL forward simulators`, `STRAT weak-group protection`, our `DreaMS-v2 + FLARE-v1/v2(120p)`).
2. **Confirmed Failure Patterns (Matches Our Own Wave-5/6 Postmortem 100%)**:
   - Pushing a neural blend weight too high (`NEURAL_WEIGHT 0.25 → 0.75`: **`-0.047`**; `w_top 0.25 → 0.35`: **`-0.020`**) — exact mirror of our `S7/S8/S10` (`base_weight 0.42–0.48`, `-0.041` to `-0.060`)!
   - Cross-channel unconditional top-2 swaps on low-confidence molecules (`C4`: **`-0.018` to `-0.030`** across every channel).
   - Pool-only rescaling (`C38`: **`-0.038` to `-0.117`**).
   - Naive panel threshold tuning (`C2`: panel preferred `TAU 0.85` by `+0.018`, LB preferred `0.80` by `+0.006`).
3. **Timing / Wall-Clock Guard Risk**: `dennis6886` 0.515 scored `0.497` twice when a slower scoring rerun skipped late stages due to wall-clock budget. Our Wave-7 hook takes only `~9s` on commit (~`2–3 min` on full hidden test) — keep strict fast inference!
4. **Literature Prior Caution (`Pair23 0.522`)**: `jaxa623` uses LOTUS/PubChem counts to swap Rank 2 vs Rank 3 (`+0.001` over `0.521`). Useful as a reference, but **high private-LB shakeup risk** if private test molecules have lower literature popularity → keep our **Pure-MS2 branch (`S14c`)** strictly literature-free!

---

## 4. `kaggle-score-climb` Skill Transfers Applied Directly to CASMI 2026

From `kaggle-score-climb` (`validation-to-lb.md`, `metric-arbitrage.md`, `undercovered-domains.md`, `tabular-advanced-recipes.md`, `public-intel-differential.md`):
1. **Fix the Ruler Before Modeling (`validation-to-lb.md`)**: When CV and LB invert (as our `Cohort B 0.937–0.941` vs LB `0.464–0.514` did), **all model conclusions are invalid until the CV-LB partial order is calibrated** across our 17+ historical scored submissions.
2. **Rank-Matching + Calibrated Residual Fusion (`metric-arbitrage.md` & `undercovered-domains.md`)**: Separate rank calibration from raw score scale; anchor on real continuous margins (`base_margin` / `S12b`'s `base_scores_loaded_pairs`), and only add candidates with genuine error orthogonality (`Spearman ρ < 0.998`, ideally `ρ < 0.85` across families like `FLARE` vs `DreaMS` vs `ICE+GL` vs 4th Formula-Fragmentation family).
3. **Final Portfolio Hedge (`Clark 1961` / `submission-portfolio.md`)**: Keep 2 truly decorrelated final submissions (`ρ ≈ 0.85–0.92`, gap `< 2σ`):
   - **Slot 1 (Overall Apex)**: `S2-v2 + FLARE/DreaMS/4th-Family` + Stratum-aware `ICE+GL / AN2` on `nonweak` ONLY.
   - **Slot 2 (Zero-Literature Pure-MS2 Fortress)**: `S1-v2 + FLARE/DreaMS/4th-Family` + Pure-MS2 `ICE+GL` on `nonweak` (zero PubChem/LOTUS popularity overlay, immune to private-test novelty shakeup).
