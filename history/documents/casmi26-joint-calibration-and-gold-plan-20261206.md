# Enveda CASMI 2026: Joint Shadow-LB Calibration Verdict & Gold-Push Decision Agenda (2026-12-06)

> **Authors**: Antigravity × Codex (Joint Audit)
> **Live Anchor**: `S12b = 0.526` (`ref: 59377946`), `S14c` Pure-MS2 submitted & PENDING (`ref: 59400907`), **2/5 daily slots remaining today**, RTX 4080 ready.
> **Supporting Artifacts**:
> - [casmi26-codex-shadow-lb-calibration-design-20261206.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-codex-shadow-lb-calibration-design-20261206.md)
> - [casmi26-public-0524-and-skills-intel-20261206.md](file:///root/autodl-tmp/enveda-casmi-2026/documents/casmi26-public-0524-and-skills-intel-20261206.md)
> - [eval_shadow_lb_calibration.py](file:///root/autodl-tmp/enveda-casmi-2026/scripts/eval_shadow_lb_calibration.py) → [shadow_lb_calibration_v1.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/shadow-lb-calibration-v1/shadow_lb_calibration_v1.json)
> - [eval_shadow_lb_calibration_v2.py](file:///root/autodl-tmp/enveda-casmi-2026/scripts/eval_shadow_lb_calibration_v2.py) → [shadow_lb_calibration_v2.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/shadow-lb-calibration-v2/shadow_lb_calibration_v2.json)

---

## 1. Honest Calibration Verdict: **CONDITIONALLY CALIBRATED (Regime-Specific 2-Gate Protocol)**

Using all **17 scored historical submissions (`0.447` → `0.526`)** + public milestones (`0.517` → `0.524`) across **4 zero-overlap real-spectrum panels (`4,120` unseen molecules)** + `NP250` missing-candidate lockbox (`Recall@25 = 0.396` on `structure_removed_from_pool`), with **ZERO fitting on LB scores**:

### 1.1 Why Naive CV & Shadow-LB v1 Inverted LB (Root Cause Proven)
1. **Missing-Candidate Mass Distortion**: All 4 local panels have `Recall@25 ≈ 100%`, whereas real CASMI26 hidden test (`MRR ≈ 0.517`, `N_public ≈ 125`) has roughly **`44% Rank-1 / 21% In-Pool R2–25 / 35% Missing from Top-25`**. Reweighting without the `35%` missing state inflated in-pool non-R1 misses by ~10× (collapsing `P_CB` ESS to `20.9`) and masked `R1_harm`.
2. **Weak 1-Family Anchor + In-Domain Optimism**: Local panels `P_HARD`, `P_2K`, `P_NP1500` are in-domain to `FLARE/DreaMS` training spectra and lack `V66AG`'s full 6-family ensemble (`FPNet + Scorer-v2 + X1Full + VT* + Analog`). Meanwhile `Cohort B` (`N=120`) had `base_score = -baseline_rank` (rank-only) and trained `S1–S4` on itself.
3. **BioPrior Over-Optimism on `NP1500`**: `S8v5 (+0.07 Bio)` gained `+0.0034` on `NP1500` (100% NPs) while losing **`-0.005` on real LB (`0.469 → 0.464`)**.

### 1.2 What Shadow-LB v2 (3-State `44/21/35` + Multi-Family Incumbent, `ESS = 484–1453`) Certifies vs Vetoes

| Local Evidence | Empirical Numbers (Shadow-LB v2) | Honest Calibration Status |
|---|---|---|
| **Bounded `KEEP1` Residual (`S12b > S13b == Base`)** | `S12b` (`LB +0.002`): `P_HARD +0.00176`, `P_2K +0.00075`, `P_NP1500 +0.00198` (`R1_harm = 0.0000`)<br>`S13b` (`LB +0.000`): `+0.00000 / +0.00006 / +0.00001` | **CALIBRATED** (sign, ordering & `0.001–0.003` scale match LB!) |
| **Hard Safety Vetoes (`S4v3`, `S9v6`, low-`bw`)** | `S4v3`: `-0.01615 / -0.00508 / -0.00297` (`R1_harm = 3.8–7.2%`)<br>`S9v6`: `-0.086` to `-0.163` (`R1_harm = 13.6–20.8%`)<br>Real-V66AG `P_CB`: `S10v6` `-0.030 (R1_harm=10.8%)`, `S7v5` `-0.008 (R1_harm=5.8%)` | **STRONGLY TRUSTED** (hard veto whenever `R1_harm > 0.01` on `P_CB` or `P_HARD`) |
| **`Omer0524 > Pub0521` (`weak` rollback)** | `P_CB`: `+0.01346`, CI95 `[+0.0030, +0.0283]`, `p_gt_0 = 0.9995` | **Trust direction** (not exact LB magnitude) |
| **Hard Traps (`Affine`, `Null`, `Missingness`)** | Affine invariant `True`; Randomized Null `-0.0015` (no leakage); Missingness `0.0000` | **PASS** |
| **`S10v6 / S7v5` positive `+0.002..+0.010` on `P_HARD/P_2K`** | In-domain FLARE/DreaMS `R1_gain` slightly exceeds `R1_harm = 0.9–2.0%` | **REJECT** (known in-domain optimism; vetoed by `R1_harm > 0.01`) |
| **`S8v5` Bio gain on `NP1500`** | `+0.0034` on `NP1500` vs `-0.005` on real LB | **HARD VETO** (never validate BioPrior on `NP1500`) |
| **Candidate-Recovery / Top100 Rescue Claims** | Local `Recall@25 ≈ 100%` (only `NP250 structure_removed` has `0.396`) | **UNIDENTIFIABLE** until a true missing-candidate benchmark is built |

### 1.3 Frozen 2-Gate Promotion Rule
- **Gate 1 (Hard Safety)**: `R1_harm <= 0.005` on **BOTH** real-V66AG `P_CB` and high-ESS `P_HARD` (`0.005–0.01` gray zone; `> 0.01` hard veto); affine invariance + randomized null + missingness honesty PASS; zero `NP1500`-only BioPrior claims.
- **Gate 2 (Multi-Domain Lift)**: Positive 3-state incremental MRR across high-ESS disjoint panels (`P_HARD`, `P_2K`, `P_NP1500`), nonnegative on both `weak` and `nonweak`.

---

## 2. Public `0.524` Intel × `S12b (0.526)` Complementarity

- **Public `0.524` (`omerfarukmerey`)** = `V66AG (0.517)` + `{formula_consensus overlay + AN2 analog rank-2 insert + ICEBERG/GLACIER AS355 (R1 unlocked)}` **ONLY on `nonweak` (`32.5%` of test)**, rolling back all `67.5% weak` (`pos_only & lib<0.825 & no extlib R1`) to raw `0.517` (`+0.003` over `0.521`; `kozykappa` locking R1 on `nonweak` dropped `0.524 → 0.522`, proving `ICE+GL` wins at R1 on `nonweak`).
- **Our `S12b (0.526)`** = `S2-v2 (0.524)` + `FLARE-v1/v2(120p)` Bounded Consensus Residual (`KEEP1`, continuous `base_scores`) — **ZERO `ICE+GL`, ZERO `AN2`, ZERO `STRAT`**.
- **Shadow-LB v2 Residual Ablation (already completed)**: `S12b (a=0.15, d=2)` sits at the Pareto frontier (`+0.00176` `P_HARD`, `+0.00075` `P_2K`, `+0.00198` `P_NP1500`); relaxing to `a=0.25`, `d=3`, or adding `DreaMS-v4` (`S12c`) traded off across panels and failed to dominate `S12b`.

---

## 3. Ranked Top-4 Decision Agenda (Ready to Lock with User)

| Priority | Action | EV / Risk | Concrete Gate & Discipline |
|---:|---|---|---|
| **1 (Immediate LB Test — 1 of 2 remaining slots)** | **`Omer / S12b` Stratum Crossover**: keep `S12b (0.526)` bit-identical on `weak (67.5%)`, apply `Omer0524` (`ICE+GL + AN2 + overlay`) on `nonweak (32.5%)` (optionally preserving `S12b` safe residual in Ranks 2–10 after verifying no interaction loss) | **Highest near-term EV (`~0.528–0.532` ceiling)**, Medium risk | Single-variable A/B vs `S12b (0.526)` control (no `disp=3`, no `3-fam`, no rescue mixed in). If `< 0.526`, kill immediately. Hold 2nd slot until result & `S14c` LB arrive. |
| **2 (RTX 4080 Tonight — Main Gold Bet)** | **Train 4th Genuinely Orthogonal Model Family: Explicit Formula-Fragmentation / Substructure-Peak Matching Ranker** (2.54M clean real spectra, Zero NIST; formula-consistent fragments, neutral losses, substructure peaks, adduct physics; NO FLARE/DreaMS/base-rank shortcuts) | **Highest multi-day Gold EV (`0.526 → 0.545–0.555+`)**, Medium compute (~36–48h) | Leave-one-panel/family-out OOF; must gain positively on all high-ESS panels (`P_HARD`, `P_2K`, `P_NP1500`) with `R1_harm <= 0.005` on `P_CB` & `P_HARD`. Preferred over Missing-Candidate Coverage Head tonight until a real absent-candidate benchmark is built. |
| **3 (Portfolio Hedge — Wait for `S14c` LB)** | **Pure-MS2 Fortress Hedge (`S14c`, `ref: 59400907`)**: zero PubChem/LOTUS popularity bias to protect against Private LB novelty shakeup | Lower near-term EV, **Lowest private-LB shakeup risk** | Wait for `S14c` LB before spending Slot #2; never blindly blend `S14c` with `Omer/S12b`; freeze best verified Pure-MS2 hash as final Slot-2 portfolio hedge. |
| **4 (Defer / Keep Offline Only)** | **Do NOT submit `S12b` residual tweaks (`max_disp=3`, `alpha=0.25`, `3-fam DreaMS-v4`) yet** | Lowest EV (`±0.0003`), Calibration risk | Already tested on Shadow-LB v2: none strictly dominated `S12b` across both `P_HARD` and `P_2K`. Save slots for true orthogonal jumps (`Omer crossover` + `4th family` + calibrated `nonweak` Rank-1). |
