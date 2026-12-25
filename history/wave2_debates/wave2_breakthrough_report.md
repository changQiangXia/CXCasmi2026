# CASMI26 Wave 2 Breakthrough Discovery & Execution Plan (2026-12-14)

> **Hard Deadline**: `2026-12-15 07:59 CST` (`2026-12-14 23:59 UTC`)  
> **Wave 1 Status (2/5 scoring slots)**:
> - **Sub 1 (`1A` — Exact Pure `0.532` + Purified `529 Self3P` R1, cap 10%)**: Commit **COMPLETE** (`0` err, `11.1m` Cell 43, `400` rows, `000-v66ag-proof.json` verified) -> **SUBMITTED TO SCORING (`ref 59862645`, PENDING)**.
> - **Sub 2 (`Clean2` — Exact Pure `0.532` + Relaxed `Self3P` R1 `tau=0.80, bm=0.50, mm=0.15, cap=14%`)**: Commit **COMPLETE** (`0` err, `10.8m` Cell 43, `400` rows, `000-v66ag-proof.json` verified) -> **SUBMITTED TO SCORING (`ref 59864509`, PENDING; `3/5` slots strictly reserved untouched for Wave 2)**.
> - **Live Visible `test.parquet` Calibration Confirmation** (from Sub 1 live audit JSON): `med_off = {pos_only: -2.31 ppm, dual: -1.69 ppm}`, confirming Bruker `timsTOF` systematic `-1.5..-2.3 ppm` mass offset on real test data.

---

## 1. Executive Summary (Zero-Leak Verified Breakthroughs + `cdx(xhigh)` Verdict)

After a comprehensive deep-dive across Dec 7–14 public notebooks (`8` pulled & code-audited), Dec 12–14 public datasets (`9` file-audited & benchmarked), `283` local forum discussions (including Host Clarification `#750330`, `@welshonionman #748524`, `@develuse #765533`, `@songhow #767364`), `kaggle-score-climb` (`Eedi` & `LLM Science Exam` retrieval-rerank case cards), our entire local model zoo (`32+` experiment directories), and an adversarial **`cdx(xhigh)` War Room** (`cdx_wave2_warroom_reply.md`), we identified **5 verified zero-leak breakthroughs** and ruthlessly **killed 5 traps/distractions**.

### A. What We KILLED (Honest Zero-Leak Negative Results)
| Candidate Idea | Empirical 0-Leak Result | Decision |
|---|---|---|
| `zjzdgrzh` CC0-1.0 `V14-56ch` & `V18-RRKM56` weights | Doubly-0-leak `ENP-48`: `0.4952` / `0.4836` (vs our `V14_2seed = 0.5947`, `rho = 0.88–0.90`); blending **hurt** `0.6037 -> 0.5893 (-0.0144)` | **KILLED** (keep only verified physics insights) |
| `saiprakashnayak/casmi26-dreamsfp-d3-full` | Dec 12 upload, no README, opaque provenance (`_full` fine-tuned on holdouts) — audit/compliance risk | **REJECTED FOR SCORING** (`cdx` unanimous) |
| `SMARTS` 1-step biotransformation on `C4` | `0/181` rescued on `CLEAN_F0` (`0/57` timsTOF) | **KILLED** |
| Expanding `BioNP-547k` cutoff `k=12 -> k=50` | Only `7/1331` (`1/288` timsTOF) C4 molecules exist in BioNP-547k within `±5 ppm` | **KILLED** |
| New 2–3h RTX 4080 model training run tonight | `cdx(xhigh)` Option D: scarce resource is validation integrity & commit slots, not idle GPU; `DreamsFP-D2` already gives `+0.094` `timsTOF` in `2.46s` with zero upload! | **SKIPPED (Option D)** |
| `ig_drop < 0.60` relaxation | Live `build_s55_residual_0532_nb.py` L664 ALREADY uses relative `b_ig[0] - b_ig[top] < 1.20`! Any new lane must require **`ig_drop < 0.0` STRICT** (ICE/GL actively favors challenger!) | **HARDENED TO `< 0.0`** |

---

## 2. Five Verified Zero-Leak Wave 2 Breakthroughs

### Breakthrough 1 (#1 Highest ROI): `DreamsFP-D2` (`ahmedberatozer/casmi26-dreamsfp-d2`, MIT / CC-BY-4.0)
- **Compliance & Integrity**: Public on Kaggle since `2026-10-19`, MIT / CC-BY-4.0 (explicitly allowed by Host Clarification `#750330`), full reproducible training code in `ahmedberatozer/casmi26-training-code`, zero NIST, **NOT used anywhere in `0.532`**, exact SHA-256 verified (`262c68612841fbb17e3025c6dc38fcd0d3ee323134200ea609841bac61d7cec6`), **ZERO upload time** (mount directly in `dataset_sources`), runs on ALL `400` visible `test.parquet` molecules in **`2.46 seconds`** (`0` NaN)!
- **Strict Doubly-Zero-Leak `CLEAN_F0 ∩ D2-holdout` (`N=107`, `timsTOF=62`: `60 np + 36 nplib + 5 twin + 4 plusk + 2 syn`)**:
  - **Solo `timsTOF MRR@25`**: **`dreamsfp_d2 = 0.6437`** (#1 non-ICEBERG model! Beats `V14_2seed = 0.6134`, `V12 = 0.5547`, `S56-v2 = 0.5297`, `S38 = 0.5592`, `S39 = 0.5593`, `V10 = 0.5345`, `V11 = 0.4787`).
  - **Orthogonality (`median Spearman rho` vs `dreamsfp_d2`)**: `V14_2seed = 0.433`, `V12 = 0.447`, `S56-v2 = 0.474`, `ICE = 0.483`, `GL = 0.434`, `V11 = 0.393`.
  - **Equal-Family Ablation (37-slate pure ranking)**:
    | Configuration | ALL MRR (Top-1) | **`timsTOF` MRR (Top-1)** | C2 MRR | C3 MRR |
    |---|---:|---:|---:|---:|
    | A. Baseline 3-Fam (`Fwd2, S56, S38+S39`) | `0.6697` (`54.2%`) | `0.6674` (`51.6%`) | `0.7071` | `0.3750` |
    | **B. `D2` replaces `Bi` (`Fwd2, S56, D2`)** | **`0.7378` (`+0.0681`, `61.7%`)** | **`0.7614` (`+0.0940`, `62.9%`)** | **`0.7529`** | **`0.4792`** |
    | C. `D2+Bi` blended Fam3 (`.65D2+.35Bi`) | `0.7188` (`58.9%`) | `0.7354` (`59.7%`) | `0.7526` | `0.4167` |
    | D. 4-Fam Equal (`Fwd2, S56, D2, Bi`) | `0.7326` (`59.8%`) | `0.7475` (`59.7%`) | **`0.7600`** | `0.4792` |
    | E. 4-Fam (`Fwd2, S56, D2, V11_b25`) | `0.7291` (`62.6%`) | `0.7459` (`62.9%`) | `0.7525` | **`0.5417`** |
- **Strict 0-Leak `ENP` `BioNP-547k` UNION Retrieval (`N=235/235` completely unseen `enveda-np-examples` against `547,478` structures!)**:
  - Window `±12 ppm` around `-1.5 ppm` calibrated mass (median `49`, p90 `154` candidates):
  - **`Recall@1 = 53.6% (126/235)`**, **`Recall@4 = 84.7% (199/235)`**, **`Recall@8 = 91.5% (215/235)`**, **`Recall@12 = 94.9% (223/235)`**, **`Recall@25 = 97.4% (229/235)`**, **Standalone BioNP-547k MRR@25 = `0.6753`**!
  - On `D2-holdout C3` (`n=5`): Old `S38+S39 top-12 = 2/5 (40%)` -> **`UNION(Old top-12 + D2 top-8) = 5/5 (100%)`**!

### Breakthrough 2: `V14-D3` 2-Seed RRF (`s42 + s137` Already Trained & Integrity-Verified!)
- `experiments/s37_v14_depth3_full_s137/final_v14_ema.pt` (`63.2 MB`, `sha256=90a8cec4001a...`, `222` tensors, `0` NaN, `med_rho vs s42 = 0.9719`).
- On `CLEAN_F0 (1,331)`: `v14_2seed_rrf` hits **`ALL = 0.6343`, `tims = 0.7061`** (highest single forward family in our entire stack!). Sub 1 & Sub 2 only carried 1-seed `V14(s42)`.

### Breakthrough 3: Authoritative Mass-Invalid Rescue (`Lane 3A`) + `neg_only` Acidic-Site Guard
- On strict `CLEAN_F0` `timsTOF (288)`: true candidate median mass error = **`-1.50 ppm`** (5–95%: `[-3.42, +0.92]`). Whenever Base R1 is outside `|ppm0 + 1.5| > 7.0` AND an in-band candidate exists, **Base R1 is wrong `14/14 = 100.0%` of the time** (often wrong-adduct / wrong-formula spectral library matches at `-65,786 ppm`, `-20.4 ppm`, `-18.9 ppm`!).
- Hardened per `cdx(xhigh)`: uses complete 14-adduct shift table, fails closed if ANY spectrum has an unknown adduct or multi-spectrum spread `> 12 ppm`, requires `|ppm0 - center| > 7.5` AND `|ppm_j - center| <= 5.0` AND unanimous `Fwd2 + S56 + D2`.
- **`neg_only` Acidic-Site Physical Bayes Factor**: True `neg_only` mols lack an acidic site (`acid=0`) only **`2.1%`** vs **`16.0%`** for decoys (**8:1 physical Bayes factor**); blocks `acid>=1 -> acid==0` swaps.

### Breakthrough 4: RAM-Only `V11/JN4` Verifier (`Lane 2`) + `Cell 41 8×NEON17` Read-Only Export
- `V10, V9, V7CP, V11` are ALREADY in `_C2_E160_STATE` RAM at **`0.0s` extra GPU cost** (`V11_cv`: `tims=0.6448, rho_v14=0.459`; `V7CP_cv`: `tims=0.6413, rho_v14=0.501`).
- Using `V11` as a verifier (`m_fwd >= 0.80, m_s56 >= 0.60, m_v11 >= 0.25, ig_drop < 0.0 STRICT`) rescues **`13 TP / 0 FP`** on `CLEAN_F0` that weak `S38+S39` had vetoed!
- Enabling the 4-line read-only `_NEON17_EXPORT` hook in Cell 41 activates `SR_R1_NEON_VETO = 1.50` (already wired at L666 of `build_s55_residual_0532_nb.py`) at `0.0s` extra GPU time.

### Breakthrough 5: All-5-Paradigm Same-Mass `lm >= 0.80` Override (`Lane 3B`, Slot 5 ONLY!) + Guarded `MASS-TOP8`
- Forensic audit of all 8 `timsTOF` `lm >= 0.80` rescues proved every single one is a genuine spectral-library false match (`LIBMATCH r=1 is_truth=False`) where **EVEN ICEBERG AND GLACIER** strongly favor `j` over `r=1` (`ig_drop < 0.0`, e.g., `ice: 0.08 -> 0.52`, `gl: 0.13 -> 0.47`).
- Requiring ALL 5 paradigms (`Fwd2 >= 1.2, S56 >= 1.2, D2 >= 0.5, JN4 >= 0.8` AND **STRICT `ig_drop < 0.0`**) yields **`9 TP / 0 FP`** (`0` C1 FPs!).
- Guarded `MASS-TOP8` (`hewulayu/jacquesbuis` Apache-2.0, complete adduct table, fail-closed, Ranks 2–8 only, strict KEEP1): **`+0.0022` `timsTOF`** flat across all `16/16` `(center, band)` grid points (`center ∈ [-1.0,-2.5], band ∈ [6,10]`).

---

## 3. Exact Zero-Double-Counting Counterfactual Table (Live Line-664 Parity on `CLEAN_F0 1,331` & `timsTOF 288`)

> **Important Rigor Audit**: We verified `build_s55_residual_0532_nb.py` L664 ALREADY uses relative `b_ig[0] - b_ig[top] < 1.20` + `MAD-z` + `t1c >= 2`. All deltas below are measured **strictly over exact live Sub 2** with ZERO double-counting — and **BEFORE** adding `DreamsFP-D2`'s `+0.094` `timsTOF` boost!

| Policy (Exact Live L664 Semantics) | Swaps (`n`) | **TP / FP (ALL)** | **TP / FP (`tims`)** | **ALL MRR** | **`timsTOF` MRR** | **Incremental Delta (5-Fold Murcko CV)** |
|---|---:|---:|---:|---:|---:|---|
| `0. Base-25 (0.532 R1 locked)` | `0` | `0 / 0` | `0 / 0` | `0.6242` | `0.6819` | — |
| `1. EXACT LIVE Sub 1 (1A, cap10%)` | `103` | `76 / 1` (`98.7%`) | **`12 / 0` (`100%`)** | `0.6676` | `0.7059` | vs Base: `+0.0434` (`5/5f, P=1.000`), tims `+0.0240` (`P=1.000`) |
| `2. EXACT LIVE Sub 2 (Clean2, cap14%)` | `118` | `87 / 2` (`97.8%`) | `18 / 1` (`94.7%`) | `0.6720` | `0.7157` | vs Sub 1: `+0.0044` (`5/5f, P=1.000`), tims `+0.0098` (`P=0.982`) |
| **`3. Wave 2 Slot 4 SafePlus (cap18%, pre-D2)`** | `148` | **`104 / 2` (+17 TP / 0 FP)** | **`22 / 1`** | **`0.6796`** | **`0.7232`** | **vs Sub 2: `+0.0076` (`P=1.000`), tims `+0.0075` (`P=0.984`)** (`L3A: 15/0`, `L2_v11: 13/0`) |
| **`4. Wave 2 Slot 5 Ceiling+MT8 (cap20%, pre-D2)`** | `158` | **`113 / 2` (+26 TP / 0 FP)** | **`27 / 1` (`96.4%`)** | **`0.6844`** | **`0.7330`** | **vs Sub 2: `+0.0124` (`5/5f, P=1.000`), tims `+0.0172` (`P=1.000`)** (`L3A: 15/0`, `L2: 13/0`, `L3B: 9/0`) |

---

## 4. Wave 2 Execution Decision Tree (Strictly Reserving 3/5 Remaining Slots!)

> **Prototype Ready & Verified**: `experiments/s55_wave2_discovery/wave2_proto/wave2_d2_engine.py` passed `100%` of unit, boundary, fail-closed chaos, SHA-256, and visible `test.parquet` GPU smoke tests (`400/400 mols, 0 NaN, 2.46s`).  
> **Zero Wave 2 quota spent yet (`3/5` untouched)** — wait for **Sub 1 (`1A`)** & **Sub 2 (`Clean2`)** live LB scores (expected ~22:00–23:30 CST) and user approval before pushing Wave 2 commits (final commit push cutoff ~`01:30 CST`).

Let `Δ1 = Sub1 - 0.532`, `Δ2 = Sub2 - 0.532`, `Δ21 = Sub2 - Sub1`:

### Branch 1: Sub 2 materially beats Sub 1 & `0.532` (`Δ2 >= +0.003` and `Δ21 >= +0.002`)
- **Slot 3 (`W2-D2-Core`)**: Exact Pure `0.532` + `2×V12 + 2×V14(s42+s137 RRF) + 2×S56-v2 + DreamsFP-D2` (replacing weak `S38+S39` in Block 3!) + `Sub 2` winning brake (`tau=0.80, bm=0.50, mm=0.15, cap=14%`) + `neg_acid_ok`. Zero `lm >= 0.80` override, zero R2–25 tampering. **Cleanest direct proof of `DreamsFP-D2` + `V14 2-seed` LB transfer!**
- **Slot 4 (`W2-D2-SafePlus`)**: Slot 3 + **`Lane 3A` Authoritative Mass-Invalid Rescue** + **`Lane 2` RAM-only `V11` verifier (`ig_drop < 0.0` STRICT)** + `Cell 41 8×NEON17` read-only safety brake (`cap=16%`). Zero same-mass `lm >= 0.80` override!
- **Slot 5 (`W2-D2-Ceiling`)**: Slot 4 + **`DreamsFP-D2` BioNP-547k UNION (`top-6` novel additions)** + **`Lane 3B` All-5-Paradigm `lm >= 0.80` override (`ig_drop < 0.0` STRICT + `D2`)** + **Guarded `MASS-TOP8` (Ranks 2–8, KEEP1)** (`cap=18%`).

### Branch 2: Sub 2 is flat/worse than Sub 1 (`Δ21 <= 0`), OR neither score visible before `01:00 CST` cutoff
- **Slot 3 (`W2-D2-Core`)**: Exact Pure `0.532` + `DreamsFP-D2` + `V14 2-seed` using **Sub 1's strict brake (`tau=0.75, bm=0.90, mm=0.15, cap=10%`)** + `neg_acid_ok`.
- **Slot 4 (`W2-D2-PhysStrict`)**: Slot 3 + **`Lane 3A` Authoritative Mass-Invalid Rescue** + strict `ig_drop < 0.0` consensus (`cap=12%`).
- **Slot 5 (`W2-D2-UnionMT8`)**: Slot 4 + **`DreamsFP-D2` BioNP-547k UNION (`top-6`)** + **Guarded `MASS-TOP8` (Ranks 2–8, KEEP1)** (NO same-mass `lm >= 0.80` overrides).

### Branch 3: Sub 1 clearly beats both Sub 2 and `0.532` (`Δ1 > 0` and `Δ21 < -0.002`)
- Keep Sub 1's purified `tau=0.75, bm=0.90, cap=10%` brake locked across all 3 Wave 2 slots:
  - **Slot 3**: `DreamsFP-D2` + `V14 2-seed` pure ranker upgrade on Sub 1 brake.
  - **Slot 4**: Slot 3 + `Lane 3A` Authoritative Mass-Invalid Rescue only.
  - **Slot 5**: Slot 4 + `DreamsFP-D2` BioNP-547k UNION + Guarded `MASS-TOP8`.

### Final 2-Submission Private-LB Selection Hedge (69% Private = ~276 mols!)
- Per `#748524` & `#767364`, Public LB is only `~124` molecules (`1` Rank-1 flip `≈ 0.004–0.008`!). Select **one conservative high-precision winner** (best of `Sub 1 / Slot 3 / Slot 4`) **AND one higher-ceiling pure-MS2 hedge** (`Slot 5 W2-D2-Ceiling`) to protect against Class 2/3 shakeup on the 69% private test set!

---

## 5. Exact Artifacts & Verification Trail
- Wave 2 prototype engine (100% unit/chaos/GPU-smoke passed): `experiments/s55_wave2_discovery/wave2_proto/wave2_d2_engine.py`
- `cdx(xhigh)` War Room prompt & full reply: `experiments/s55_wave2_discovery/cdx_wave2_warroom_prompt.md`, `experiments/s55_wave2_discovery/cdx_wave2_warroom_reply.md`
- Strict doubly-0-leak `CLEAN_F0 ∩ D2-holdout` scored parquet (`N=107, tims=62`): `experiments/s55_wave2_discovery/clean_f0_d2_holdout_scored.parquet`
- Sub 1 (`1A`) paginated API audit JSONs: `experiments/s55_wave2_discovery/sub1_audit/s55_s1a_pure0532_self3p_audit.json`
- Ready-to-upload `V14-D3 s137` (`63.2 MB`, `sha256=90a8cec4001a...`): `experiments/s37_v14_depth3_full_s137/final_v14_ema.pt` (90s fast upload + 17s CPU producer repack when user approves Wave 2!).
