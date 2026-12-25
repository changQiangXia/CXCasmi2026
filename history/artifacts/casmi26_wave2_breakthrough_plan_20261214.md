# CASMI26 Wave 2 Breakthrough Discovery & Execution Plan (2026-12-14)

> [!IMPORTANT]
> **Hard Deadline**: `2026-12-15 07:59 CST` (`2026-12-14 23:59 UTC`)  
> **Wave 1 Status (2/5 scoring slots)**:
> - **Sub 1 (`1A`)**: Commit **COMPLETE** (`0` err, `11.1m` Cell 43, `400` rows, `000-v66ag-proof.json` verified) -> **SUBMITTED TO SCORING (`ref 59862645`, PENDING)**.
> - **Sub 2 (`Clean2`)**: Commit **COMPLETE** (`0` err, `10.8m` Cell 43, `400` rows, `000-v66ag-proof.json` verified) -> **SUBMITTED TO SCORING (`ref 59864509`, PENDING; `3/5` slots strictly reserved untouched for Wave 2)**.
> - **Live Visible `test.parquet` Calibration Proof** (from Sub 1 live audit): `med_off = {pos_only: -2.31 ppm, dual: -1.69 ppm}`, directly confirming the Bruker `timsTOF` `-1.5..-2.3 ppm` mass offset on real test data.

---

## 1. Executive Summary

We audited Dec 7–14 public notebooks (`8` pulled & inspected at code level), Dec 12–14 public datasets (`9` file-audited & benchmarked), `283` local forum threads (including Host Clarification `#750330`, `#748524`, `#765533`, `#767364`), `kaggle-score-climb` (`Eedi` & `LLM Science Exam`), our full local model inventory, and ran an adversarial **`cdx(xhigh)` War Room** ([cdx_wave2_warroom_reply.md](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s55_wave2_discovery/cdx_wave2_warroom_reply.md)).

### Honest Negative Results (KILLED — Zero Time Wasted)
| Direction Tested | Strict 0-Leak Evidence | Verdict |
|---|---|---|
| `zjzdgrzh` CC0-1.0 `V14-56ch` & `V18-RRKM56` weights | Doubly-0-leak `ENP-48`: `0.4952` / `0.4836` vs our `V14_2seed = 0.5947` (`rho = 0.88–0.90`); blending **dropped** MRR `0.6037 -> 0.5893 (-0.0144)` | **KILLED** |
| `saiprakashnayak/casmi26-dreamsfp-d3-full` | Dec 12 upload, no README, opaque provenance (`_full` fine-tuned on holdouts) | **REJECTED** |
| `SMARTS` 1-step biotransformation (`smarts_biotransform.py`) | `0/181` C4 rescued on `CLEAN_F0` (`0/57` timsTOF) | **KILLED** |
| Expanding `BioNP-547k` cutoff `k=12 -> k=50` | Only `7/1331` (`1/288` timsTOF) C4 molecules exist in BioNP within `±5 ppm` | **KILLED** |
| Brand-new 2–3h RTX 4080 training run tonight | `cdx(xhigh)` Option D: scarce resource is validation integrity & commit slots; `DreamsFP-D2` already delivers `+0.094` `timsTOF` in `2.46s` with zero upload | **SKIPPED (Option D)** |
| `ig_drop < 0.60` relaxation | Live [build_s55_residual_0532_nb.py](file:///root/autodl-tmp/enveda-casmi-2026/scripts/build_s55_residual_0532_nb.py#L663-L665) ALREADY uses relative `b_ig[0] - b_ig[top] < 1.20`; new lanes hardened to **`ig_drop < 0.0` STRICT** | **HARDENED** |

---

## 2. Five Verified Zero-Leak Wave 2 Breakthroughs

### 1. `DreamsFP-D2` (`ahmedberatozer/casmi26-dreamsfp-d2`, MIT / CC-BY-4.0) — #1 Highest ROI
- **Compliance & Speed**: Public since `2026-10-19`, MIT / CC-BY-4.0 (explicitly allowed by Host `#750330`), full training code public, zero NIST, **absent from `0.532`**, SHA-256 verified (`262c6861...`), **0 upload time** (mount directly in `dataset_sources`), **`2.46s` total GPU runtime** on all `400` visible `test.parquet` molecules (`0` NaN).
- **Doubly-Zero-Leak `CLEAN_F0 ∩ D2-holdout` (`N=107`, `timsTOF=62`)**:
  - Solo `timsTOF`: **`dreamsfp_d2 = 0.6437`** (#1 non-ICEBERG model vs `V14_2seed = 0.6134`, `V12 = 0.5547`, `S56-v2 = 0.5297`, `S38/S39 = 0.559`).
  - Orthogonality (`median Spearman rho`): `V14_2seed = 0.433`, `V12 = 0.447`, `S56-v2 = 0.474`, `ICE = 0.483`, `GL = 0.434`, `V11 = 0.393`.
  - Equal-Family Ablation (37-slate ranking):
    | Configuration | ALL MRR (Top-1) | `timsTOF` MRR (Top-1) | C2 MRR | C3 MRR |
    |---|---:|---:|---:|---:|
    | A. Baseline 3-Fam (`Fwd2, S56, S38+S39`) | `0.6697` (`54.2%`) | `0.6674` (`51.6%`) | `0.7071` | `0.3750` |
    | **B. `D2` replaces `Bi` (`Fwd2, S56, D2`)** | **`0.7378` (`+0.0681`, `61.7%`)** | **`0.7614` (`+0.0940`, `62.9%`)** | **`0.7529`** | **`0.4792`** |
    | C. `D2+Bi` blended Fam3 (`.65D2+.35Bi`) | `0.7188` (`58.9%`) | `0.7354` (`59.7%`) | `0.7526` | `0.4167` |
    | D. 4-Fam Equal (`Fwd2, S56, D2, Bi`) | `0.7326` (`59.8%`) | `0.7475` (`59.7%`) | **`0.7600`** | `0.4792` |
    | E. 4-Fam (`Fwd2, S56, D2, V11_b25`) | `0.7291` (`62.6%`) | `0.7459` (`62.9%`) | `0.7525` | **`0.5417`** |
- **Strict 0-Leak `ENP` `BioNP-547k` UNION Retrieval (`N=235/235` unseen natural products!)**:
  - `±12 ppm` around `-1.5 ppm` (median `49`, p90 `154` cands): **`Recall@1 = 53.6%`**, **`Recall@4 = 84.7%`**, **`Recall@8 = 91.5%`**, **`Recall@12 = 94.9%`**, **`Recall@25 = 97.4%`**, **Standalone MRR@25 = `0.6753`**!
  - On `D2-holdout C3`: `S38+S39 top-12 = 2/5` -> **`UNION(Old top-12 + D2 top-8) = 5/5 (100%)`**!

### 2. `V14-D3` 2-Seed RRF (`s42 + s137`)
- [final_v14_ema.pt](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s37_v14_depth3_full_s137/final_v14_ema.pt) (`63.2 MB`, `sha256=90a8cec4...`, `0` NaN) already on disk; `v14_2seed_rrf` hits **`0.7061`** solo on `timsTOF` (`0.6343` ALL).

### 3. Authoritative Mass-Invalid Rescue (`Lane 3A`) + `neg_only` Acidic-Site Guard
- `timsTOF` true candidate median mass error = **`-1.50 ppm`** (`5–95%: [-3.42, +0.92]`). Whenever Base R1 is outside `|ppm0 + 1.5| > 7.0` and an in-band candidate exists, Base R1 is wrong **`14/14 = 100.0%`**.
- `Lane 3A` uses a complete 14-adduct table, fails closed on unknown adducts or `> 12 ppm` multi-spectrum spread, and requires `Fwd2 + S56 + D2` unanimity.
- `neg_only` Acidic-Site Bayes Guard: `acid=0` occurs in only `2.1%` of true `neg_only` mols vs `16.0%` of decoys (**8:1 Bayes factor**).

### 4. RAM-Only `V11/JN4` Verifier (`Lane 2`) + `Cell 41 8×NEON17` Read-Only Export
- `V10, V9, V7CP, V11` already sit in `_C2_E160_STATE` RAM at `0.0s` GPU cost (`V11`: `tims=0.6448, rho_v14=0.459`).
- `Lane 2` (`Fwd2 >= 0.80, S56 >= 0.60, V11 >= 0.25, ig_drop < 0.0 STRICT`) adds **`13 TP / 0 FP`** on `CLEAN_F0`.

### 5. All-5-Paradigm `lm >= 0.80` Override (`Lane 3B`, Slot 5 ONLY) + Guarded `MASS-TOP8`
- All 8 `timsTOF` `lm >= 0.80` rescues were verified genuine false library matches where **EVEN ICEBERG + GLACIER** preferred `j` (`ig_drop < 0.0`). Requiring ALL 5 families (`Fwd2 + S56 + D2 + JN4 + ig_drop < 0.0`) yields **`9 TP / 0 FP`** (`0` C1 FPs).
- Guarded `MASS-TOP8` (`hewulayu/jacquesbuis` Apache-2.0, complete adduct table, Ranks 2–8 only, KEEP1): **`+0.0022` `timsTOF`** flat across `16/16` `(center, band)` grid points.

---

## 3. Exact Live Line-664 Counterfactual Audit (Zero Double-Counting, `CLEAN_F0 1,331` / `timsTOF 288`)

| Policy (Exact Live L664 Semantics) | Swaps (`n`) | TP / FP (ALL) | TP / FP (`tims`) | ALL MRR | `timsTOF` MRR | Incremental Delta (5-Fold Murcko CV) |
|---|---:|---:|---:|---:|---:|---|
| `0. Base-25 (0.532 R1 locked)` | `0` | `0 / 0` | `0 / 0` | `0.6242` | `0.6819` | — |
| `1. EXACT LIVE Sub 1 (1A, cap10%)` | `103` | `76 / 1` (`98.7%`) | `12 / 0` (`100%`) | `0.6676` | `0.7059` | vs Base: `+0.0434` (`5/5f, P=1.000`), tims `+0.0240` |
| `2. EXACT LIVE Sub 2 (Clean2, cap14%)` | `118` | `87 / 2` (`97.8%`) | `18 / 1` (`94.7%`) | `0.6720` | `0.7157` | vs Sub 1: `+0.0044` (`5/5f, P=1.000`), tims `+0.0098` (`P=0.982`) |
| **`3. Wave 2 Slot 4 SafePlus (cap18%, pre-D2)`** | `148` | **`104 / 2` (+17/0)** | **`22 / 1`** | **`0.6796`** | **`0.7232`** | **vs Sub 2: `+0.0076` (`P=1.000`), tims `+0.0075` (`P=0.984`)** (`L3A: 15/0`, `L2: 13/0`) |
| **`4. Wave 2 Slot 5 Ceiling+MT8 (cap20%, pre-D2)`** | `158` | **`113 / 2` (+26/0)** | **`27 / 1` (`96.4%`)** | **`0.6844`** | **`0.7330`** | **vs Sub 2: `+0.0124` (`5/5f, P=1.000`), tims `+0.0172` (`P=1.000`)** (`+L3B: 9/0`) |

---

## 4. Wave 2 Decision Tree (3/5 Remaining Scoring Slots Strictly Untouched!)

```mermaid
flowchart TD
    W1["Wave 1 Live LB: Sub 1 (1A) & Sub 2 (Clean2)"] --> CHK{"Compare Δ21 = Sub2 - Sub1"}
    CHK -- "Δ2 >= +0.003 & Δ21 >= +0.002 (Branch 1)" --> B1["Slot 3: D2+V14-2s on Sub2 brake (cap 14%)<br/>Slot 4: +L3A Mass + L2 V11(ig_drop<0) + NEON17 (cap 16%)<br/>Slot 5: +D2 BioNP UNION + L3B All-5 + MT8 (cap 18%)"]
    CHK -- "Δ21 <= 0 OR Scores Not Yet In (Branch 2)" --> B2["Slot 3: D2+V14-2s on Sub1 brake (cap 10%)<br/>Slot 4: +L3A Mass + strict ig_drop<0 consensus (cap 12%)<br/>Slot 5: +D2 BioNP UNION + Guarded MT8 (no C1 override)"]
    CHK -- "Sub1 >> Sub2 & Δ1 > 0 (Branch 3)" --> B3["Slot 3: D2+V14-2s on Sub1 brake (cap 10%)<br/>Slot 4: +L3A Mass ONLY (cap 10%)<br/>Slot 5: +D2 BioNP UNION + Guarded MT8 (cap 10%)"]
```

- **Prototype Verified**: [wave2_d2_engine.py](file:///root/autodl-tmp/enveda-casmi-2026/experiments/s55_wave2_discovery/wave2_proto/wave2_d2_engine.py) passed 100% unit, boundary, fail-closed chaos, SHA-256, and visible `test.parquet` GPU smoke tests (`400/400 mols, 0 NaN, 2.46s`).
- **Private-LB 2-Submission Hedge**: Public LB is only `31%` (`~124` mols); pick one conservative high-precision winner (`Sub 1 / Slot 3 / Slot 4`) + one high-ceiling pure-MS2 hedge (`Slot 5`) to hedge Class 2/3 shakeup on the `69%` private test set.
