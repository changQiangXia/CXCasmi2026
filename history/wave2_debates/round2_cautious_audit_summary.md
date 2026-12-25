# Round-2 Cautious Audit Summary: Self-Corrected Root Causes & 4 Local Diagnostics (D1–D4)

**Date**: 2026-12-11 | **Joint Review**: Antigravity + `cdx(max)` ([cdx_round2_cautious_audit_reply.md](file:///root/autodl-tmp/enveda-casmi-2026/experiments/forensics_0531_deep/cdx_round2_cautious_audit_reply.md))

## 1. Four Round-1 Over-Extrapolations Caught & Corrected
1. **`train.parquet` ALREADY includes `MSnLib` (`pluskal_ms2`: 527,581 spectra / 46,821 `ik14`) + `GNPS` (220,849) + `MassBank` (101,727) + `MoNA` (92,416) + `RIKEN` (347,171)**, and Engine 1 caches `train.parquet` directly. Thus external spectral libraries are a **residual** lever (`+0.000–+0.008`), not a 500k-new-spectra breakthrough.
2. **`e180-not-in-train` is NOT a hidden-test lottery** — it is synthetic `enveda-180` non-standard adducts (`[M-NH3+H]+`, `[M-H4O2+H]+`, etc.), whereas hidden test is biological extracts. **Killed.**
3. **Public LB granularity is only `~120` molecules** (`+0.004 ≈ 0.5` public mol net; `1 mol ≈ 0.0083`, `Rank-2→1 ≈ 0.0042`). Our 4× `0.531` ties happened because `S34b/S35a/S35b/S37a` moved too few Rank-1s on `~120` public mols — and public-tuned knobs carry real **Private LB (`~280` mols) overfit risk**.
4. **`ChEBI/LMSD` is partially already inside `FROZEN_0465` Engine 2 (`BIO` pool)** — the real recall gap is that Engine 1 + PubChem + neural Top-25 still use synthetic-biased `fpnet_full1`/`v4b`.

## 2. Skeptical Recalibration Table (Honest ΔLB on Public LB)
| Lever | Corrected Reality | Honest ΔLB (median; range) | Gate / Verdict |
|---|---|---:|---|
| **L3: `non-weak` Rank-1 unlock (`S38a-v2`: `weak` locked + `E180X` veto + `UNIQ`)** | Real Rank-2 pool ≈ ~6 public mols; precision (`FP/TP ≤ 0.10`) dominates | **+0.012** (`+0.008–+0.017`) | **Primary Anchor** — gated by **D2** |
| **L2: Whole-DB `S38` retrieval rescue (`476k COCONUT + 98k ChEBI/LMSD`)** | Only lever that adds missing structures to Top-25 | **+0.008** (`+0.004–+0.015`) | **Primary Upside** — gated by **D3** |
| **Formula/adduct hygiene (`cell_18` MassBank adduct bug, `MASS_CENTER`, dual-mode)** | Near-zero downside | **+0.004** (`+0.002–+0.008`) | **Do first** |
| **L1: Truly novel external spectra (post-train subtraction)** | Residual only after `pluskal_ms2`/`gnps`/`massbank` in train | **+0.004** (`+0.000–+0.008`) | Gated by **D1** (`novel_np ≥ 2,000`) |
| **L4: `ISDB-NP` CFM-ID 4 neg-mode (host-approved `#743774`)** | QqQ-trained cosine on timsTOF `[M-H]-` unproven | **+0.002** (`+0.000–+0.005`) | Gated by **D4** (veto-vote only) |
| **L5: `VT` / Class 3 generation** | Rule-based analogs recover few Class 3 | **+0.001** (`+0.000–+0.004`) | **Kill** (free rescore only) |

**Honest 64-hour ceiling from current base**: **`0.545–0.555`** defensible anchor, **`0.555–0.565`** if both D2 & D3 pass (`0.570+` requires a cleaner non-V66AG retrieval architecture).

## 3. Four Mandatory Local Diagnostics (~45 min total, ZERO Kaggle slots used)
1. **D1 (5–8 min)**: Exact `novel_ik14` & `novel_np` count of `gnps-community-cc0`, `casmi-open-msms-spectra`, `develuse-extclean`, `zenodo-top128` AFTER subtracting `train.parquet` + `taeyangg4/samartalwar`. (`< 2,000` novel NPs → demote L1 to append-only.)
2. **D2 (12–18 min)**: Exact `S38a-v2` ablation on Fold-0 P0 + `enveda-np-examples` (`250` real Enveda NPs) across policies (`P0` → `+P1` → `+V12/V14` → `+ICE/GL` → `+S38` with `E180X` veto + `UNIQ` + `weak` 100% locked). Gate: projected `net ≥ +0.008` AND `FP/TP ≤ 0.10`.
3. **D3 (12–15 min)**: Whole-DB `S38-SpecBiEnc-NP4` retrieval (`±10 ppm` over `476k COCONUT 2.0 + 98k ChEBI/LMSD`) on Fold-0 NP molecules where `V66AG` Top-25 misses. Gate: `Recall@25 ≥ 0.25` on the miss set → inject at Ranks 2–5.
4. **D4 (6–8 min)**: `ISDB-NP` CFM-ID 4 `[M-H]-` cosine check on Fold-0 `neg_only` NPs + `enveda-np-examples`. Gate: `incremental_R1 ≥ 0.03` where all GNNs fail → low-weight veto vote only, else kill L4.
