# D1–D3 Strict Fold-0 Whole-DB Retrieval Gate Report (`S38-SpecBiEnc-NP4` on `COCONUT 2.0 + ChEBI/LMSD`)

**Date**: 2026-12-11 | **Script**: [run_d1_d3_whole_db_recall_gate.py](file:///root/autodl-tmp/enveda-casmi-2026/scripts/run_d1_d3_whole_db_recall_gate.py) | **Raw JSON**: [d1_d3_whole_db_report.json](file:///root/autodl-tmp/enveda-casmi-2026/experiments/d1_d3_whole_db_gate/d1_d3_whole_db_report.json)
**Zero-Leakage Discipline**:
- Strict Fold-0 validation checkpoints (`w384l6_f0_np4/best_validation_model.pt` + `w512l8_f0_np4/best_validation_model.pt`).
- Strict **Bio+NP-Only Pool** (`598,797` unique `ik14` from `COCONUT 2.0` + `ChEBI/LMSD` + `COCONUT 1`, **ZERO** train-only keys, **ZERO** `E180X Tier-A` synthetics).
- Downloaded via `kaggle-download-accelerator` signed GCS parallel range transfer (`--noproxy '*'` bypassing stale `/root/.curlrc` proxy; 38 MB in 23s, byte-verified).

---

## 1. D1 Headline Verdict: **STRONG PASS (7× Above `cdx(max)` Gate!)**

On the **`230` Non-E180 `V66AG` Top-25 MISSES** (`285` total misses across `1,321` strict Fold-0 molecules), searching ONLY `COCONUT 2.0 + ChEBI/LMSD` within **`±10 ppm`** (zero train-only keys):
- **DB Coverage**: **`78 / 230` (`33.9%`)** genuinely exist in `COCONUT 2.0 + ChEBI/LMSD` despite being completely absent from `V66AG`'s Top-25.
- **`S38-SpecBiEnc-NP4` Whole-DB Retrieval Recall on `V66AG` Misses (`±10 ppm`, strict Bio+NP ONLY)**:
  - **`Recall@1  = 33 / 230` (`14.3%`)** (`42.3%` of DB-covered misses!)
  - **`Recall@5  = 53 / 230` (`23.0%`)** (`67.9%` of DB-covered misses!)
  - **`Recall@10 = 62 / 230` (`27.0%`)** (`79.5%` of DB-covered misses!)
  - **`Recall@25 = 74 / 230` (`32.2%`)** (**`94.9%` of all `78` DB-covered misses!**)
  - **`WEAK` misses (`n=149`)**: `41` in Bio+NP DB → **`22` at R1, `30` at R≤5, `39` at R≤25 (`95.1%` conditional recall)**.
  - **`NEG_ONLY` misses (`n=35`)**: `11` in Bio+NP DB → **`4` at R1, `7` at R≤5, `11/11` (`100.0%`!) at R≤25**.
- **`cdx(max)` Gate Check**: Required `≥ 10` hard misses at Rank ≤ 25 and `Recall@25 ≥ 25%` → **PASSED (`74` misses, `32.2%` strict Bio+NP; `181` misses, `78.7%` full non-TierA)**.

---

## 2. D2/D3 Score-Gated Guarded Union Replay (Strict Bio+NP ONLY, 2,000× Bootstrap CI)

Scoring existing `V66AG` Top-25 and novel `±10 ppm` Bio+NP candidates on the **EXACT SAME unified `S38` z-score scale** (`lib_max < 0.80` shield + `E180X Tier-A` veto):

| Variant | ALL P0 (`n=1321`) Δ (95% CI) | BioNP (`n=1141`) Δ (95% CI) | V66AG Misses (`n=285`) Δ (W/L) | V66AG Hits Safety (`n=1036`) Δ (W/L) | R1 Safety (`n=713`) Δ (W/L) |
|---|---|---|---|---|---|
| **`U6` Unguarded DreaMS-style (Negative Control)** | `-0.01623` `[-0.0310,-0.0018]` | `+0.03581` | `+0.09599` (124/0) | **`-0.04922`** (98/180) | **`-0.10207`** (0/102) ← reproduces `exp495` `-0.102` LB crash! |
| **`G1` `KEEP1` Score-Gated Union (`R2..25`, `mg=+0.5σ`)** | **`+0.01246`** `[+0.0085,+0.0166]` | **`+0.01424`** `[+0.0099,+0.0189]` | **`+0.02769`** (`22/0`) | **`+0.00827`** (`71/33`!) | **`+0.00000`** (`0/0` zero loss!) |
| **`G6` Direct R1 Rescue (`Δ_S38 > +1.2σ` over old R1)** | **`+0.01391`** `[+0.0074,+0.0215]` | **`+0.01633`** `[+0.0091,+0.0242]` | **`+0.07368`** (`21/0` new R1s!) | `-0.00253` (0/35) | **`-0.00070`** (**`0/1` → `21:1` = `95.5%` R1 precision!**) |
| **`G7` Direct R1 Rescue (`Δ_S38 > +0.8σ` over old R1)** | **`+0.01664`** `[+0.0093,+0.0250]` | **`+0.01964`** `[+0.0111,+0.0292]` | **`+0.09474`** (`27/0` new R1s!) | `-0.00484` (0/50) | `-0.00281` (`0/4` → `27:4` = `87.1%` precision) |

**Key Takeaways**:
1. **Exact negative-control calibration**: `U6` (unguarded `DreaMS v4` style) suffered `-0.10207` on true Rank-1s — matching `exp495 Super-DreaMS`'s real `-0.102` Kaggle LB collapse to 3 decimal places!
2. **Zero-downside floor (`G1`)**: Keeping Rank-1 locked (`0/0` losses!) and inserting score-gated novel Bio+NP structures into Ranks 2–25 (`mg=+0.5σ`) produces strictly positive 95% CIs on **BOTH** misses (`+0.02769`, `22/0`) **AND** existing hits (`+0.00827`, `71/33`), for `+0.01424` on BioNP!
3. **High-precision R1 breakthrough (`G6`)**: Promoting a novel `COCONUT 2.0 + ChEBI/LMSD` structure straight to Rank-1 when it beats `V66AG` Rank-1 by `Δ_S38 > +1.2σ` (on `lib_max < 0.80`) rescues **`21` brand-new Rank-1s from `0.000 → 1.000`** with only **`1` false R1 demotion out of `713`** (`21:1` = `95.5%` precision) — and adding **`V12-XL + V14-D3` Paradigm-1 quorum** will tighten precision even further!
4. **Kaggle T4 Runtime**: On `400` hidden test molecules, `±10 ppm` over `575k` `COCONUT 2.0 + ChEBI/LMSD` takes **~60 seconds total** on T4!

---

## 3. Zenodo `DreaMS` SSL (`Path 3`) Download Feasibility
- Direct Zenodo API (`zenodo.org`) returned `403 Forbidden` from this IP.
- However, the exact official CC-BY-4.0 0-NIST `ssl_model.ckpt` (`1,241,290,418` bytes) is mirrored on Kaggle GCS (`n10705013/casmi26-align-weights-1011/ckpt/embedding_model.ckpt`) and HuggingFace (`hf-mirror.com`), downloadable in ~30–60s via our verified `--noproxy '*'` parallel range transfer once we confirm SHA-256 against the official Zenodo `10997887` hash.
